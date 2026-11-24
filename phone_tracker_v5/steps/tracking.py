#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""폰 평면 + 손끝 추적 (OpenCV + MediaPipe Hands, GUI 없음).

폰 추적: 기존 그대로 미변경. 첫 프레임의 폰 화면(+테두리 여백)을 '정면으로 편 템플릿'으로
    저장하고, 매 프레임마다 그 템플릿과 현재 영상을 ECC(cv2.findTransformECC)로 직접 정렬한다.

손끝 추적: 하이브리드.
    1) 매 프레임 MediaPipe Hands로 손끝(검지=8 / 엄지=4) 좌표를 직접 검출한다.
       모양을 아는 검출기라서, 화면에 그려지는 패턴 잠금 선 같은 엉뚱한 곳에 들러붙지 않고
       (기존 LK 단독 방식의 문제), 매 프레임 새로 검출하므로 한 번 놓쳐도 drift가 없다.
    2) MediaPipe가 이번 프레임에서 손을 못 찾으면, 직전 위치에서 LK 광학흐름
       (forward-backward 검증)으로 짧게 버틴다 — 모션블러/각도로 한두 프레임만 놓친 경우를 보완.
    3) 연속 relock_after 프레임 이상 놓치면, 다음 MediaPipe 검출은 직전 위치와 거리 상관없이
       즉시 그 결과로 복귀(재획득)한다 — 폰 추적기(PhoneTracker)의 hold/relock과 같은 개념.
    첫 프레임 근처에서 annotate.py로 클릭해둔 seed 점과 더 가까운 손가락(검지/엄지)을 자동으로
    판별해 영상 끝까지 그 손가락만 따라간다 (옵션 없이 자동).

run(video, seed, corners, out_dir, cfg) 한 번 호출. 클릭은 annotate.py 담당.
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import Config


# ---------------------------------------------------------------- 유틸
def project(pts, H):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def order_corners(c):
    """클릭 순서가 뒤섞여도 TL,TR,BR,BL(시계방향, 좌상단부터)로 정렬."""
    c = np.asarray(c, np.float32).reshape(4, 2)
    ctr = c.mean(axis=0)
    c = c[np.argsort(np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0]))]
    return np.roll(c, -int(np.argmin(c.sum(axis=1))), axis=0)


def skin_mask(bgr, cfg):
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycc, np.array(cfg.skin_lower), np.array(cfg.skin_upper))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.dilate(m, np.ones((15, 15), np.uint8))


def screen_coords(finger, corners):
    tgt = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), tgt)
    return cv2.perspectiveTransform(np.asarray(finger, np.float32).reshape(1, 1, 2), H)[0, 0]


# ---------------------------------------------------------------- 손끝 1) MediaPipe (주 검출기)
_HANDS = None
def _hands(cfg):
    global _HANDS
    if _HANDS is None:
        _HANDS = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=cfg.mp_det_conf,
            min_tracking_confidence=cfg.mp_trk_conf)
    return _HANDS


LM_ID = {"index": 8, "thumb": 4}


def detect_fingertips(frame, cfg):
    """이번 프레임에서 검지/엄지 끝 좌표(px)를 검출. 손을 못 찾으면 (None, None)."""
    h, w = frame.shape[:2]
    res = _hands(cfg).process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        return None, None
    lm = res.multi_hand_landmarks[0].landmark
    idx = np.array([lm[LM_ID["index"]].x * w, lm[LM_ID["index"]].y * h], np.float32)
    thb = np.array([lm[LM_ID["thumb"]].x * w, lm[LM_ID["thumb"]].y * h], np.float32)
    return idx, thb


# ---------------------------------------------------------------- 손끝 2) LK 광학흐름 (보완용)
def track_finger_lk(prev, cur, pt, cfg):
    """MediaPipe가 이번 프레임을 놓쳤을 때만 쓰는 보완 추적. forward-backward 검증."""
    lk = dict(winSize=(cfg.lk_win, cfg.lk_win), maxLevel=cfg.lk_levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p0 = np.asarray(pt, np.float32).reshape(1, 1, 2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
    if p1 is None or s1[0, 0] != 1:
        return None
    bk, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
    if bk is None or s2[0, 0] != 1:
        return None
    if np.linalg.norm(bk[0, 0] - p0[0, 0]) > cfg.fb_limit:
        return None
    return p1[0, 0]


# ---------------------------------------------------------------- 폰 추적기 (기존 그대로, 미변경)
class PhoneTracker:
    def __init__(self, gray0, corners, cfg):
        self.cfg = cfg
        self.h, self.w = gray0.shape[:2]
        q = order_corners(corners)
        if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
            raise ValueError('모서리 4점이 볼록 사각형이 아님 (폰 화면 모서리 4개를 다시 클릭하세요)')
        wd = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        ht = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        self.cw, self.m = cfg.ecc_width, cfg.ecc_margin
        self.ch = int(round(self.cw * ht / wd))
        m, cw, ch = self.m, self.cw, self.ch
        self.rect = np.float32([[m, m], [m + cw, m], [m + cw, m + ch], [m, m + ch]])
        Hq = cv2.getPerspectiveTransform(q, self.rect)
        self.tsz = (cw + 2 * m, ch + 2 * m)
        self.templ = cv2.warpPerspective(gray0, Hq, self.tsz).astype(np.float32)
        self.Wc = np.linalg.inv(Hq)
        self.area0 = abs(cv2.contourArea(q.reshape(-1, 1, 2).astype(np.float32)))
        self.hold = 0
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iters, cfg.ecc_eps)

    @property
    def corners(self):
        return project(self.rect, self.Wc)

    def _quad_ok(self, q, ref):
        if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
            return False
        r = abs(cv2.contourArea(q.reshape(-1, 1, 2))) / self.area0
        lo, hi = self.cfg.area_ratio
        return lo < r < hi and np.linalg.norm(q - ref, axis=1).max() < self.cfg.ecc_max_step

    def _recover(self, roi, w):
        f = .5
        rs = cv2.resize(roi, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ws = np.diag([f, f, 1.]) @ w
        sz = (rs.shape[1], rs.shape[0])
        t = cv2.warpPerspective(self.templ, ws, sz)
        mk = cv2.warpPerspective(np.full(self.templ.shape, 255, np.uint8), ws, sz, flags=cv2.INTER_NEAREST)
        ys, xs = np.where(mk > 0)
        if len(xs) == 0:
            return w
        a, b, c, d = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        t, mk = t[c:d, a:b], mk[c:d, a:b]
        if t.shape[0] >= rs.shape[0] or t.shape[1] >= rs.shape[1]:
            return w
        r = cv2.matchTemplate(rs, t, cv2.TM_SQDIFF_NORMED, mask=mk)
        loc = cv2.minMaxLoc(r)[2]
        dx, dy = (loc[0] - a) / f, (loc[1] - c) / f
        return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]) @ w

    def step(self, frame, gray):
        cfg, m, cw, ch = self.cfg, self.m, self.cw, self.ch
        pred = self.corners
        pad = cfg.roi_pad + cfg.hold_pad_growth * min(self.hold, 5)
        x0, y0 = int(max(0, pred[:, 0].min() - pad)), int(max(0, pred[:, 1].min() - pad))
        x1, y1 = int(min(self.w, pred[:, 0].max() + pad)), int(min(self.h, pred[:, 1].max() + pad))
        if x1 - x0 < 40 or y1 - y0 < 40:
            self.hold += 1
            return pred, 0.0, 'hold'
        roi = gray[y0:y1, x0:x1].astype(np.float32)
        mask = np.full(roi.shape, 255, np.uint8)
        if cfg.exclude_skin:
            mask[skin_mask(frame[y0:y1, x0:x1], cfg) > 0] = 0
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        wprev = T @ self.Wc
        if self.hold:
            wprev = self._recover(roi, wprev)
        start = project(self.rect, np.linalg.inv(T) @ wprev)
        cmask = cv2.warpPerspective(mask, wprev, self.tsz, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)

        sub = cmask[m:m + ch, m:m + cw] > 0
        pw, ph = int(.3 * cw), int(.3 * ch)
        patches = [sub[:ph, :pw], sub[:ph, -pw:], sub[-ph:, -pw:], sub[-ph:, :pw]]
        occluded = min(p.mean() for p in patches) < cfg.occl_corner or sub.mean() < cfg.occl_total

        best = None
        if not occluded:
            S = np.diag([.5, .5, 1.]).astype(np.float32)
            Si = np.linalg.inv(S)
            w0 = wprev.astype(np.float32)
            try:
                half = lambda a, interp: cv2.resize(a, None, fx=.5, fy=.5, interpolation=interp)
                c1, w1 = cv2.findTransformECC(half(self.templ, cv2.INTER_AREA), half(roi, cv2.INTER_AREA),
                                              (S @ w0 @ Si).astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                              self.crit, half(mask, cv2.INTER_NEAREST), 5)
                w0 = (Si @ w1 @ S).astype(np.float32)
                best = (c1, w0.astype(np.float64))
            except cv2.error:
                pass
            try:
                c2, w2 = cv2.findTransformECC(self.templ, roi, w0.copy(), cv2.MOTION_HOMOGRAPHY,
                                              self.crit, mask, 5)
                best = (c2, w2.astype(np.float64))
            except cv2.error:
                pass
            mode = 'ecc_h'
        else:
            cur = cv2.warpPerspective(roi, wprev, self.tsz, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            try:
                c2, A = cv2.findTransformECC(self.templ, cur, np.eye(2, 3, dtype=np.float32),
                                             cv2.MOTION_AFFINE, self.crit, cmask, 5)
                best = (c2, wprev @ np.vstack([A, [0, 0, 1]]).astype(np.float64))
            except cv2.error:
                pass
            mode = 'ecc_a'

        if best is not None:
            cc, wb = best
            Wn = np.linalg.inv(T) @ wb
            if cc >= cfg.ecc_min_cc and self._quad_ok(project(self.rect, Wn), start):
                self.Wc, self.hold = Wn, 0
                return self.corners, float(cc), mode
        self.hold += 1
        return self.corners, float(best[0]) if best else 0.0, 'hold'


# ---------------------------------------------------------------- 전체 실행 (한 프레임씩 읽으며 처리)
def run(video_path, seed, corners, out_dir, cfg=None, start=None, end=None):
    """영상 1개 추적. fingertip.csv / trajectory.png / tracked.mp4 저장, 요약 dict 반환."""
    cfg = cfg or Config()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'영상을 열 수 없음: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lo = max(0, start or 0)
    for _ in range(lo):
        cap.read()

    tracker, writer = None, None
    finger = np.asarray(seed, np.float32)
    which = None          # 'index' | 'thumb' — seed와 더 가까운 손가락으로 1회 자동 결정
    lost_streak = 0
    prev = None
    rec = dict(t=[], finger=[], quad=[], cc=[], mode=[], fmode=[])
    trail = []
    t = lo
    while end is None or t <= end:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- 손끝: MediaPipe 우선, 실패 시 LK 보완, 오래 놓치면 무조건 재획득 ----
        idx_pt, thb_pt = detect_fingertips(frame, cfg)
        cand, fmode = None, 'lost'
        if idx_pt is not None:
            if which is None:
                which = 'index' if np.linalg.norm(idx_pt - finger) <= np.linalg.norm(thb_pt - finger) else 'thumb'
            mp_pt = idx_pt if which == 'index' else thb_pt
            if lost_streak >= cfg.relock_after or np.linalg.norm(mp_pt - finger) < cfg.finger_jump:
                cand, fmode = mp_pt, 'mp'
        if cand is None and prev is not None:
            lk_pt = track_finger_lk(prev, gray, finger, cfg)
            if lk_pt is not None and np.linalg.norm(lk_pt - finger) < cfg.finger_jump:
                cand, fmode = lk_pt, 'lk'
        if cand is not None:
            finger, lost_streak = cand, 0
        else:
            lost_streak += 1

        if tracker is None:
            tracker = PhoneTracker(gray, corners, cfg)
            quad, cc, mode = tracker.corners, 1.0, 'init'
        else:
            quad, cc, mode = tracker.step(frame, gray)

        f = finger.copy() if fmode != 'lost' else np.array([np.nan, np.nan], np.float32)
        rec['t'].append(t); rec['finger'].append(f); rec['quad'].append(quad)
        rec['cc'].append(cc); rec['mode'].append(mode); rec['fmode'].append(fmode)

        if cfg.render_video:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / 'tracked.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            writer.write(_draw(frame, quad, f, mode, fmode, cc, t, trail))
        prev = gray
        t += 1
    cap.release()
    if writer:
        writer.release()
    if not rec['t']:
        raise ValueError('영상에서 프레임을 읽지 못함')

    fingers = np.array(rec['finger'], np.float32)
    quads = np.array(rec['quad'], np.float32)
    f_ok = np.isfinite(fingers[:, 0])
    modes, fmodes = rec['mode'], rec['fmode']
    norm = np.full((len(fingers), 2), np.nan, np.float32)
    for i in np.flatnonzero(f_ok):
        norm[i] = screen_coords(fingers[i], quads[i])

    _write_csv(out_dir / 'fingertip.csv', rec['t'], fps, f_ok, modes, fmodes, rec['cc'], fingers, quads, norm)
    _plot(out_dir / 'trajectory.png', fingers, norm)

    n = len(fingers)
    ok_n = sum(m in ('init', 'ecc_h', 'ecc_a') for m in modes)
    return dict(frames=n, phone_ok=ok_n, phone_ok_ratio=round(ok_n / n, 3),
                hold=modes.count('hold'), affine=modes.count('ecc_a'), finger_ok=int(f_ok.sum()),
                finger_mp=fmodes.count('mp'), finger_lk=fmodes.count('lk'),
                mean_cc=round(float(np.mean(rec['cc'][1:])) if n > 1 else 1.0, 3))


def _write_csv(path, ts, fps, f_ok, modes, fmodes, ccs, fingers, quads, norm):
    def cell(x):
        return '' if not np.isfinite(x) else round(float(x), 4)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'time_s', 'status', 'finger_mode', 'phone_mode', 'ecc_cc',
                    'finger_x_px', 'finger_y_px',
                    *[f'corner{i}_{a}' for i in range(1, 5) for a in ('x', 'y')],
                    'finger_x_screen_ratio', 'finger_y_screen_ratio'])
        for i, t in enumerate(ts):
            status = ('finger_lost' if not f_ok[i] else 'phone_hold' if modes[i] == 'hold' else 'ok')
            w.writerow([t, round(t / fps, 4), status, fmodes[i], modes[i], round(ccs[i], 3),
                        *map(cell, fingers[i]), *map(cell, quads[i].ravel()), *map(cell, norm[i])])


def _plot(path, fingers, norm):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(fingers[:, 0], fingers[:, 1], '.-', ms=2)
    ax[0].invert_yaxis()
    ax[0].set_title('Fingertip (video pixels)')
    ax[0].set_xlabel('x (px)'); ax[0].set_ylabel('y (px)')
    ax[1].plot(norm[:, 0], norm[:, 1], '-', lw=1.5)
    ax[1].add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, color='black'))
    ax[1].set_xlim(-0.2, 1.2); ax[1].set_ylim(1.2, -0.2)
    ax[1].set_title('Fingertip relative to screen (0~1)')
    ax[1].set_xlabel('x ratio'); ax[1].set_ylabel('y ratio')
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _draw(frame, quad, finger, mode, fmode, cc, t, trail):
    img = frame.copy()
    col = {'ecc_h': (0, 215, 255), 'ecc_a': (255, 200, 0), 'hold': (0, 0, 255)}.get(mode, (0, 215, 255))
    poly = np.round(quad).astype(np.int32)
    cv2.polylines(img, [poly], True, col, 2)
    for i, p in enumerate(poly):
        cv2.circle(img, tuple(int(v) for v in p), 5, col, -1)
        cv2.putText(img, str(i + 1), (int(p[0]) + 7, int(p[1]) + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    fcol = {'mp': (0, 255, 0), 'lk': (0, 165, 255)}.get(fmode, (0, 0, 255))
    if np.isfinite(finger).all():
        p = tuple(int(v) for v in np.round(finger))
        trail.append(p)
        if len(trail) > 1:
            cv2.polylines(img, [np.asarray(trail, np.int32)], False, fcol, 2)
        cv2.circle(img, p, 6, fcol, -1)
    cv2.putText(img, f'f{t} {mode} cc={cc:.2f} finger:{fmode}',
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return img