#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""폰 평면 + 손끝 추적 (OpenCV + MediaPipe Hands, GUI 없음).

폰 추적: 기존 그대로 미변경. 첫 프레임의 폰 화면(+테두리 여백)을 '정면으로 편 템플릿'으로
    저장하고, 매 프레임마다 그 템플릿과 현재 영상을 ECC(cv2.findTransformECC)로 직접 정렬한다.

손끝 추적: 하이브리드.
    1) 매 프레임 MediaPipe Hands로 손끝(검지=8 / 엄지=4) 좌표를 직접 검출한다.
    2) MediaPipe가 이번 프레임에서 손을 못 찾으면, 직전 위치에서 LK 광학흐름
       (forward-backward 검증)으로 짧게 버틴다.
    3) 연속 relock_after 프레임 이상 놓치면, 다음 MediaPipe 검출은 직전 위치와 거리 상관없이
       즉시 그 결과로 복귀(재획득)한다.
    4) [추가] 위 세 경로로 얻은 후보가 **폰 화면(quad) 밖**이면 그게 뭐든 무조건 버린다(lost).
       손끝은 물리적으로 화면 위에 있어야 하므로, 이 체크 하나로 MediaPipe 오검출/LK drift가
       만들어내는 "화면 밖으로 멋대로 나가는 궤적"을 걸러낸다. 성공률은 낮아져도 나온 결과는
       전부 신뢰 가능해진다. (카메라 구도상 손목/팔이 프레임 밖으로 잘려 MediaPipe가 자주
       실패하는 영상들 — 재촬영 없이 쓸 수 있는 보완책)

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


def in_screen(pt, quad, pad_ratio=0.25):
    """손끝 후보가 폰 화면(quad) 안(여유 pad_ratio만큼 확장)에 있는지 확인.
    화면 밖이면 MediaPipe든 LK든 물리적으로 불가능한 오검출로 보고 버린다."""
    c = quad.mean(axis=0)
    q = (c + (quad - c) * (1 + pad_ratio)).astype(np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(q, (float(pt[0]), float(pt[1])), False) >= 0


def _smooth(P, k=5):
    """이동평균으로 MediaPipe 랜드마크의 프레임간 떨림(jitter)을 줄인다."""
    P = np.asarray(P, float)
    if len(P) < k:
        return P
    ker = np.ones(k) / k
    out = P.copy()
    out[2:-2, 0] = np.convolve(P[:, 0], ker, 'same')[2:-2]
    out[2:-2, 1] = np.convolve(P[:, 1], ker, 'same')[2:-2]
    return out


# ---------------------------------------------------------------- 손끝 1) MediaPipe (주 검출기)
_HANDS = None


def _fix_mediapipe_nonascii_path():
    """Windows에서 mediapipe 설치 경로에 한글이 있으면 .binarypb 를 못 읽는 문제 우회.
    site-packages 를 가리키는 영문 junction(C:\\mp_site)을 만들고, mediapipe가 리소스 경로를
    계산할 때 쓰는 solution_base.__file__ 을 그 junction 경로로 바꿔준다. 가상환경 불필요."""
    import os, subprocess
    from mediapipe.python import solution_base
    real = os.path.abspath(solution_base.__file__)
    if real.isascii():
        return
    sp = os.sep.join(real.split(os.sep)[:-3])            # site-packages
    link = os.environ.get('MP_LINK', r'C:\mp_site')
    if not os.path.isdir(os.path.join(link, 'mediapipe')):
        subprocess.run(['cmd', '/c', 'mklink', '/J', link, sp], check=True, capture_output=True)
    solution_base.__file__ = os.path.join(link, *real.split(os.sep)[-3:])


def _hands(cfg):
    global _HANDS
    if _HANDS is None:
        _fix_mediapipe_nonascii_path()
        _HANDS = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            model_complexity=cfg.mp_model_complexity,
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


# ---------------------------------------------------------------- 손끝 1-b) 피부색 덩어리의 끝 (hand 영상용)
RECT_W, RECT_H = 200, 400


def skin_tip(frame, quad, prev_rect, cfg):
    """정면으로 편 화면(200x400)에서 피부색 덩어리를 찾아 그 '가장 아래쪽 점'을 손끝(터치 지점)으로 본다.
    (손이 화면 위쪽에서 들어와 손끝이 아래를 향한다는 가정.) prev_rect 가 있으면 그 근처 덩어리를 우선.
    반환: (원본 프레임 픽셀 좌표 or None, 편 화면 좌표 or None)"""
    q = quad.astype(np.float32)
    H = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [RECT_W, 0], [RECT_W, RECT_H], [0, RECT_H]]))
    rect = cv2.warpPerspective(frame, H, (RECT_W, RECT_H))
    ycc = cv2.cvtColor(rect, cv2.COLOR_BGR2YCrCb)
    lo = np.array([cfg.skin_tip_ymin, cfg.skin_lower[1], cfg.skin_lower[2]])   # 밝기 하한: 어두운 화면 반사(갈색) 제외
    m = cv2.inRange(ycc, lo, np.array(cfg.skin_upper))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    best, best_score = None, None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cfg.skin_min_area:
            continue
        ys, xs = np.where(lab == i)
        ymax = ys.max()
        sel = ys >= ymax - 6
        tip = np.array([xs[sel].mean(), ymax - 3.0], np.float32)
        score = np.linalg.norm(tip - prev_rect) if prev_rect is not None else -stats[i, cv2.CC_STAT_AREA]
        if best is None or score < best_score:
            best, best_score = tip, score
    if best is None:
        return None, None
    pt = cv2.perspectiveTransform(best.reshape(1, 1, 2), np.linalg.inv(H))[0, 0]
    return pt.astype(np.float32), best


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
            if self.cfg.ecc_refine or best is None:   # 원해상도 재정렬은 느려서 기본 생략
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
    """영상 1개 추적. pattern.png 저장, 요약 dict 반환."""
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

    tracker = None
    finger = np.asarray(seed, np.float32)
    which = None          # 'index' | 'thumb' — seed와 더 가까운 손가락으로 1회 자동 결정
    lost_streak = 0
    prev = None
    prev_rect = None
    rec = dict(t=[], finger=[], quad=[], cc=[], mode=[], fmode=[])
    t = lo
    while end is None or t <= end:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- 폰 화면 추적을 먼저 계산 (손끝이 화면 안에 있는지 검증할 때 이 quad를 씀) ----
        if tracker is None:
            tracker = PhoneTracker(gray, corners, cfg)
            quad, cc, mode = tracker.corners, 1.0, 'init'
        else:
            quad, cc, mode = tracker.step(frame, gray)

        # ---- 손끝: MediaPipe 우선, 실패 시 LK 보완, 오래 놓치면 재획득 ----
        # 어느 경로든 화면(quad) 밖으로 나간 후보는 물리적으로 불가능하므로 버린다.
        # jump 허용치는 화면이 프레임에서 차지하는 크기(대각선)에 비례시킨다
        # (화면이 작게 찍히면 80px 고정값이 너무 커서 사실상 다 통과돼버리는 문제 방지).
        diag = np.linalg.norm(quad[0] - quad[2])
        jump = cfg.finger_jump_ratio * diag
        idx_pt, thb_pt = detect_fingertips(frame, cfg)
        cand, fmode = None, 'lost'
        if True:   # 모든 영상 공통: 편 화면에서 (밝은) 피부색 덩어리 끝을 우선, 실패 시 MediaPipe/LK
            sp, sr = skin_tip(frame, quad, prev_rect, cfg)
            if sp is not None and (prev_rect is None or lost_streak >= cfg.relock_after
                                   or np.linalg.norm(sr - prev_rect) < cfg.skin_tip_jump) \
               and in_screen(sp, quad, cfg.screen_pad_ratio):
                cand, fmode, prev_rect = sp, 'skin', sr
        if cand is None and idx_pt is not None:
            if which is None:
                which = 'index' if np.linalg.norm(idx_pt - finger) <= np.linalg.norm(thb_pt - finger) else 'thumb'
            mp_pt = idx_pt if which == 'index' else thb_pt
            if in_screen(mp_pt, quad, cfg.screen_pad_ratio) and \
               (lost_streak >= cfg.relock_after or np.linalg.norm(mp_pt - finger) < jump):
                cand, fmode = mp_pt, 'mp'
        if cand is None and prev is not None:
            lk_pt = track_finger_lk(prev, gray, finger, cfg)
            if lk_pt is not None and np.linalg.norm(lk_pt - finger) < jump \
               and in_screen(lk_pt, quad, cfg.screen_pad_ratio):
                cand, fmode = lk_pt, 'lk'
        if cand is not None:
            finger, lost_streak = cand, 0
        else:
            lost_streak += 1

        f = finger.copy() if fmode != 'lost' else np.array([np.nan, np.nan], np.float32)
        rec['t'].append(t); rec['finger'].append(f); rec['quad'].append(quad)
        rec['cc'].append(cc); rec['mode'].append(mode); rec['fmode'].append(fmode)

        prev = gray
        t += 1
    cap.release()
    if not rec['t']:
        raise ValueError('영상에서 프레임을 읽지 못함')

    fingers = np.array(rec['finger'], np.float32)
    quads = np.array(rec['quad'], np.float32)
    f_ok = np.isfinite(fingers[:, 0])
    modes, fmodes = rec['mode'], rec['fmode']
    norm = np.full((len(fingers), 2), np.nan, np.float32)
    for i in np.flatnonzero(f_ok):
        norm[i] = screen_coords(fingers[i], quads[i])

    _plot_pattern(out_dir / 'pattern.png', norm, cfg)

    n = len(fingers)
    ok_n = sum(m in ('init', 'ecc_h', 'ecc_a') for m in modes)
    return dict(frames=n, phone_ok=ok_n, phone_ok_ratio=round(ok_n / n, 3),
                hold=modes.count('hold'), affine=modes.count('ecc_a'), finger_ok=int(f_ok.sum()),
                finger_mp=fmodes.count('mp'), finger_lk=fmodes.count('lk'),
                mean_cc=round(float(np.mean(rec['cc'][1:])) if n > 1 else 1.0, 3))


def _plot_pattern(path, norm, cfg):
    """점 9개(3x3) 위에 손끝 경로를 빨간 선으로 그린 패턴 이미지만 저장."""
    ok = np.isfinite(norm[:, 0])
    P = _smooth(norm[ok])   # MediaPipe 프레임간 떨림 완화
    fig, ax = plt.subplots(figsize=(4, 4))
    gx, gy = np.meshgrid(cfg.pattern_x, cfg.pattern_y)
    ax.plot(P[:, 0], P[:, 1], '-', color='red', lw=3, alpha=.8, zorder=1)
    ax.scatter(gx.ravel(), gy.ravel(), s=250, c='lightgray', edgecolors='black', zorder=2)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, color='black'))
    # 화면 위쪽 60%만 확대해서 표시, 가로/세로 비율은 실제 폰 화면 비율로
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(0.65, -0.05)
    ax.set_aspect(cfg.screen_aspect); ax.axis('off')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)