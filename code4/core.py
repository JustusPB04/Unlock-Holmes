# -*- coding: utf-8 -*-
"""
core.py  —  패턴 잠금 추론 핵심 모듈
================================================
영상에서 손가락 궤적을 뽑아 3x3 안드로이드 패턴 순서를 복원한다.

파이프라인 단계
  1) 화면(폰 스크린) 검출
       - 가만히두고(stationary): 여러 프레임의 '중앙값 영상'으로 손가락을 지우고 검출
       - 손에들고(handheld)   : 첫 프레임에서 검출 후 KLT 광학흐름으로 꼭짓점 추적
  2) 호모그래피로 기울어진 화면을 직사각형으로 펴기 (+ 180도 회전 보정)
  3) MediaPipe Hands로 손가락 끝 추적 (검지=8, 엄지=4)
  4) 펴진 좌표에 3x3 격자를 맞춰 점 순서(패턴) 복원

의존성:  opencv-python, mediapipe==0.10.x, numpy
"""
import cv2
import numpy as np
import mediapipe as mp

# ---- 펴낸(rectified) 화면 출력 크기. 세로로 길게(폰 비율) 잡아 기울임을 되돌린다 ----
OUT_W, OUT_H = 300, 650


# ======================================================================
# 1. 화면 검출 유틸
# ======================================================================
def read_frames(path):
    """영상을 프레임 리스트(BGR)로 읽는다."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"영상을 읽지 못했습니다: {path}")
    return frames


def order_quad(pts):
    """4점을 TL,TR,BR,BL 순서로 정렬 (y로 위/아래 나눈 뒤 x로 좌/우).
    폰이 화면 안에서 크게 돌아가 있지 않을 때 안정적."""
    pts = np.asarray(pts, np.float32)
    pts = pts[np.argsort(pts[:, 1])]            # y 기준 정렬
    top = pts[:2][np.argsort(pts[:2, 0])]       # 위쪽 두 점 → x로 좌/우
    bot = pts[2:][np.argsort(pts[2:, 0])]       # 아래쪽 두 점
    return np.array([top[0], top[1], bot[1], bot[0]], np.float32)


def detect_screen(img, dark_thresh=125):
    """
    밝은 배경(흰 보드) 위의 '어두운 폰 화면'을 검출해 꼭짓점 4개를 돌려준다.
    못 찾으면 None.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, dark_thresh, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN,  np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_area = None, 0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < w * h * 0.01:                 # 너무 작은 건 제외
            continue
        x, y, ww, hh = cv2.boundingRect(c)
        if y < h * 0.15 or y + hh > h * 0.92:   # 화면 맨위/맨아래 띠(옷,책상) 제외
            continue
        if area > best_area:
            best_area, best = area, c
    if best is None:
        return None
    # 최소영역 회전사각형 → 네 꼭짓점
    box = cv2.boxPoints(cv2.minAreaRect(best))
    return order_quad(box)


# ======================================================================
# 2. 호모그래피 (화면 펴기 + 180도 회전 보정)
# ======================================================================
def make_homography(quad, rotate180=True):
    """
    화면 꼭짓점(quad: TL,TR,BR,BL) → OUT_W x OUT_H 직사각형으로 보내는 행렬.
    rotate180=True 면 카메라가 폰 앞에서 찍어 상하/좌우가 뒤집힌 것을 바로잡는다.
    """
    if rotate180:
        # TL→(우하), TR→(좌하), BR→(좌상), BL→(우상)  = 180도 회전
        dst = np.array([[OUT_W, OUT_H], [0, OUT_H], [0, 0], [OUT_W, 0]], np.float32)
    else:
        dst = np.array([[0, 0], [OUT_W, 0], [OUT_W, OUT_H], [0, OUT_H]], np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst)


def homographies_stationary(frames, rotate180=True):
    """가만히두고: 중앙값 영상으로 화면을 한 번 검출해 모든 프레임에 같은 H 사용."""
    med = np.median(np.array(frames), axis=0).astype(np.uint8)
    quad = detect_screen(med)
    if quad is None:
        return None, None
    H = make_homography(quad, rotate180)
    return [H] * len(frames), quad


_LK = dict(winSize=(21, 21), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def track_phone_quads(frames, max_move=60.0):
    """
    손에들고: 프레임별 폰 화면 꼭짓점(이미지 좌표)을 추적해 돌려준다.
    방법: 폰 모서리(특징 없음)를 직접 쫓지 않고, 화면 '안쪽 특징점' 수백 개를
          KLT(Lucas-Kanade 광학흐름)로 추적 → 그 이동으로 폰의 변환(이동·회전·크기)을
          RANSAC으로 추정 → 꼭짓점에 적용. 모서리보다 훨씬 안정적이다.
    max_move: 프레임 간 폰 중심 이동 허용 최대치(px). 교수님이 말한 '움직임 상한' —
              이보다 크게 튀면 그 프레임은 무시하고 직전 위치 유지.
    """
    h, w = frames[0].shape[:2]
    n = len(frames)
    quad0, i0 = None, 0
    for i in range(min(8, n)):
        quad0 = detect_screen(frames[i])
        if quad0 is not None:
            i0 = i
            break
    if quad0 is None:
        return None, 0

    def feats(gray, quad):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
        return cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01,
                                       minDistance=5, mask=mask)

    quads = [None] * n
    quad = quad0.astype(np.float32)
    quads[i0] = quad.copy()
    prev = cv2.cvtColor(frames[i0], cv2.COLOR_BGR2GRAY)
    pts = feats(prev, quad)

    for i in range(i0 + 1, n):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        if pts is not None and len(pts) >= 6:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, **_LK)
            ok = st.reshape(-1) == 1
            a, b = pts[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
            if len(a) >= 6:
                M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                   ransacReprojThreshold=3)
                if M is not None:
                    new = cv2.transform(quad.reshape(-1, 1, 2), M).reshape(-1, 2)
                    # 움직임 상한 체크
                    if np.linalg.norm(new.mean(0) - quad.mean(0)) < max_move:
                        quad = new
                pts = b.reshape(-1, 1, 2).astype(np.float32)
        # drift 보정: 이 프레임에서 화면이 직접 검출되고 현재 위치와 가까우면 거기로 스냅
        q_det = detect_screen(frames[i])
        if q_det is not None and np.linalg.norm(q_det.mean(0) - quad.mean(0)) < max_move:
            quad = q_det.astype(np.float32)
            pts = feats(g, quad)
        quads[i] = quad.copy()
        # 특징점이 줄면 현재 폰 영역에서 다시 뽑기
        if pts is None or len(pts) < 40:
            pts = feats(g, quad)
        prev = g

    for i in range(i0):
        quads[i] = quads[i0].copy()
    return quads, i0


def homographies_handheld(frames, rotate180=True, max_move=60.0):
    """손에들고: track_phone_quads로 프레임별 꼭짓점을 얻어 프레임별 H를 만든다."""
    quads, i0 = track_phone_quads(frames, max_move)
    if quads is None:
        return None, None
    Hs = [make_homography(order_quad(q), rotate180) if q is not None else None
          for q in quads]
    return Hs, quads[i0]


# ======================================================================
# 3. 손가락 추적
# ======================================================================
_HANDS = None
def _hands():
    global _HANDS
    if _HANDS is None:
        _HANDS = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.3, min_tracking_confidence=0.3)
    return _HANDS

# 손가락 끝 landmark 번호
FINGER = {"index": 8, "thumb": 4}

def finger_image_points(frames, finger="index"):
    """프레임별 손가락 끝의 '이미지 좌표'(MediaPipe). 못 찾으면 None."""
    lm_id = FINGER[finger]
    h, w = frames[0].shape[:2]
    out = []
    for fr in frames:
        res = _hands().process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark[lm_id]
            out.append((lm.x * w, lm.y * h))
        else:
            out.append(None)
    return out


def finger_image_points_hybrid(frames, finger="index", max_jump=80.0):
    """
    하이브리드 손끝 추적 (MediaPipe + 광학흐름):
      - MediaPipe가 손끝을 잡은 프레임 → 그 값 사용 + 광학흐름 위치를 거기로 재보정(drift 방지)
      - MediaPipe가 놓친 프레임 → 직전 위치에서 광학흐름(KLT)으로 이어서 추적
      - 둘 다 실패하면 직전 위치 유지
    max_jump: MediaPipe 결과가 직전 위치에서 이보다 크게 튀면(오검출 의심) 무시하고 광학흐름 사용.
    반환: 프레임별 이미지 좌표 (처음부터 아무것도 못 잡으면 None).
    """
    lm_id = FINGER[finger]
    h, w = frames[0].shape[:2]
    out = []
    last = None                 # 직전 손끝 위치(이미지 좌표)
    p_lk = None                 # 광학흐름 추적점
    prev_gray = None
    for fr in frames:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        res = _hands().process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        mp_pt = None
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark[lm_id]
            mp_pt = (lm.x * w, lm.y * h)
            # MediaPipe가 갑자기 멀리 튀면 오검출로 보고 버림
            if last is not None and np.hypot(mp_pt[0]-last[0], mp_pt[1]-last[1]) > max_jump:
                mp_pt = None
        if mp_pt is not None:                       # MediaPipe 성공 → 사용 + 재보정
            pos = mp_pt
            p_lk = np.array([[list(mp_pt)]], np.float32)
        elif last is not None and prev_gray is not None:  # 놓침 → 광학흐름으로 메움
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p_lk, None, **_LK)
            if st.reshape(-1)[0] == 1:
                p_lk = nxt
                pos = (float(nxt[0, 0, 0]), float(nxt[0, 0, 1]))
            else:
                pos = last                          # 광학흐름도 실패 → 유지
        else:
            pos = None                              # 아직 한 번도 못 잡음
        out.append(pos)
        if pos is not None:
            last = pos
        prev_gray = gray
    return out


def track_point_image(frames, seed_xy):
    """
    첫 프레임에서 손끝 좌표(seed_xy)를 주면, 그 점을 KLT로 추적해
    프레임별 '이미지 좌표'를 돌려준다. MediaPipe가 손을 못 볼 때(손이 폰을 쥔 경우) 대안.
    """
    pts = []
    p = np.array([[list(seed_xy)]], np.float32)
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    pts.append((float(seed_xy[0]), float(seed_xy[1])))
    for i in range(1, len(frames)):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, **_LK)
        if st.reshape(-1)[0] == 1:
            p = nxt
            pts.append((float(p[0, 0, 0]), float(p[0, 0, 1])))
        else:
            pts.append(pts[-1])      # 놓치면 직전 위치 유지
        prev = g
    return pts


def _to_rectified(img_pts, Hs):
    """이미지 좌표 리스트 → 프레임별 H로 펴진 좌표 리스트."""
    out = []
    for p, H in zip(img_pts, Hs):
        if p is None or H is None:
            out.append(None); continue
        m = cv2.perspectiveTransform(np.array([[[p[0], p[1]]]], np.float32), H)[0, 0]
        out.append([float(m[0]), float(m[1])])
    return out


def track_finger(frames, Hs, finger="index", hybrid=True):
    """프레임별 H로 손가락 끝을 펴진 좌표로 변환.
    hybrid=True(기본): MediaPipe+광학흐름 하이브리드. False: MediaPipe만."""
    img = finger_image_points_hybrid(frames, finger) if hybrid \
          else finger_image_points(frames, finger)
    return _to_rectified(img, Hs)


# ======================================================================
# 4. 격자 맞춤 + 패턴 복원
# ======================================================================
def fit_grid(P, lo=2, hi=98):
    """궤적 bounding box에 3x3 격자를 맞춘다. nodes[0..8] = 점1..9 좌표."""
    P = np.asarray(P, float)
    x0, x1 = np.percentile(P[:, 0], lo), np.percentile(P[:, 0], hi)
    y0, y1 = np.percentile(P[:, 1], lo), np.percentile(P[:, 1], hi)
    gx = [x0, (x0 + x1) / 2, x1]
    gy = [y0, (y0 + y1) / 2, y1]
    nodes = np.array([[gx[i], gy[j]] for j in range(3) for i in range(3)])
    return nodes, (x0, x1, y0, y1)


# 안드로이드 규칙: 두 점을 직선으로 이으면 사이의 점이 자동 선택된다
#   예) 1-3 사이엔 2, 1-9 사이엔 5, 1-7 사이엔 4 ...
_MIDDLE = {(1, 3): 2, (3, 1): 2, (4, 6): 5, (6, 4): 5, (7, 9): 8, (9, 7): 8,
           (1, 7): 4, (7, 1): 4, (2, 8): 5, (8, 2): 5, (3, 9): 6, (9, 3): 6,
           (1, 9): 5, (9, 1): 5, (3, 7): 5, (7, 3): 5}


def _smooth(P, k=5):
    """이동평균으로 추적 떨림을 줄인다."""
    P = np.asarray(P, float)
    if len(P) < k:
        return P
    ker = np.ones(k) / k
    out = P.copy()
    out[2:-2, 0] = np.convolve(P[:, 0], ker, "same")[2:-2]
    out[2:-2, 1] = np.convolve(P[:, 1], ker, "same")[2:-2]
    return out


def _apply_android_rules(seq):
    """
    안드로이드 패턴 규칙 적용:
      1) 연속한 두 점 사이에 자동 선택되는 중간점을 채운다(아직 안 쓴 점만).
      2) 각 점은 한 번만(이미 지난 점/선은 다시 안 지난다).
    """
    out = []
    for i, k in enumerate(seq):
        if i > 0:
            mid = _MIDDLE.get((seq[i - 1], k))
            if mid and mid not in out:
                out.append(mid)
        if not out or out[-1] != k:
            out.append(k)
    uniq = []
    for k in out:
        if k not in uniq:
            uniq.append(k)
    return uniq


def recover_pattern(P, cell_frac=0.35):
    """
    펴진 궤적 P → 패턴 점 순서(1~9 리스트).
    방법: 궤적을 매끄럽게 한 뒤 RDP(Douglas-Peucker)로 '꺾이는 꼭짓점'만 뽑고,
          각 꼭짓점을 가까운 격자점에 스냅 → 안드로이드 규칙(중간점 채움 + 중복제거).
    이렇게 하면 점 사이를 지나갈 때 거쳐가는 칸이 점으로 잘못 잡히는 걸 막는다.
      cell_frac: RDP 민감도. 격자 한 칸 크기의 몇 배를 '같은 직선'으로 볼지.
                 작을수록 꼭짓점을 많이 남김.
    """
    P = _smooth(P)
    nodes, (x0, x1, y0, y1) = fit_grid(P)
    cell = max((x1 - x0) / 2, (y1 - y0) / 2, 1)      # 격자 한 칸 크기
    eps = cell_frac * cell
    verts = cv2.approxPolyDP(P.reshape(-1, 1, 2).astype(np.float32),
                             eps, False).reshape(-1, 2)
    seq = [int(np.argmin(np.sum((nodes - v) ** 2, axis=1))) + 1 for v in verts]
    # 바로 이어지는 중복 제거
    dedup = []
    for k in seq:
        if not dedup or dedup[-1] != k:
            dedup.append(k)
    return _apply_android_rules(dedup)


# ======================================================================
# 5. 한 영상 처리 (최상위 함수)
# ======================================================================
def process_video(path, mode="stationary", finger=None, rotate180=True,
                  manual_finger=None):
    """
    path          : 영상 경로
    mode          : "stationary"(가만히두고) 또는 "handheld"(손에들고)
    finger        : "index"(검지)/"thumb"(엄지). 생략 시 가만히=검지, 손에들고=엄지
    manual_finger : (x,y). 첫 프레임의 손끝 좌표를 직접 주면 MediaPipe 대신
                    그 점을 광학흐름으로 추적한다(손이 폰을 쥔 손에들고용).
    반환          : dict(sequence, points, nodes, quad)
    """
    if finger is None:
        finger = "thumb" if mode == "handheld" else "index"
    frames = read_frames(path)
    if mode == "handheld":
        Hs, quad = homographies_handheld(frames, rotate180)
    else:
        Hs, quad = homographies_stationary(frames, rotate180)
    if Hs is None:
        raise RuntimeError("화면 검출 실패 — 조명/각도를 확인하세요.")

    if manual_finger is not None:
        raw = _to_rectified(track_point_image(frames, manual_finger), Hs)
    else:
        raw = track_finger(frames, Hs, finger)
    pts = [p for p in raw if p is not None]
    if len(pts) < 5:
        raise RuntimeError("손가락 추적 실패 — 손가락이 화면 안에 보이는지 확인하세요.")

    nodes, _ = fit_grid(pts)
    seq = recover_pattern(pts)
    return dict(sequence=seq, points=pts, nodes=nodes, quad=quad,
                mode=mode, finger=finger)
