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


def homographies_handheld(frames, rotate180=True, max_move=60.0):
    """
    손에들고: 첫 프레임에서 화면을 잡고, KLT(Lucas-Kanade 광학흐름)로
    꼭짓점이 프레임마다 어디로 움직였는지 추적해 프레임별 H를 만든다.
    max_move: 프레임 간 꼭짓점 이동 허용 최대치(px). 교수님이 말한 '움직임 상한'.
    """
    h, w = frames[0].shape[:2]
    # 화면이 처음 잡히는 프레임 찾기
    quad0, i0 = None, 0
    for i in range(min(8, len(frames))):
        quad0 = detect_screen(frames[i])
        if quad0 is not None:
            i0 = i
            break
    if quad0 is None:
        return None, None

    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    prev_gray = cv2.cvtColor(frames[i0], cv2.COLOR_BGR2GRAY)
    cur = quad0.reshape(-1, 1, 2).astype(np.float32)   # 추적할 꼭짓점 4개

    Hs = [None] * len(frames)
    Hs[i0] = make_homography(order_quad(cur.reshape(4, 2)), rotate180)

    for i in range(i0 + 1, len(frames)):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, g, cur, None, **lk)
        # 순방향-역방향 검증: 되돌렸을 때 제자리로 오는 점만 신뢰
        back, _, _ = cv2.calcOpticalFlowPyrLK(g, prev_gray, nxt, None, **lk)
        fb = np.linalg.norm((cur - back).reshape(-1, 2), axis=1)
        mv = np.linalg.norm((nxt - cur).reshape(-1, 2), axis=1)
        good = (st.reshape(-1) == 1) & (fb < 2.0) & (mv < max_move)
        if good.sum() >= 3:                     # 4점 중 3점 이상 믿을 만하면 갱신
            cur = nxt
            Hs[i] = make_homography(order_quad(cur.reshape(4, 2)), rotate180)
        else:
            Hs[i] = Hs[i - 1]                   # 아니면 직전 H 유지
        prev_gray = g

    for i in range(i0):                         # 앞쪽 비어있는 프레임 채우기
        Hs[i] = Hs[i0]
    return Hs, quad0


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

def track_finger(frames, Hs, finger="index"):
    """프레임별 H로 손가락 끝을 펴진 좌표로 변환. 반환: [[x,y] 또는 None, ...]"""
    lm_id = FINGER[finger]
    h, w = frames[0].shape[:2]
    out = []
    for fr, H in zip(frames, Hs):
        if H is None:
            out.append(None); continue
        res = _hands().process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark[lm_id]
            p = np.array([[[lm.x * w, lm.y * h]]], np.float32)
            m = cv2.perspectiveTransform(p, H)[0, 0]
            out.append([float(m[0]), float(m[1])])
        else:
            out.append(None)
    return out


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


def recover_pattern(P, min_dwell=2):
    """
    펴진 궤적 P → 패턴 점 순서(1~9 리스트).
    각 점을 가장 가까운 격자점에 스냅 → 연속 중복 제거 →
    'min_dwell 프레임 이상 머문' 점만 남겨 통과(transit) 잡음을 줄인다.
    """
    P = np.asarray(P, float)
    nodes, _ = fit_grid(P)
    labels = [int(np.argmin(np.sum((nodes - p) ** 2, axis=1))) for p in P]

    # 연속 구간(run)으로 묶기
    runs = []
    i = 0
    while i < len(labels):
        j = i
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        runs.append((labels[i], j - i))
        i = j
    seq = [k for k, cnt in runs if cnt >= min_dwell]

    # 바로 이어지는 중복 제거
    out = []
    for k in seq:
        if not out or out[-1] != k:
            out.append(k)
    return [k + 1 for k in out]


# ======================================================================
# 5. 한 영상 처리 (최상위 함수)
# ======================================================================
def process_video(path, mode="stationary", finger=None, rotate180=True):
    """
    path   : 영상 경로
    mode   : "stationary"(가만히두고) 또는 "handheld"(손에들고)
    finger : "index"(검지)/"thumb"(엄지). 생략 시 가만히=검지, 손에들고=엄지
    반환   : dict(sequence, points, nodes, quad)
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

    raw = track_finger(frames, Hs, finger)
    pts = [p for p in raw if p is not None]
    if len(pts) < 5:
        raise RuntimeError("손가락 추적 실패 — 손가락이 화면 안에 보이는지 확인하세요.")

    nodes, _ = fit_grid(pts)
    seq = recover_pattern(pts)
    return dict(sequence=seq, points=pts, nodes=nodes, quad=quad,
                mode=mode, finger=finger)
