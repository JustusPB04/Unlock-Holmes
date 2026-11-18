import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception as e:
    mp = None
    MP_IMPORT_ERROR = e
else:
    MP_IMPORT_ERROR = None


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_INIT = 'UnlockHolmes Step 2 - fingertip select'

FINGERTIP_IDS = [4, 8, 12, 16, 20]

FINGERTIP_NAMES = {
    4: 'thumb_tip',
    8: 'index_tip',
    12: 'middle_tip',
    16: 'ring_tip',
    20: 'pinky_tip',
}


@dataclass
class Config:
    max_num_hands: int = 2
    min_det: float = 0.55
    min_track: float = 0.55

    redetect_interval: int = 2
    max_redetect_dist: float = 75.0

    klt_features: int = 50
    klt_radius: int = 35
    klt_min_features: int = 5
    klt_fb_threshold: float = 2.0

    max_jump: float = 65.0
    max_lost_frames: int = 8

    kalman_process_noise: float = 0.03
    kalman_measurement_noise: float = 5.0

    max_correction_offset: float = 35.0


CFG = Config()


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Candidate:
    cid: int
    hand_index: int
    handedness: str
    landmark_id: int
    landmark_name: str
    x: float
    y: float


# ============================================================
# MEDIAPIPE HAND DETECTOR
# ============================================================

class HandDetector:

    def __init__(self):

        if mp is None or not hasattr(mp, 'solutions'):
            raise RuntimeError(
                'MediaPipe Solutions API unavailable. '
                'Install mediapipe==0.10.21'
            )

        self.mp_hands = mp.solutions.hands

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=CFG.max_num_hands,
            min_detection_confidence=CFG.min_det,
            min_tracking_confidence=CFG.min_track,
            model_complexity=1,
        )

        self.drawer = mp.solutions.drawing_utils
        self.styles = mp.solutions.drawing_styles

    def detect(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        return self.hands.process(rgb)

    def candidates(self, frame):

        results = self.detect(frame)

        h, w = frame.shape[:2]

        candidates = []

        if not results.multi_hand_landmarks:
            return candidates, results

        handed = []

        if results.multi_handedness:
            for item in results.multi_handedness:
                handed.append(
                    item.classification[0].label
                )

        for hi, hand in enumerate(
            results.multi_hand_landmarks
        ):

            label = (
                handed[hi]
                if hi < len(handed)
                else 'Unknown'
            )

            for lid in FINGERTIP_IDS:

                lm = hand.landmark[lid]

                candidates.append(
                    Candidate(
                        cid=len(candidates) + 1,
                        hand_index=hi,
                        handedness=label,
                        landmark_id=lid,
                        landmark_name=FINGERTIP_NAMES[lid],
                        x=float(lm.x * w),
                        y=float(lm.y * h),
                    )
                )

        return candidates, results

    def close(self):
        self.hands.close()


# ============================================================
# INITIAL FRAME VISUALIZATION
# ============================================================

def draw_init_frame(
    frame,
    detector,
    candidates,
    results,
    selected_id=None
):

    out = frame.copy()

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            detector.drawer.draw_landmarks(
                out,
                hand,
                detector.mp_hands.HAND_CONNECTIONS,
                detector.styles.get_default_hand_landmarks_style(),
                detector.styles.get_default_hand_connections_style(),
            )

    for c in candidates:

        color = (0, 255, 255)

        if c.landmark_id == 8:
            color = (0, 200, 0)

        if c.cid == selected_id:
            color = (0, 0, 255)

        cv2.circle(
            out,
            (int(c.x), int(c.y)),
            10,
            color,
            -1
        )

        cv2.circle(
            out,
            (int(c.x), int(c.y)),
            14,
            (255, 255, 255),
            2
        )

        label = (
            f'{c.cid}:'
            f'{c.handedness[0]}-'
            f'{c.landmark_name}'
        )

        cv2.putText(
            out,
            label,
            (int(c.x) + 8, int(c.y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            out,
            label,
            (int(c.x) + 8, int(c.y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA
        )

    lines = [
        'Select a fingertip candidate',
        'Mouse: left click on candidate',
        'Keys: number to select | W or ENTER save | Q quit',
        'Green: index | Yellow: other fingers | Red: selection',
    ]

    for i, line in enumerate(lines):

        cv2.putText(
            out,
            line,
            (20, 30 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return out


# ============================================================
# CANDIDATE SELECTION
# ============================================================

def find_nearest_candidate(
    candidates,
    x,
    y,
    max_dist=30.0
):

    best = None
    best_distance = float('inf')

    for c in candidates:

        distance = math.hypot(
            c.x - x,
            c.y - y
        )

        if distance < best_distance and distance <= max_dist:

            best_distance = distance
            best = c.cid

    return best


def pick_candidate_ui(
    frame,
    detector,
    candidates,
    results
):

    if not candidates:
        raise RuntimeError(
            'No fingertip candidates were found.'
        )

    state = {
        'selected': None
    }

    def on_mouse(event, x, y, flags, userdata):

        if event == cv2.EVENT_LBUTTONDOWN:

            cid = find_nearest_candidate(
                candidates,
                x,
                y
            )

            if cid is not None:
                state['selected'] = cid

    cv2.namedWindow(
        WINDOW_INIT,
        cv2.WINDOW_NORMAL
    )

    cv2.setMouseCallback(
        WINDOW_INIT,
        on_mouse
    )

    try:

        while True:

            vis = draw_init_frame(
                frame,
                detector,
                candidates,
                results,
                state['selected']
            )

            cv2.imshow(
                WINDOW_INIT,
                vis
            )

            key = cv2.waitKey(30) & 0xFF

            if ord('1') <= key <= ord('9'):

                cid = key - ord('0')

                if any(c.cid == cid for c in candidates):
                    state['selected'] = cid

            elif key in (13, ord('w'), ord('W')):

                if state['selected'] is None:
                    print('[WARN] Select a candidate first.')
                    continue

                break

            elif key in (ord('q'), 27):

                raise SystemExit(
                    'User cancelled fingertip selection.'
                )

    finally:

        cv2.destroyWindow(WINDOW_INIT)

    for c in candidates:

        if c.cid == state['selected']:
            return c

    raise RuntimeError(
        'Selected candidate disappeared unexpectedly.'
    )
# ============================================================
# MANUAL FINGERTIP SELECTION
# ============================================================

def select_manual_tip(frame, selected):

    window = 'UnlockHolmes Step2 - click actual fingertip'

    state = {'pt': None}

    h, w = frame.shape[:2]

    scale = min(2.0, 1400.0 / max(w, h))
    scale = max(1.0, scale)

    def mouse(event, x, y, flags, userdata):

        if event == cv2.EVENT_LBUTTONDOWN:

            state['pt'] = (
                min(w - 1.0, x / scale),
                min(h - 1.0, y / scale)
            )

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)

    try:

        while True:

            vis = frame.copy()

            cv2.circle(
                vis,
                (round(selected.x), round(selected.y)),
                7,
                (0, 255, 255),
                -1
            )

            if state['pt'] is not None:

                pt = tuple(round(v) for v in state['pt'])

                cv2.circle(
                    vis,
                    pt,
                    6,
                    (0, 0, 255),
                    -1
                )

                cv2.line(
                    vis,
                    (
                        round(selected.x),
                        round(selected.y)
                    ),
                    pt,
                    (255, 255, 255),
                    2
                )

            cv2.putText(
                vis,
                'YELLOW: MediaPipe | CLICK actual tip RED | ENTER save | R retry | Q exit',
                (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            if scale != 1.0:

                vis = cv2.resize(
                    vis,
                    (
                        round(w * scale),
                        round(h * scale)
                    )
                )

            cv2.imshow(window, vis)

            key = cv2.waitKey(30) & 0xFF

            if key in (13, ord('w'), ord('W')):

                if state['pt'] is not None:
                    return state['pt']

            elif key in (ord('r'), ord('R')):

                state['pt'] = None

            elif key in (27, ord('q'), ord('Q')):

                raise SystemExit(
                    'Manual fingertip selection cancelled.'
                )

            if cv2.getWindowProperty(
                window,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                raise SystemExit(
                    'Selection window closed.'
                )

    finally:

        cv2.destroyWindow(window)


# ============================================================
# LOCAL FINGERTIP COORDINATE SYSTEM
# ============================================================

def local_tip_frame(
    hand,
    tip_id,
    width,
    height
):

    tip = hand.landmark[tip_id]
    joint = hand.landmark[tip_id - 1]

    tip_xy = np.array(
        [
            tip.x * width,
            tip.y * height
        ],
        dtype=np.float64
    )

    joint_xy = np.array(
        [
            joint.x * width,
            joint.y * height
        ],
        dtype=np.float64
    )

    vec = tip_xy - joint_xy

    length = float(np.linalg.norm(vec))

    if length < 2:
        return None

    tangent = vec / length

    normal = np.array([
        -tangent[1],
        tangent[0]
    ])

    return tip_xy, tangent, normal, length


# ============================================================
# HAND IDENTIFICATION
# ============================================================

def get_hand_for_selection(
    result,
    selected,
    width,
    height,
    ref_pt=None
):

    if not result.multi_hand_landmarks:
        return None

    options = []

    for i, hand in enumerate(
        result.multi_hand_landmarks
    ):

        label = 'Unknown'

        if (
            result.multi_handedness
            and i < len(result.multi_handedness)
        ):

            label = (
                result.multi_handedness[i]
                .classification[0].label
            )

        if (
            selected.handedness != 'Unknown'
            and label != selected.handedness
        ):
            continue

        tip = hand.landmark[selected.landmark_id]

        xy = (
            float(tip.x * width),
            float(tip.y * height)
        )

        reference = (
            ref_pt
            if ref_pt is not None
            else (selected.x, selected.y)
        )

        distance = math.hypot(
            xy[0] - reference[0],
            xy[1] - reference[1]
        )

        options.append(
            (distance, hand)
        )

    if not options:
        return None

    options.sort(
        key=lambda item: item[0]
    )

    if ref_pt is not None and options[0][0] > 120:
        return None

    return options[0][1]


# ============================================================
# MANUAL CALIBRATION
# ============================================================

def calibration_from_click(
    hand,
    selected,
    clicked,
    width,
    height
):

    basis = local_tip_frame(
        hand,
        selected.landmark_id,
        width,
        height
    )

    if basis is None:

        raise RuntimeError(
            'TIP-DIP segment too short to calibrate.'
        )

    tip, tangent, normal, length = basis

    delta = (
        np.array(clicked, dtype=np.float64)
        - tip
    )

    a = float(
        np.dot(delta, tangent) / length
    )

    b = float(
        np.dot(delta, normal) / length
    )

    return a, b


# ============================================================
# MANUAL CORRECTION
# ============================================================

def find_manual_correction(
    hand,
    selected,
    width,
    height,
    a,
    b
):

    if hand is None:
        return None

    basis = local_tip_frame(
        hand,
        selected.landmark_id,
        width,
        height
    )

    if basis is None:
        return None

    tip, tangent, normal, length = basis

    offset = length * (
        a * tangent + b * normal
    )

    if np.linalg.norm(offset) > CFG.max_correction_offset:
        return None

    return (
        tuple(map(float, tip)),
        tuple(map(float, offset))
    )


# ============================================================
# POINT HELPERS
# ============================================================

def clamp_point(pt, shape):

    h, w = shape[:2]

    x = min(
        max(float(pt[0]), 0.0),
        w - 1.0
    )

    y = min(
        max(float(pt[1]), 0.0),
        h - 1.0
    )

    return x, y


def point_distance(a, b):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )
# ============================================================
# KALMAN FILTER
# ============================================================

class PointKalman:

    def __init__(self, x, y):

        self.kf = cv2.KalmanFilter(4, 2)

        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ],
            dtype=np.float32
        )

        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ],
            dtype=np.float32
        )

        self.kf.processNoiseCov = (
            np.eye(4, dtype=np.float32)
            * CFG.kalman_process_noise
        )

        self.kf.measurementNoiseCov = (
            np.eye(2, dtype=np.float32)
            * CFG.kalman_measurement_noise
        )

        self.kf.errorCovPost = (
            np.eye(4, dtype=np.float32) * 10
        )

        self.kf.statePost = np.array(
            [
                [x],
                [y],
                [0],
                [0]
            ],
            dtype=np.float32
        )

    def predict(self):

        prediction = self.kf.predict()

        return (
            float(prediction[0, 0]),
            float(prediction[1, 0])
        )

    def correct(self, point):

        measurement = np.array(
            [
                [point[0]],
                [point[1]]
            ],
            dtype=np.float32
        )

        corrected = self.kf.correct(measurement)

        return (
            float(corrected[0, 0]),
            float(corrected[1, 0])
        )


# ============================================================
# KLT FEATURE TRACKING
# ============================================================

def create_klt_features(gray, point):

    x, y = point

    mask = np.zeros_like(gray)

    radius = CFG.klt_radius

    x1 = max(0, int(x - radius))
    y1 = max(0, int(y - radius))

    x2 = min(gray.shape[1], int(x + radius))
    y2 = min(gray.shape[0], int(y + radius))

    mask[y1:y2, x1:x2] = 255

    features = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=CFG.klt_features,
        qualityLevel=0.01,
        minDistance=4,
        blockSize=5,
        mask=mask
    )

    if features is None or len(features) < CFG.klt_min_features:
        return None

    return features.astype(np.float32)


def track_klt(
    prev_gray,
    gray,
    prev_features,
    previous_center
):

    if prev_features is None:
        return None, None, 0

    next_features, status, _ = (
        cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray,
            prev_features,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        )
    )

    if next_features is None or status is None:
        return None, None, 0

    back_features, back_status, _ = (
        cv2.calcOpticalFlowPyrLK(
            gray,
            prev_gray,
            next_features,
            None,
            winSize=(21, 21),
            maxLevel=3
        )
    )

    if back_features is None or back_status is None:
        return None, None, 0

    old_points = prev_features.reshape(-1, 2)
    new_points = next_features.reshape(-1, 2)
    back_points = back_features.reshape(-1, 2)

    status = status.reshape(-1)
    back_status = back_status.reshape(-1)

    valid = (
        (status == 1)
        & (back_status == 1)
    )

    fb_errors = np.linalg.norm(
        old_points - back_points,
        axis=1
    )

    valid &= (
        fb_errors < CFG.klt_fb_threshold
    )

    if np.count_nonzero(valid) < CFG.klt_min_features:
        return None, None, 0

    old_valid = old_points[valid]
    new_valid = new_points[valid]

    displacement = new_valid - old_valid

    median_displacement = np.median(
        displacement,
        axis=0
    )

    predicted_center = (
        previous_center[0] + median_displacement[0],
        previous_center[1] + median_displacement[1]
    )

    # Keep features close to the tracked fingertip region.
    residual = np.linalg.norm(
        displacement - median_displacement,
        axis=1
    )

    consistent = residual < 5.0

    if np.count_nonzero(consistent) < CFG.klt_min_features:
        return None, None, 0

    good_features = new_valid[consistent]

    # Recenter the feature cloud around its median motion.
    new_center = predicted_center

    # Keep the surviving points for the next frame.
    features = good_features.reshape(-1, 1, 2).astype(
        np.float32
    )

    return new_center, features, len(features)


# ============================================================
# MEDIAPIPE MATCHING
# ============================================================

def nearest_same_landmark(
    candidates,
    selected,
    reference,
    max_dist=None
):

    if max_dist is None:
        max_dist = CFG.max_redetect_dist

    best = None
    best_distance = float('inf')

    for candidate in candidates:

        if candidate.landmark_id != selected.landmark_id:
            continue

        if (
            selected.handedness != 'Unknown'
            and candidate.handedness != selected.handedness
        ):
            continue

        distance = point_distance(
            (candidate.x, candidate.y),
            reference
        )

        if distance < best_distance and distance <= max_dist:

            best_distance = distance
            best = candidate

    return best


def reliable_mediapipe_match(
    detector,
    frame,
    selected,
    reference
):

    candidates, results = detector.candidates(frame)

    match = nearest_same_landmark(
        candidates,
        selected,
        reference
    )

    if match is None:
        return None, results

    return (
        (match.x, match.y),
        results
    )


# ============================================================
# TRACKING VALIDATION
# ============================================================

def validate_measurement(
    measurement,
    prediction,
    max_jump=None
):

    if measurement is None:
        return False

    if max_jump is None:
        max_jump = CFG.max_jump

    distance = point_distance(
        measurement,
        prediction
    )

    return distance <= max_jump


# ============================================================
# INITIAL TRACKING STATE
# ============================================================

def initialize_tracking(gray, initial_point):

    features = create_klt_features(
        gray,
        initial_point
    )

    kalman = PointKalman(
        initial_point[0],
        initial_point[1]
    )

    return {
        'kalman': kalman,
        'features': features,
        'center': tuple(initial_point),
        'lost_frames': 0,
        'last_mediapipe': tuple(initial_point),
    }


# ============================================================
# TRACKING UPDATE
# ============================================================

def update_tracking(
    state,
    previous_gray,
    gray,
    frame,
    detector,
    selected,
    frame_index,
    start_frame
):

    kalman = state['kalman']

    prediction = kalman.predict()

    klt_point = None
    mp_point = None

    # --------------------------------------------------------
    # 1. KLT tracking
    # --------------------------------------------------------

    if previous_gray is not None:

        klt_point, new_features, feature_count = track_klt(
            previous_gray,
            gray,
            state['features'],
            state['center']
        )

        if klt_point is not None:

            if validate_measurement(
                klt_point,
                prediction
            ):

                state['features'] = new_features
            else:
                klt_point = None

    # --------------------------------------------------------
    # 2. Periodic MediaPipe detection
    # --------------------------------------------------------

    need_redetection = (
        (frame_index - start_frame)
        % max(1, CFG.redetect_interval) == 0
        or klt_point is None
        or state['lost_frames'] > 0
    )

    if need_redetection:

        reference = (
            klt_point
            if klt_point is not None
            else prediction
        )

        mp_point, _ = reliable_mediapipe_match(
            detector,
            frame,
            selected,
            reference
        )

    # --------------------------------------------------------
    # 3. Choose reliable measurement
    # --------------------------------------------------------

    measurement = None
    source = 'lost'

    if klt_point is not None and mp_point is not None:

        disagreement = point_distance(
            klt_point,
            mp_point
        )

        if disagreement < 25:

            # MediaPipe and KLT agree.
            measurement = (
                0.4 * np.array(klt_point)
                + 0.6 * np.array(mp_point)
            )

            source = 'fused'

        elif validate_measurement(mp_point, prediction, 40):

            # Prefer the detector when the optical flow drifts.
            measurement = mp_point
            source = 'mediapipe'

        else:

            measurement = klt_point
            source = 'klt'

    elif mp_point is not None:

        if validate_measurement(mp_point, prediction, 55):

            measurement = mp_point
            source = 'mediapipe'

    elif klt_point is not None:

        measurement = klt_point
        source = 'klt'

    # --------------------------------------------------------
    # 4. Recover from tracking loss
    # --------------------------------------------------------

    if measurement is None:

        state['lost_frames'] += 1

        if state['lost_frames'] > CFG.max_lost_frames:

            return None, None, 'lost', None

        # During short loss, use prediction only.
        state['center'] = prediction

        return prediction, None, 'predicted', None

    # --------------------------------------------------------
    # 5. Kalman correction
    # --------------------------------------------------------

    state['lost_frames'] = 0

    filtered_point = kalman.correct(
        measurement
    )

    filtered_point = clamp_point(
        filtered_point,
        frame.shape
    )

    state['center'] = filtered_point

    # --------------------------------------------------------
    # 6. Refresh KLT features
    # --------------------------------------------------------

    if (
        state['features'] is None
        or len(state['features']) < CFG.klt_min_features
        or source in ('mediapipe', 'fused')
    ):

        state['features'] = create_klt_features(
            gray,
            filtered_point
        )

    if source == 'mediapipe':
        state['last_mediapipe'] = mp_point

    return (
        filtered_point,
        mp_point,
        source,
        klt_point
    )

# ============================================================
# TRACKING VISUALIZATION
# ============================================================

def draw_tracking_overlay(
    frame,
    raw_point,
    corrected_point,
    mp_point,
    source,
    frame_no,
    correction_status
):

    out = frame.copy()

    if mp_point is not None:
        cv2.circle(
            out,
            tuple(map(int, mp_point)),
            7,
            (255, 0, 255),
            2
        )

        cv2.putText(
            out,
            'MP',
            (int(mp_point[0]) + 8, int(mp_point[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 255),
            2
        )

    if raw_point is not None:
        cv2.circle(
            out,
            tuple(map(lambda v: int(round(v)), raw_point)),
            6,
            (0, 255, 255),
            -1
        )

        cv2.putText(
            out,
            'RAW',
            (int(raw_point[0]) + 8, int(raw_point[1]) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    if corrected_point is not None:
        cv2.circle(
            out,
            tuple(map(lambda v: int(round(v)), corrected_point)),
            6,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            out,
            'CORRECTED',
            (int(corrected_point[0]) + 8, int(corrected_point[1]) + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

        if raw_point is not None:
            cv2.line(
                out,
                tuple(map(int, raw_point)),
                tuple(map(int, corrected_point)),
                (255, 255, 255),
                1
            )

    cv2.putText(
        out,
        f'FRAME: {frame_no} | {source} | {correction_status}',
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return out


# ============================================================
# META FILE
# ============================================================

def read_meta(meta_path):

    with open(
        meta_path,
        'r',
        encoding='utf-8'
    ) as f:

        return json.load(f)

# ============================================================
# COMPLETE VIDEO TRACKING
# ============================================================

def run_tracking(
    video_path,
    start_frame,
    end_frame,
    init_frame,
    selected,
    out_dir,
    redetect_interval=2,
    max_redetect_dist=75.0,
    show=False,
    calibration=(0.0, 0.0),
    clicked_pt=None
):

    CFG.redetect_interval = max(1, redetect_interval)
    CFG.max_redetect_dist = max_redetect_dist

    detector = HandDetector()
    correction_detector = HandDetector()

    a, b = calibration

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        detector.close()
        correction_detector.close()
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(out_dir, exist_ok=True)

    overlay_path = os.path.join(out_dir, 'finger_overlay.mp4')
    csv_path = os.path.join(out_dir, 'finger.csv')
    init_path = os.path.join(out_dir, 'finger_init.jpg')

    video_writer = cv2.VideoWriter(
        overlay_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    if not video_writer.isOpened():
        cap.release()
        detector.close()
        correction_detector.close()
        raise RuntimeError('Could not create output video.')

    try:

        # ----------------------------------------------------
        # Save initialization frame
        # ----------------------------------------------------

        cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)
        ok, init_img = cap.read()

        if not ok:
            raise RuntimeError('Failed to read initialization frame.')

        init_candidates, init_results = detector.candidates(init_img)

        init_vis = draw_init_frame(
            init_img,
            detector,
            init_candidates,
            init_results,
            selected.cid
        )

        if clicked_pt is not None:
            cv2.circle(
                init_vis,
                tuple(round(v) for v in clicked_pt),
                7,
                (0, 0, 255),
                -1
            )

        cv2.imwrite(init_path, init_vis)

        # ----------------------------------------------------
        # Initialize tracker
        # ----------------------------------------------------

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        ok, first_frame = cap.read()

        if not ok:
            raise RuntimeError('Failed to read tracking start frame.')

        previous_gray = cv2.cvtColor(
            first_frame,
            cv2.COLOR_BGR2GRAY
        )

        initial_point = (selected.x, selected.y)

        state = initialize_tracking(
            previous_gray,
            initial_point
        )

        if state['features'] is None:
            print(
                '[WARN] Few KLT features found. '
                'MediaPipe will be used more frequently.'
            )

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        fieldnames = [
            'frame',
            'time_sec',
            'x',
            'y',
            'source',
            'raw_x',
            'raw_y',
            'corrected_x',
            'corrected_y',
            'correction_status',
            'mp_x',
            'mp_y',
            'klt_x',
            'klt_y'
        ]

        with open(
            csv_path,
            'w',
            newline='',
            encoding='utf-8'
        ) as csv_file:

            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            csv_writer.writeheader()

            previous_gray_local = None

            # ------------------------------------------------
            # Main loop
            # ------------------------------------------------

            for frame_idx in range(start_frame, end_frame + 1):

                if frame_idx == start_frame:
                    frame = first_frame.copy()
                else:
                    ok, frame = cap.read()

                    if not ok:
                        break

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                if frame_idx == start_frame:

                    raw_point = initial_point
                    mp_point = None
                    klt_point = None
                    source = 'init'

                else:

                    (
                        raw_point,
                        mp_point,
                        source,
                        klt_point
                    ) = update_tracking(
                        state,
                        previous_gray_local,
                        gray,
                        frame,
                        detector,
                        selected,
                        frame_idx,
                        start_frame
                    )

                # --------------------------------------------
                # Manual fingertip correction
                # --------------------------------------------

                corrected = None

                if raw_point is not None:

                    result = correction_detector.detect(frame)

                    hand = get_hand_for_selection(
                        result,
                        selected,
                        width,
                        height,
                        raw_point
                    )

                    correction = find_manual_correction(
                        hand,
                        selected,
                        width,
                        height,
                        a,
                        b
                    )

                    if correction is not None:

                        _, offset = correction

                        corrected = clamp_point(
                            (
                                raw_point[0] + offset[0],
                                raw_point[1] + offset[1]
                            ),
                            frame.shape
                        )

                final_point = (
                    corrected
                    if corrected is not None
                    else raw_point
                )

                correction_status = (
                    'corrected'
                    if corrected is not None
                    else (
                        'raw_fallback'
                        if raw_point is not None
                        else 'lost'
                    )
                )

                # --------------------------------------------
                # Visualization
                # --------------------------------------------

                vis = draw_tracking_overlay(
                    frame,
                    raw_point,
                    corrected,
                    mp_point,
                    source,
                    frame_idx,
                    correction_status
                )

                video_writer.write(vis)

                if show:

                    cv2.imshow(
                        'UnlockHolmes Step 2 - tracking',
                        vis
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key in (27, ord('q')):
                        break

                # --------------------------------------------
                # CSV output
                # --------------------------------------------

                csv_writer.writerow({

                    'frame': frame_idx,

                    'time_sec': round(
                        frame_idx / fps,
                        4
                    ),

                    'x': (
                        ''
                        if final_point is None
                        else round(final_point[0], 3)
                    ),

                    'y': (
                        ''
                        if final_point is None
                        else round(final_point[1], 3)
                    ),

                    'raw_x': (
                        ''
                        if raw_point is None
                        else round(raw_point[0], 3)
                    ),

                    'raw_y': (
                        ''
                        if raw_point is None
                        else round(raw_point[1], 3)
                    ),

                    'corrected_x': (
                        ''
                        if corrected is None
                        else round(corrected[0], 3)
                    ),

                    'corrected_y': (
                        ''
                        if corrected is None
                        else round(corrected[1], 3)
                    ),

                    'correction_status': correction_status,

                    'source': source,

                    'mp_x': (
                        ''
                        if mp_point is None
                        else round(mp_point[0], 3)
                    ),

                    'mp_y': (
                        ''
                        if mp_point is None
                        else round(mp_point[1], 3)
                    ),

                    'klt_x': (
                        ''
                        if klt_point is None
                        else round(klt_point[0], 3)
                    ),

                    'klt_y': (
                        ''
                        if klt_point is None
                        else round(klt_point[1], 3)
                    )

                })

                previous_gray_local = gray.copy()

                if frame_idx % 30 == 0:
                    print(
                        f'[INFO] Processed frame {frame_idx}'
                    )

    finally:

        video_writer.release()
        cap.release()

        detector.close()
        correction_detector.close()

        cv2.destroyAllWindows()

    return overlay_path, csv_path, init_path

# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description='UnlockHolmes Step 2: improved fingertip tracking'
    )

    ap.add_argument('--video', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out', required=True)

    ap.add_argument(
        '--init-frame',
        type=int,
        default=None
    )

    ap.add_argument(
        '--redetect-interval',
        type=int,
        default=2
    )

    ap.add_argument(
        '--show',
        action='store_true'
    )

    args = ap.parse_args()

    # --------------------------------------------------------
    # Read metadata
    # --------------------------------------------------------

    meta = read_meta(args.meta)

    start_frame = int(meta['start_frame'])
    end_frame = int(meta['end_frame'])

    init_frame = (
        int(args.init_frame)
        if args.init_frame is not None
        else start_frame
    )

    if init_frame != start_frame:
        ap.error(
            '--init-frame must equal start_frame.'
        )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    detector = HandDetector()

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        detector.close()
        raise RuntimeError(
            f'Cannot open video: {args.video}'
        )

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        init_frame
    )

    ok, frame = cap.read()

    cap.release()

    if not ok:
        detector.close()
        raise RuntimeError(
            f'Failed to read frame {init_frame}.'
        )

    # --------------------------------------------------------
    # Detect fingertip candidates
    # --------------------------------------------------------

    candidates, results = detector.candidates(frame)

    print('\nDetected fingertip candidates:')

    for c in candidates:

        print(
            f' {c.cid}: hand={c.hand_index} '
            f'{c.handedness}, '
            f'{c.landmark_name}, '
            f'x={c.x:.1f}, y={c.y:.1f}'
        )

    # --------------------------------------------------------
    # Select fingertip
    # --------------------------------------------------------

    selected = pick_candidate_ui(
        frame,
        detector,
        candidates,
        results
    )

    print(
        f'\n[INFO] Selected: '
        f'{selected.handedness} / '
        f'{selected.landmark_name}'
    )

    hand = get_hand_for_selection(
        results,
        selected,
        frame.shape[1],
        frame.shape[0]
    )

    if hand is None:
        detector.close()
        raise RuntimeError(
            'Selected hand disappeared.'
        )

    # --------------------------------------------------------
    # Manual fingertip calibration
    # --------------------------------------------------------

    clicked_pt = select_manual_tip(
        frame,
        selected
    )

    calibration = calibration_from_click(
        hand,
        selected,
        clicked_pt,
        frame.shape[1],
        frame.shape[0]
    )

    print(
        '[INFO] Calibration:',
        calibration
    )

    detector.close()

    # --------------------------------------------------------
    # Save selection information
    # --------------------------------------------------------

    os.makedirs(
        args.out,
        exist_ok=True
    )

    selection_info = {

        'selected_candidate_id': selected.cid,

        'hand_index': selected.hand_index,

        'handedness': selected.handedness,

        'landmark_id': selected.landmark_id,

        'landmark_name': selected.landmark_name,

        'x': round(selected.x, 3),

        'y': round(selected.y, 3),

        'start_frame': start_frame,

        'end_frame': end_frame,

        'init_frame': init_frame,

        'manual_tip_x': round(clicked_pt[0], 3),

        'manual_tip_y': round(clicked_pt[1], 3),

        'calibration_tangent': calibration[0],

        'calibration_normal': calibration[1]

    }

    selection_path = os.path.join(
        args.out,
        'finger_selection.json'
    )

    with open(
        selection_path,
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            selection_info,
            f,
            ensure_ascii=False,
            indent=2
        )

    # --------------------------------------------------------
    # Run tracking
    # --------------------------------------------------------

    overlay_path, csv_path, init_path = run_tracking(
        args.video,
        start_frame,
        end_frame,
        init_frame,
        selected,
        args.out,
        redetect_interval=args.redetect_interval,
        show=args.show,
        calibration=calibration,
        clicked_pt=clicked_pt
    )

    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print('\n[DONE] Step 2 complete')

    print(' Init frame :', init_path)
    print(' Overlay    :', overlay_path)
    print(' CSV        :', csv_path)
    print(' Selection  :', selection_path)

    print(
        '\nRAW = yellow | CORRECTED = red | MP = magenta'
    )


if __name__ == '__main__':
    main()