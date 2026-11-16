import argparse

import csv

import json

import math

import os

from dataclasses import dataclass, replace

from typing import Dict, List, Optional, Tuple



import cv2

import numpy as np



try:

    import mediapipe as mp

except Exception as e:

    mp = None

    MP_IMPORT_ERROR = e

else:

    MP_IMPORT_ERROR = None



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

class Candidate:

    cid: int

    hand_index: int

    handedness: str

    landmark_id: int

    landmark_name: str

    x: float

    y: float





class HandDetector:

    def __init__(self, max_num_hands: int = 2, min_det: float = 0.5, min_track: float = 0.5):

        if mp is None or not hasattr(mp, 'solutions'):

            raise RuntimeError(

                'MediaPipe Solutions API unavailable. Install mediapipe==0.10.21 in this venv.'

            )

        self.mp_hands = mp.solutions.hands

        self.hands = self.mp_hands.Hands(

            static_image_mode=False,

            max_num_hands=max_num_hands,

            min_detection_confidence=min_det,

            min_tracking_confidence=min_track,

            model_complexity=1,

        )

        self.drawer = mp.solutions.drawing_utils

        self.styles = mp.solutions.drawing_styles



    def detect(self, bgr: np.ndarray):

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        return self.hands.process(rgb)



    def candidates(self, bgr: np.ndarray):

        results = self.detect(bgr)

        h, w = bgr.shape[:2]

        candidates: List[Candidate] = []

        if not results.multi_hand_landmarks:

            return candidates, results

        handed = []

        if results.multi_handedness:

            for hness in results.multi_handedness:

                label = hness.classification[0].label

                handed.append(label)

        for hi, hand_lms in enumerate(results.multi_hand_landmarks):

            label = handed[hi] if hi < len(handed) else 'Unknown'

            for lid in FINGERTIP_IDS:

                lm = hand_lms.landmark[lid]

                x = float(lm.x * w)

                y = float(lm.y * h)

                candidates.append(Candidate(

                    cid=len(candidates) + 1,

                    hand_index=hi,

                    handedness=label,

                    landmark_id=lid,

                    landmark_name=FINGERTIP_NAMES[lid],

                    x=x,

                    y=y,

                ))

        return candidates, results





def draw_init_frame(frame: np.ndarray, detector: HandDetector, candidates: List[Candidate], results, selected_id: Optional[int] = None):

    out = frame.copy()

    if results.multi_hand_landmarks:

        for hand_lms in results.multi_hand_landmarks:

            detector.drawer.draw_landmarks(

                out,

                hand_lms,

                detector.mp_hands.HAND_CONNECTIONS,

                detector.styles.get_default_hand_landmarks_style(),

                detector.styles.get_default_hand_connections_style(),

            )

    for c in candidates:

        color = (0, 255, 255)

        if c.landmark_id == 8:

            color = (0, 200, 0)

        if selected_id == c.cid:

            color = (0, 0, 255)

        cv2.circle(out, (int(c.x), int(c.y)), 10, color, -1)

        cv2.circle(out, (int(c.x), int(c.y)), 14, (255, 255, 255), 2)

        text = f"{c.cid}:{c.handedness[0]}-{c.landmark_name}"

        cv2.putText(out, text, (int(c.x)+8, int(c.y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3, cv2.LINE_AA)

        cv2.putText(out, text, (int(c.x)+8, int(c.y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)



    lines = [

        'Select a fingertip candidate',

        'Mouse: left click on a candidate',

        'Keys: number to select | W or ENTER save | Q quit',

        'Green-ish points: index fingertips, yellow: other fingertips, red: current selection',

    ]

    y0 = 30

    for i, line in enumerate(lines):

        cv2.putText(out, line, (20, y0 + i*24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 3, cv2.LINE_AA)

        cv2.putText(out, line, (20, y0 + i*24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1, cv2.LINE_AA)

    return out





def find_nearest_candidate(candidates: List[Candidate], x: int, y: int, max_dist: float = 30.0) -> Optional[int]:

    best = None

    best_d = 1e9

    for c in candidates:

        d = math.hypot(c.x - x, c.y - y)

        if d < best_d and d <= max_dist:

            best_d = d

            best = c.cid

    return best





def clamp_point(pt: Tuple[float, float], shape):

    h, w = shape[:2]

    x = min(max(pt[0], 0.0), w - 1.0)

    y = min(max(pt[1], 0.0), h - 1.0)

    return (x, y)





def pick_candidate_ui(frame: np.ndarray, detector: HandDetector, candidates: List[Candidate], results,
                      zoom: float = 3.0) -> Candidate:
    """Choose the same MediaPipe candidate using a single zoomed, uncluttered crop."""
    if not candidates:
        raise RuntimeError('No fingertip candidates were found on the selected start frame.')
    h, w = frame.shape[:2]
    pts = np.array([(c.x, c.y) for c in candidates], dtype=float)
    pad = 65
    x0 = max(0, int(np.floor(pts[:, 0].min() - pad)))
    y0 = max(0, int(np.floor(pts[:, 1].min() - pad)))
    x1 = min(w, int(np.ceil(pts[:, 0].max() + pad)))
    y1 = min(h, int(np.ceil(pts[:, 1].max() + pad)))
    # Crop remains fixed during selection, so click mapping never changes.
    state = {'selected': None}
    crop = frame[y0:y1, x0:x1]
    window = WINDOW_INIT
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            px, py = x0 + x / zoom, y0 + y / zoom
            state['selected'] = find_nearest_candidate(candidates, px, py, max_dist=24.0)

    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            vis = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            for c in candidates:
                cx, cy = int(round((c.x-x0)*zoom)), int(round((c.y-y0)*zoom))
                color = (0, 0, 255) if state['selected'] == c.cid else (0, 220, 220)
                cv2.circle(vis, (cx, cy), 3, color, -1, cv2.LINE_AA)
                cv2.putText(vis, str(c.cid), (cx+7, cy-7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            cv2.imshow(window, vis)
            key = cv2.waitKey(30) & 0xFF
            if ord('1') <= key <= ord('9'):
                cid = key - ord('0')
                if any(c.cid == cid for c in candidates):
                    state['selected'] = cid
            elif key in (13, ord('w'), ord('W')):
                if state['selected'] is not None:
                    return next(c for c in candidates if c.cid == state['selected'])
                print('[WARN] Choose a candidate by clicking its small numbered point.')
            elif key in (27, ord('q'), ord('Q')):
                raise SystemExit('User cancelled fingertip selection.')
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit('Fingertip selection window closed.')
    finally:
        cv2.destroyWindow(window)



def draw_overlay(frame: np.ndarray, pt: Optional[Tuple[float, float]], mp_pt: Optional[Tuple[float, float]], source: str, frame_no: int):

    out = frame.copy()

    if mp_pt is not None:

        cv2.circle(out, (int(mp_pt[0]), int(mp_pt[1])), 8, (255, 0, 255), 2)

        cv2.putText(out, 'mp', (int(mp_pt[0])+8, int(mp_pt[1])-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,0,255), 2, cv2.LINE_AA)

    if pt is not None:

        cv2.circle(out, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)

        cv2.putText(out, source, (int(pt[0])+8, int(pt[1])+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3, cv2.LINE_AA)

        cv2.putText(out, source, (int(pt[0])+8, int(pt[1])+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1, cv2.LINE_AA)

    cv2.putText(out, f'FRAME: {frame_no}', (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3, cv2.LINE_AA)

    cv2.putText(out, f'FRAME: {frame_no}', (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)

    return out





def nearest_same_landmark(candidates: List[Candidate], selected_proto: Candidate, ref_pt: Tuple[float, float], max_dist: float = 80.0) -> Optional[Candidate]:

    best = None

    best_d = 1e9

    for c in candidates:

        if c.landmark_id != selected_proto.landmark_id:

            continue

        if selected_proto.handedness != 'Unknown' and c.handedness != selected_proto.handedness:

            continue

        d = math.hypot(c.x - ref_pt[0], c.y - ref_pt[1])

        if d < best_d and d <= max_dist:

            best_d = d

            best = c

    return best





def select_manual_tip(frame, selected, zoom: float = 5.0, radius: int = 85):
    """Click the actual contact point in a single zoomed crop around MediaPipe TIP.

    The crop is fixed around the selected TIP, preserving exact original-pixel coordinates.
    Unlike the old selector, it does not put text or large circles over the finger.
    """
    window = 'UnlockHolmes Step2 - precision fingertip selection'
    h, w = frame.shape[:2]
    x0 = max(0, int(round(selected.x)) - radius)
    x1 = min(w, int(round(selected.x)) + radius)
    y0 = max(0, int(round(selected.y)) - radius)
    y1 = min(h, int(round(selected.y)) + radius)
    crop = frame[y0:y1, x0:x1]
    state = {'pt': None}
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            px = min(w-1., max(0., x0 + x / zoom))
            py = min(h-1., max(0., y0 + y / zoom))
            state['pt'] = (px, py)

    cv2.setMouseCallback(window, mouse)
    print('[Step 2] Zoomed hand image: click the true fingertip/contact point, then Enter.')
    print('          R=retry, Q=quit. Yellow=MediaPipe, Red=your selection.')
    try:
        while True:
            vis = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            mp_pos = (round((selected.x - x0)*zoom), round((selected.y-y0)*zoom))
            cv2.drawMarker(vis, mp_pos, (0, 255, 255), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
            if state['pt'] is not None:
                pos = (round((state['pt'][0]-x0)*zoom), round((state['pt'][1]-y0)*zoom))
                cv2.drawMarker(vis, pos, (0, 0, 255), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
            cv2.imshow(window, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, ord('w'), ord('W')) and state['pt'] is not None:
                return state['pt']
            elif key in (ord('r'), ord('R')):
                state['pt'] = None
            elif key in (27, ord('q'), ord('Q')):
                raise SystemExit('Manual fingertip selection cancelled.')
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit('Manual fingertip selection window closed.')
    finally:
        cv2.destroyWindow(window)



def local_tip_frame(hand, tip_id, width, height):

    """Return tip, tangent (DIP->TIP), normal, and DIP-TIP distance in image pixels."""

    tip = hand.landmark[tip_id]

    joint = hand.landmark[tip_id - 1]

    tip_xy = np.array([tip.x * width, tip.y * height], dtype=np.float64)

    joint_xy = np.array([joint.x * width, joint.y * height], dtype=np.float64)

    vec = tip_xy - joint_xy

    length = float(np.linalg.norm(vec))

    if length < 2:

        return None

    tangent = vec / length

    normal = np.array([-tangent[1], tangent[0]])

    return tip_xy, tangent, normal, length





def get_hand_for_selection(result, selected, width, height, ref_pt=None):

    """Identify the same hand, avoiding blindly using the first hand in each frame."""

    if not result.multi_hand_landmarks:

        return None

    options = []

    for i, hand in enumerate(result.multi_hand_landmarks):

        label = 'Unknown'

        if result.multi_handedness and i < len(result.multi_handedness):

            label = result.multi_handedness[i].classification[0].label

        if selected.handedness != 'Unknown' and label != selected.handedness:

            continue

        tip = hand.landmark[selected.landmark_id]

        xy = (tip.x * width, tip.y * height)

        d = math.hypot(xy[0] - ref_pt[0], xy[1] - ref_pt[1]) if ref_pt is not None else math.hypot(xy[0] - selected.x, xy[1] - selected.y)

        options.append((d, hand))

    if not options:

        return None

    options.sort(key=lambda item: item[0])

    if ref_pt is not None and options[0][0] > 100:

        return None

    return options[0][1]





def calibration_from_click(hand, selected, clicked, width, height):

    basis = local_tip_frame(hand, selected.landmark_id, width, height)

    if basis is None:

        raise RuntimeError('TIP-DIP segment too short to calibrate.')

    tip, tangent, normal, length = basis

    delta = np.array(clicked, dtype=np.float64) - tip

    return (float(np.dot(delta, tangent) / length),

            float(np.dot(delta, normal) / length))





def find_manual_correction(detector, frame, ref_pt, selected, a, b):

    result = detector.detect(frame)

    h, w = frame.shape[:2]

    hand = get_hand_for_selection(result, selected, w, h, ref_pt)

    if hand is None:

        return None

    basis = local_tip_frame(hand, selected.landmark_id, w, h)

    if basis is None:

        return None

    mp_tip, tangent, normal, length = basis

    # The correction rotates and scales along with the current finger segment.

    offset = length * (a * tangent + b * normal)

    return tuple(map(float, mp_tip)), tuple(map(float, offset))





def calibration_at(frame_no, anchors):
    """Linearly interpolate (tangent, normal) coefficients; hold at boundaries."""
    anchors = sorted(anchors, key=lambda z: z['frame'])
    if frame_no <= anchors[0]['frame']:
        return anchors[0]['a'], anchors[0]['b']
    if frame_no >= anchors[-1]['frame']:
        return anchors[-1]['a'], anchors[-1]['b']
    for left, right in zip(anchors[:-1], anchors[1:]):
        if left['frame'] <= frame_no <= right['frame']:
            t = (frame_no-left['frame'])/(right['frame']-left['frame'])
            return (left['a']*(1-t)+right['a']*t,
                    left['b']*(1-t)+right['b']*t)
    raise AssertionError('No calibration interval')


def collect_calibrations(video_path, selected, start, end, init_click,
                         init_calibration, extra_frames, zoom):
    """Independent manual labels at non-evaluation frames only."""
    records = [{'frame': start, 'a': init_calibration[0],
                'b': init_calibration[1], 'click': list(init_click)}]
    if not extra_frames:
        return records
    cap = cv2.VideoCapture(video_path)
    detector = HandDetector()
    try:
        for frame_no in extra_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            if not ok:
                print(f'[WARN] frame {frame_no} unavailable; skipped')
                continue
            result = detector.detect(frame)
            hand = get_hand_for_selection(result, selected, frame.shape[1], frame.shape[0])
            if hand is None:
                print(f'[WARN] MediaPipe failed at frame {frame_no}; skipped')
                continue
            basis = local_tip_frame(hand, selected.landmark_id, frame.shape[1], frame.shape[0])
            if basis is None:
                print(f'[WARN] Degenerate DIP-TIP at frame {frame_no}; skipped')
                continue
            tip = basis[0]
            temporary = replace(selected, x=float(tip[0]), y=float(tip[1]))
            print(f'\n[CALIBRATE] Frame {frame_no}: click the same finger CONTACT point, Enter to save.')
            click = select_manual_tip(frame, temporary, zoom=zoom)
            a, b = calibration_from_click(hand, selected, click, frame.shape[1], frame.shape[0])
            records.append({'frame': frame_no, 'a': a, 'b': b, 'click': list(click)})
            print(f'[CALIBRATE] saved frame {frame_no}: a={a:.4f}, b={b:.4f}')
    finally:
        detector.hands.close()
        cap.release()
    return sorted(records, key=lambda r: r['frame'])


def run_tracking(video_path: str, start_frame: int, end_frame: int, init_frame: int, selected: Candidate,

                 out_dir: str, redetect_interval: int = 3, max_redetect_dist: float = 80.0,

                 show: bool = False, calibration=(0.0, 0.0), clicked_pt=None, anchors=None):

    detector = HandDetector()

    correction_detector = HandDetector()

    if anchors is None:
        anchors = [{'frame': start_frame, 'a': calibration[0], 'b': calibration[1]}]

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(f'Cannot open video: {video_path}')



    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))



    os.makedirs(out_dir, exist_ok=True)

    overlay_path = os.path.join(out_dir, 'finger_overlay.mp4')

    csv_path = os.path.join(out_dir, 'finger.csv')

    init_path = os.path.join(out_dir, 'finger_init.jpg')



    writer = cv2.VideoWriter(

        overlay_path,

        cv2.VideoWriter_fourcc(*'mp4v'),

        fps,

        (width, height)

    )



    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)

    ok, init_img = cap.read()

    if not ok:

        raise RuntimeError('Failed to read init frame for saving.')

    init_candidates, init_results = detector.candidates(init_img)

    init_vis = draw_init_frame(init_img, detector, init_candidates, init_results, selected.cid)

    if clicked_pt is not None:

        cv2.circle(init_vis, tuple(round(v) for v in clicked_pt), 7, (0,0,255), -1)

        cv2.line(init_vis, (round(selected.x),round(selected.y)), tuple(round(v) for v in clicked_pt), (255,255,255), 2)

    cv2.imwrite(init_path, init_vis)



    lk_params = dict(winSize=(21, 21), maxLevel=3,

                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    point = np.array([[selected.x, selected.y]], dtype=np.float32).reshape(-1, 1, 2)

    prev_gray = None

    prev_frame_index = None



    with open(csv_path, 'w', newline='', encoding='utf-8') as f:

        fieldnames = ['frame', 'time_sec', 'x', 'y', 'source', 'raw_x', 'raw_y', 'corrected_x', 'corrected_y', 'correction_status', 'mp_x', 'mp_y', 'klt_x', 'klt_y', 'calibration_a', 'calibration_b']

        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)

        writer_csv.writeheader()



        for frame_idx in range(start_frame, end_frame + 1):

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

            ok, frame = cap.read()

            if not ok:

                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            source = 'init'

            klt_pt = None

            mp_pt = None



            # KLT only if we have previous frame/point and frames are consecutive in this loop.

            if prev_gray is not None and prev_frame_index is not None and frame_idx == prev_frame_index + 1:

                next_pt, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, point, None, **lk_params)

                if next_pt is not None and st is not None and st[0][0] == 1:

                    back_pt, st_back, err_back = cv2.calcOpticalFlowPyrLK(gray, prev_gray, next_pt, None, **lk_params)

                    fb = np.linalg.norm(point[0, 0] - back_pt[0, 0]) if back_pt is not None and st_back is not None and st_back[0][0] == 1 else 1e9

                    if fb <= 3.0:

                        klt_pt = tuple(map(float, next_pt[0, 0]))

                        point = next_pt

                        source = 'klt'



            # Periodic MediaPipe correction

            if (frame_idx - start_frame) % max(1, redetect_interval) == 0 or klt_pt is None:

                cands, _ = detector.candidates(frame)

                base = klt_pt if klt_pt is not None else tuple(map(float, point[0, 0]))

                matched = nearest_same_landmark(cands, selected, base, max_dist=max_redetect_dist)

                if matched is not None:

                    mp_pt = (matched.x, matched.y)

                    point = np.array([[mp_pt[0], mp_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)

                    source = 'mediapipe' if klt_pt is None else 'fused'

                elif klt_pt is not None:

                    mp_pt = None

                else:

                    # complete failure this frame

                    source = 'lost'



            final_pt = tuple(map(float, point[0, 0])) if source != 'lost' else None

            if final_pt is not None:

                final_pt = clamp_point(final_pt, frame.shape)

                point = np.array([[final_pt[0], final_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)



            # Preserve KLT/MediaPipe tracking point (raw). Only final output is shifted.
            a, b = calibration_at(frame_idx, anchors)

            raw_pt = final_pt

            corrected = None

            if raw_pt is not None:

                match = find_manual_correction(correction_detector, frame, raw_pt, selected, a, b)

                if match is not None:

                    # Apply only the DIP->TIP offset to the raw tracked position.

                    # This preserves the original KLT trajectory and limits visible jumps.

                    raw_mp_tip, delta = match

                    corrected = clamp_point((raw_pt[0] + delta[0], raw_pt[1] + delta[1]), frame.shape)

            final_output = corrected if corrected is not None else raw_pt

            correction_status = 'corrected' if corrected is not None else ('raw_fallback' if raw_pt is not None else 'lost')

            # CSV x/y are corrected when available. Overlay: yellow raw, red corrected.

            vis = frame.copy()

            if raw_pt is not None:

                cv2.circle(vis, tuple(map(lambda v: int(round(v)), raw_pt)), 6, (0,255,255), -1)

                cv2.putText(vis, 'RAW', (int(raw_pt[0])+8, int(raw_pt[1])-12),

                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,255), 1, cv2.LINE_AA)

            if corrected is not None:

                cv2.circle(vis, tuple(map(lambda v: int(round(v)), corrected)), 6, (0,0,255), -1)

                cv2.line(vis, tuple(map(int, raw_pt)), tuple(map(int, corrected)), (255,255,255), 1)

                cv2.putText(vis, 'CORRECTED', (int(corrected[0])+8, int(corrected[1])+13),

                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 2, cv2.LINE_AA)

            cv2.putText(vis, f'Frame {frame_idx} | {source} | {correction_status} | manual calibration',

                        (15, 28), cv2.FONT_HERSHEY_SIMPLEX, .58, (255,255,255), 2, cv2.LINE_AA)

            writer.write(vis)

            if show:

                cv2.imshow('UnlockHolmes Step 2 - tracking', vis)

                key = cv2.waitKey(1) & 0xFF

                if key in [27, ord('q')]:

                    break



            writer_csv.writerow({

                'frame': frame_idx,

                'time_sec': round(frame_idx / fps, 4),

                'x': '' if final_output is None else round(final_output[0], 3),

                'y': '' if final_output is None else round(final_output[1], 3),

                'raw_x': '' if raw_pt is None else round(raw_pt[0], 3),

                'raw_y': '' if raw_pt is None else round(raw_pt[1], 3),

                'corrected_x': '' if corrected is None else round(corrected[0], 3),

                'corrected_y': '' if corrected is None else round(corrected[1], 3),

                'correction_status': correction_status,

                'source': source,

                'mp_x': '' if mp_pt is None else round(mp_pt[0], 3),

                'mp_y': '' if mp_pt is None else round(mp_pt[1], 3),

                'klt_x': '' if klt_pt is None else round(klt_pt[0], 3),

                'klt_y': '' if klt_pt is None else round(klt_pt[1], 3),
                'calibration_a': round(a, 6),
                'calibration_b': round(b, 6),

            })



            prev_gray = gray

            prev_frame_index = frame_idx



    writer.release()

    detector.hands.close()

    correction_detector.hands.close()

    cap.release()

    cv2.destroyAllWindows()

    return overlay_path, csv_path, init_path





def read_meta(meta_path: str):

    with open(meta_path, 'r', encoding='utf-8') as f:

        return json.load(f)





def main():

    ap = argparse.ArgumentParser(description='UnlockHolmes Step 2: fingertip selection and tracking')

    ap.add_argument('--video', required=True, help='input video path')

    ap.add_argument('--meta', required=True, help='video_info.json from step 1')

    ap.add_argument('--out', required=True, help='output directory')

    ap.add_argument('--init-frame', type=int, default=None, help='frame used to choose fingertip (default: start_frame)')

    ap.add_argument('--redetect-interval', type=int, default=3, help='how often to re-run MediaPipe')

    ap.add_argument('--show', action='store_true', help='show tracking window during processing')
    ap.add_argument('--candidate-zoom', type=float, default=3.0, help='zoom when choosing MediaPipe fingertip')
    ap.add_argument('--tip-zoom', type=float, default=5.0, help='zoom when clicking actual fingertip')
    ap.add_argument('--calibration-frames', type=str, default='40,55,72',
                    help='Extra manual calibration frames; comma separated. Default: 40,55,72. Empty to disable')

    args = ap.parse_args()



    if not (1.0 <= args.candidate_zoom <= 8.0 and 1.0 <= args.tip_zoom <= 10.0):
        ap.error('Zoom factors must be within candidate 1..8 and tip 1..10.')
    meta = read_meta(args.meta)

    start_frame = int(meta['start_frame'])

    end_frame = int(meta['end_frame'])

    init_frame = int(args.init_frame) if args.init_frame is not None else start_frame

    if init_frame != start_frame:

        ap.error('This version requires --init-frame to equal start_frame to avoid tracking discontinuity.')



    detector = HandDetector()

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():

        raise RuntimeError(f'Cannot open video: {args.video}')

    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)

    ok, frame = cap.read()

    cap.release()

    if not ok:

        raise RuntimeError(f'Failed to read init frame {init_frame}.')



    candidates, results = detector.candidates(frame)

    print('Detected fingertip candidates:')

    for c in candidates:

        print(f'  {c.cid}: hand={c.hand_index} {c.handedness}, landmark={c.landmark_name}, x={c.x:.1f}, y={c.y:.1f}')

    selected = pick_candidate_ui(frame, detector, candidates, results, zoom=args.candidate_zoom)

    print(f'[INFO] selected candidate {selected.cid}: {selected.handedness} / {selected.landmark_name}')

    # Reuse the exact init-frame MediaPipe result; click a true fingertip location.

    hand = get_hand_for_selection(results, selected, frame.shape[1], frame.shape[0])

    if hand is None:

        raise RuntimeError('Selected hand disappeared during initialization.')

    clicked_pt = select_manual_tip(frame, selected, zoom=args.tip_zoom)

    calibration = calibration_from_click(hand, selected, clicked_pt, frame.shape[1], frame.shape[0])

    print(f'[INFO] manual fingertip={clicked_pt}, local calibration (a,b)={calibration}')

    extra = sorted(set(int(v.strip()) for v in args.calibration_frames.split(',') if v.strip()))
    if any(not start_frame < x <= end_frame for x in extra):
        ap.error('Additional calibration frames must be strictly after start and within end.')
    eval_frames = {23,30,35,43,48,53,58,63,68,75}
    overlap = sorted(set(extra) & eval_frames)
    if overlap:
        ap.error(f'Calibration frames overlap the existing v22 evaluation frames: {overlap}. Choose other frames.')
    anchors = collect_calibrations(args.video, selected, start_frame, end_frame,
                                   clicked_pt, calibration, extra, args.tip_zoom)
    print('[INFO] Calibration frames used:', [r['frame'] for r in anchors])




    os.makedirs(args.out, exist_ok=True)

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

        'calibration_normal': calibration[1],

    }

    selection_info['calibration_anchors'] = anchors
    with open(os.path.join(args.out, 'calibration_anchors.json'), 'w', encoding='utf-8') as f:
        json.dump({'anchors': anchors, 'method': 'linear interpolation of DIP-TIP local coefficients'}, f, indent=2)
    with open(os.path.join(args.out, 'finger_selection.json'), 'w', encoding='utf-8') as f:

        json.dump(selection_info, f, ensure_ascii=False, indent=2)



    overlay_path, csv_path, init_path = run_tracking(

        args.video, start_frame, end_frame, init_frame, selected,

        args.out, redetect_interval=args.redetect_interval, show=args.show, calibration=calibration, clicked_pt=clicked_pt, anchors=anchors

    )



    print('[DONE] Step 2 complete')

    print('  init frame :', init_path)

    print('  overlay    :', overlay_path)

    print('  csv        :', csv_path)

    print('  raw = yellow; corrected = red; CSV x/y uses corrected when detected')





if __name__ == '__main__':

    main()
