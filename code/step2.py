# -*- coding: utf-8 -*-
"""UnlockHolmes Step 2: camera-space fingertip tracking.

--select click: EXACT user-clicked fingertip pixel with optical-flow tracking,
                 checkpoints, and manual re-seeding after loss. MediaPipe is NOT used.
--select auto: MediaPipe hand detection with short KLT bridging.

Based on the useful ideas in the teammate's track3.py and
finger_trajectory_pilot.py, with explicit hand identity, short KLT bridging,
forward/backward checks, jump rejection, and visible failures.

Usage:
    python step2_tip_correct.py --video video/v36.mov \
        --meta results/v36/step1/video_info.json --out results/v36/step2

This step outputs pixel coordinates. Homography/pattern recognition happen
in later steps. Use recordings made with permission and test gestures.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

INDEX_TIP, THUMB_TIP = 8, 4
MP_MODEL_NAME = "hand_landmarker.task"
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass
class Candidate:
    xy: np.ndarray
    wrist: np.ndarray
    side: str = "Unknown"
    score: float = 0.0


def candidate(x: float, y: float, side: str = "Unknown", score: float = 1.0):
    """Small constructor also used in tests."""
    p = np.array([x, y], dtype=np.float32)
    return Candidate(p, p.copy(), side, score)


def med_candidates(result, width: int, height: int, lm_id: int):
    """Convert MediaPipe Task outputs to image coordinates, retaining hand identity."""
    obs = []
    for i, landmarks in enumerate(result.hand_landmarks):
        tip, wrist = landmarks[lm_id], landmarks[0]
        px, py = float(tip.x) * width, float(tip.y) * height
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        if not (-0.02 * width <= px <= 1.02 * width and
                -0.02 * height <= py <= 1.02 * height):
            continue
        labels = result.handedness[i] if i < len(result.handedness) else []
        label = labels[0].category_name if labels else "Unknown"
        score = float(labels[0].score) if labels else 0.0
        obs.append(Candidate(np.array([px, py], np.float32),
                             np.array([wrist.x * width, wrist.y * height], np.float32),
                             label, score))
    return obs


def euclidean(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def klt_fingertip(prev_gray, gray, point, max_step: float,
                   fb_limit: float = 2.5):
    """One-frame optical-flow bridge; reject uncertain tracking rather than drifting."""
    if prev_gray is None or gray is None or point is None:
        return None
    h, w = prev_gray.shape[:2]
    x, y = np.asarray(point, dtype=float)
    if not (8 <= x < w - 8 and 8 <= y < h - 8):
        return None
    # LK needs local texture; on smooth skin it will drift or be unstable.
    patch = prev_gray[int(y) - 7:int(y) + 8, int(x) - 7:int(x) + 8]
    if patch.shape != (15, 15) or float(patch.std()) < 4.0:
        return None
    p0 = np.array([[[x, y]]], dtype=np.float32)
    try:
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK_PARAMS)
        if p1 is None or st1 is None or not bool(st1[0, 0]):
            return None
        pback, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None,
                                                **LK_PARAMS)
        if pback is None or st2 is None or not bool(st2[0, 0]):
            return None
        if euclidean(p0[0, 0], pback[0, 0]) > fb_limit:
            return None
        p = p1[0, 0]
        if not np.all(np.isfinite(p)) or euclidean(p0[0, 0], p) > max_step:
            return None
        if not (0 <= p[0] < gray.shape[1] and 0 <= p[1] < gray.shape[0]):
            return None
        return p.copy()
    except cv2.error:
        return None


class FingerTracker:
    """Stateful tracker. MediaPipe is authoritative; LK bridges <= N missing frames."""

    def __init__(self, width, height, side="auto", seed=None,
                 max_jump=0.055, max_klt_gap=2, reinit_after=10):
        self.diag = math.hypot(width, height)
        self.step_limit = max(16., self.diag * max_jump)
        self.max_klt_gap = max_klt_gap
        self.reinit_after = reinit_after
        self.side_filter = side if side != "auto" else None
        self.seed = np.array(seed, dtype=np.float32) if seed is not None else None
        self.locked_side = self.side_filter
        self.last_xy = None
        self.last_frame = None
        self.velocity = np.zeros(2, np.float32)
        self.lk_gap = 0
        self.missing = 0
        self.prev_gray = None
        self.segment = 0
        self.initialized = False

    def choose(self, observations, frame_idx):
        if self.side_filter:
            observations = [c for c in observations if c.side == self.side_filter]
        if not observations:
            return None, "no_candidate"
        if self.last_xy is None:
            if self.seed is not None:
                c = min(observations, key=lambda o: euclidean(self.seed, o.xy))
            elif self.locked_side:
                matching = [c for c in observations if c.side == self.locked_side]
                c = max(matching, key=lambda o: o.score) if matching else None
            else:
                # A deterministic fallback; for 2 hands --select click or --side
                # is recommended instead of trusting this choice blindly.
                c = max(observations, key=lambda o: o.score)
            return c, "initial" if c is not None else "ambiguous"

        gap = max(1, frame_idx - self.last_frame)
        predict = self.last_xy + self.velocity * min(gap, 3)
        scored = []
        for c in observations:
            d = euclidean(predict, c.xy)
            side_penalty = (self.step_limit * 0.6
                            if self.locked_side and c.side != self.locked_side
                            and c.side != "Unknown" else 0.)
            scored.append((d + side_penalty, d, c))
        scored.sort(key=lambda item: item[0])
        _, dist, best = scored[0]
        # Allow a small increase for short occlusions, but never unrestricted jumps.
        gate = self.step_limit * min(3., 1. + 0.65 * (gap - 1))
        if dist <= gate:
            return best, "matched"
        # Long occlusion: reacquire only when no hand-identity ambiguity exists.
        if self.missing >= self.reinit_after and len(observations) == 1:
            if (self.locked_side is None or best.side == self.locked_side or
                    best.side == "Unknown"):
                return best, "reinit"
        return None, "jump_rejected"

    def update(self, frame_idx, gray, observations):
        mp_choice, reason = self.choose(observations, frame_idx)
        mp_xy = mp_choice.xy.copy() if mp_choice is not None else None
        klt_xy = None
        source = "lost"
        xy = None
        if mp_choice is not None:
            xy = mp_choice.xy.copy()
            source = "mediapipe_reinit" if reason == "reinit" else "mediapipe"
            if self.last_xy is None or reason == "reinit":
                self.segment += 1
                self.velocity[:] = 0
            else:
                delta = xy - self.last_xy
                self.velocity = 0.65 * self.velocity + 0.35 * delta
            self.last_xy = xy.copy()
            self.last_frame = frame_idx
            self.lk_gap = 0
            self.missing = 0
            self.initialized = True
            if self.locked_side is None and mp_choice.side != "Unknown":
                self.locked_side = mp_choice.side
        elif (self.initialized and self.last_frame == frame_idx - 1
              and self.lk_gap < self.max_klt_gap):
            klt_xy = klt_fingertip(self.prev_gray, gray, self.last_xy,
                                   self.step_limit * 0.9)
            if klt_xy is not None:
                xy = klt_xy.copy()
                source = "klt_short"
                self.velocity = 0.65 * self.velocity + 0.35 * (xy - self.last_xy)
                self.last_xy = xy.copy()
                self.last_frame = frame_idx
                self.lk_gap += 1
                self.missing += 1
        if xy is None:
            self.missing += 1
            # Reset KLT immediately; do not connect across lost frames.
            self.lk_gap = self.max_klt_gap
        self.prev_gray = gray
        return dict(raw=xy, mp=mp_xy, klt=klt_xy, source=source,
                    segment=self.segment if xy is not None else 0,
                    reason=reason, side=self.locked_side or "Unknown")


def read_metadata_range(path):
    if path is None:
        return None, None
    meta = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(meta, dict):
        raise ValueError("--meta JSON must contain an object")
    objects = [meta]
    for key in ("video", "segment", "gesture", "pattern", "selection"):
        if isinstance(meta.get(key), dict):
            objects.append(meta[key])

    def get_first(keys):
        for ob in objects:
            for key in keys:
                v = ob.get(key)
                if v is not None and str(v).lstrip("-").isdigit():
                    return int(v)
        return None
    return (get_first(("pattern_start_frame", "gesture_start_frame", "start_frame")),
            get_first(("pattern_end_frame", "gesture_end_frame", "end_frame")))


def load_corrections(path):
    """Calibration CSV: frame,x,y = manually verified contact pixel coordinates."""
    if not path:
        return {}
    out = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            out[frame] = np.array([float(row["x"]), float(row["y"])])
    return out


def apply_calibration(rows, verified, offset_x=0., offset_y=0.):
    """Interpolate measured correction offsets. Never fill missing tracker data."""
    anchors = []
    for row in rows:
        f = row["frame"]
        raw = row["raw"]
        if f in verified and raw is not None:
            anchors.append((f, verified[f] - raw))
    anchors.sort(key=lambda item: item[0])
    f_anchor = np.array([a[0] for a in anchors])
    dx_anchor = np.array([a[1][0] for a in anchors])
    dy_anchor = np.array([a[1][1] for a in anchors])
    for row in rows:
        raw = row["raw"]
        if raw is None:
            row["corrected"] = None
            row["correction_status"] = "unavailable"
            continue
        dx, dy = float(offset_x), float(offset_y)
        if anchors:
            dx += float(np.interp(row["frame"], f_anchor, dx_anchor))
            dy += float(np.interp(row["frame"], f_anchor, dy_anchor))
        row["corrected"] = raw + np.array([dx, dy])
        row["correction_status"] = ("manual_anchor" if row["frame"] in verified and
                                    any(row["frame"] == a[0] for a in anchors)
                                    else "manual_interp" if anchors else
                                    "fixed_offset" if dx or dy else "none")
    return len(anchors)


def open_capture(video_path, tmpdir):
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        ok, _ = cap.read()
        if ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return cap
    cap.release()
    # OpenCV on some Windows builds cannot open non-ASCII file paths.
    ascii_path = Path(tmpdir) / ("input" + video_path.suffix)
    shutil.copy2(video_path, ascii_path)
    cap = cv2.VideoCapture(str(ascii_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode video: {video_path}")
    return cap


def hand_detector(model_bytes, mode, num_hands=2):
    import mediapipe as mp
    cfg = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=(mp.tasks.vision.RunningMode.IMAGE if mode == "image" else
                      mp.tasks.vision.RunningMode.VIDEO),
        num_hands=num_hands, min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45, min_tracking_confidence=0.45)
    return mp.tasks.vision.HandLandmarker.create_from_options(cfg)


def detect(detector, frame, time_ms=None):
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=np.ascontiguousarray(rgb))
    return (detector.detect(image) if time_ms is None else
            detector.detect_for_video(image, time_ms))


def choose_auto_side(video_path, tempdir, model, lm_id, first, preview_frames):
    """Choose the more actively moving hand (usually the gesture hand)."""
    with hand_detector(model, "image") as detector:
        cap = open_capture(video_path, tempdir)
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            scores = {"Left": 0., "Right": 0.}
            previous = {}
            samples = {"Left": 0, "Right": 0}
            max_motion = math.hypot(w, h) * 0.10
            fi = -1
            while fi < first + preview_frames - 1:
                ok, frame = cap.read()
                if not ok:
                    break
                fi += 1
                if fi < first:
                    continue
                observations = med_candidates(detect(detector, frame), w, h, lm_id)
                for o in observations:
                    if o.side not in scores:
                        continue
                    samples[o.side] += 1
                    if o.side in previous:
                        step = euclidean(previous[o.side], o.xy)
                        if step < max_motion:
                            scores[o.side] += step
                    previous[o.side] = o.xy.copy()
        finally:
            cap.release()
    if not any(samples.values()):
        return None, scores, samples
    available = [s for s in scores if samples[s] >= 2]
    if not available:
        available = [s for s in scores if samples[s]]
    side = max(available, key=lambda s: scores[s])
    return side, scores, samples


# ---------------------------------------------------------------------------
# Manual-click tracker: the click is a literal image coordinate, NOT snapped to
# any MediaPipe hand landmark. MediaPipe is not used in this mode.
# ---------------------------------------------------------------------------

def crop_square(gray, xy, radius):
    x, y = np.round(xy).astype(int)
    h, w = gray.shape[:2]
    if x-radius < 0 or y-radius < 0 or x+radius >= w or y+radius >= h:
        return None
    return gray[y-radius:y+radius+1, x-radius:x+radius+1].copy()


def local_feature_flow(prev, curr, xy, feature_radius=19, fb_limit=1.8):
    """Median flow of textured locations close to manually selected point."""
    h, w = prev.shape[:2]
    x, y = np.round(xy).astype(int)
    r = feature_radius
    if x-r < 0 or x+r >= w or y-r < 0 or y+r >= h:
        return None, 0
    roi = prev[y-r:y+r+1, x-r:x+r+1]
    mask = np.zeros_like(roi, dtype=np.uint8)
    cv2.circle(mask, (r, r), r-3, 255, -1)
    pts = cv2.goodFeaturesToTrack(roi, maxCorners=30, qualityLevel=0.015,
                                   minDistance=3, blockSize=5, mask=mask)
    if pts is None or len(pts) < 3:
        return None, 0
    pts = pts.reshape(-1, 2) + np.array([x-r, y-r], dtype=np.float32)
    src = pts.reshape(-1, 1, 2).astype(np.float32)
    try:
        dst, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, curr, src, None, **LK_PARAMS)
        if dst is None or ok1 is None:
            return None, 0
        rev, ok2, _ = cv2.calcOpticalFlowPyrLK(curr, prev, dst, None, **LK_PARAMS)
        if rev is None or ok2 is None:
            return None, 0
    except cv2.error:
        return None, 0
    good = ok1.ravel().astype(bool) & ok2.ravel().astype(bool)
    good &= np.linalg.norm(rev.reshape(-1, 2) - src.reshape(-1, 2), axis=1) < fb_limit
    moves = (dst.reshape(-1, 2) - src.reshape(-1, 2))[good]
    if len(moves) < 3:
        return None, 0
    med = np.median(moves, axis=0)
    inlier = np.linalg.norm(moves - med, axis=1) <= 3.0
    if np.count_nonzero(inlier) < 3:
        return None, 0
    return np.median(moves[inlier], axis=0).astype(np.float32), int(np.count_nonzero(inlier))


def patch_match(prev_template, curr, predicted, radius, search_radius):
    """Find last verified texture near predicted fingertip, no global jumps."""
    if prev_template is None or float(prev_template.std()) < 6.0:
        return None, 0.0
    h, w = curr.shape[:2]
    cx, cy = np.round(predicted).astype(int)
    r = radius
    q = int(math.ceil(search_radius))
    x0 = max(0, cx-r-q); y0 = max(0, cy-r-q)
    x1 = min(w, cx+r+q+1); y1 = min(h, cy+r+q+1)
    box = curr[y0:y1, x0:x1]
    if box.shape[0] < prev_template.shape[0] or box.shape[1] < prev_template.shape[1]:
        return None, 0.0
    scores = cv2.matchTemplate(box, prev_template, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(scores)
    if not np.isfinite(best) or best < 0.75:
        return None, float(best) if np.isfinite(best) else 0.0
    candidate = np.array([x0 + loc[0] + r, y0 + loc[1] + r], dtype=np.float32)
    return candidate, float(best)


class ManualFingerTracker:
    """Small-region, conservative optical flow tracker with explicit re-seeding.

    Once lost, DOES NOT snap to a hand model or auto-reacquire another finger.
    """
    def __init__(self, width, height, max_jump=0.055, template_radius=13):
        self.max_step = max(14., math.hypot(width, height) * max_jump)
        self.radius = template_radius
        self.xy = None
        self.prev_gray = None
        self.template = None
        self.active = False
        self.segment = 0
        self.reason = 'no_seed'

    def seed_point(self, gray, point):
        p = np.array(point, dtype=np.float32)
        h, w = gray.shape[:2]
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            raise ValueError('clicked coordinate outside image')
        template = crop_square(gray, p, self.radius)
        if template is None:
            raise ValueError('click too close to image border; select a central fingertip pixel')
        self.xy = p.copy()
        self.prev_gray = gray.copy()
        self.template = template
        self.active = True
        self.segment += 1
        self.reason = 'manual_click'
        return self._row(p, 'manual_seed', 'manual_click')

    def _row(self, p, source, reason, klt=None):
        return dict(raw=p.copy() if p is not None else None,
                    mp=None, klt=klt.copy() if klt is not None else None,
                    source=source, segment=self.segment if p is not None else 0,
                    reason=reason, side='Manual')

    def step(self, gray):
        if not self.active or self.xy is None or self.prev_gray is None:
            return self._row(None, 'lost', 'requires_manual_reseed')
        center = self.xy.copy()
        delta, features = local_feature_flow(self.prev_gray, gray, center)
        lk = klt_fingertip(self.prev_gray, gray, center, max_step=self.max_step,
                           fb_limit=1.8)
        # Distinguish a stationary fingertip from a locked stationary background
        # with a nearby template match, especially when skin is low-texture.
        expected = center + delta if delta is not None else (lk if lk is not None else center)
        matched, score = patch_match(self.template, gray, expected,
                                     self.radius, search_radius=min(self.max_step, 55.))
        next_xy = None
        method = None
        if delta is not None:
            proposed = center + delta
            # On disagreeing independent estimates, do not quietly jump.
            if lk is not None and euclidean(proposed, lk) > 15:
                return self._lose('inconsistent_optical_flow')
            if matched is not None and euclidean(proposed, matched) > 18:
                return self._lose('flow_template_disagree')
            # Keep user-selected pixel semantics: the explicitly tracked point
            # leads, nearby features only vote to reject divergence.
            next_xy = (0.8 * lk + 0.2 * proposed) if lk is not None else proposed
            method = 'manual_klt'
        elif lk is not None:
            if matched is not None and euclidean(lk, matched) > 18:
                return self._lose('point_template_disagree')
            next_xy, method = lk, 'manual_klt_point'
        elif matched is not None and score >= 0.88:
            next_xy, method = matched, 'manual_template'
        if next_xy is None:
            return self._lose('no_reliable_motion')
        if not np.all(np.isfinite(next_xy)) or euclidean(center, next_xy) > self.max_step:
            return self._lose('motion_jump_rejected')
        self.xy = np.asarray(next_xy, dtype=np.float32)
        self.prev_gray = gray.copy()
        updated = crop_square(gray, self.xy, self.radius)
        if updated is not None:
            self.template = updated
        self.reason = f'flow_points={features}; template={score:.3f}'
        return self._row(self.xy, method, self.reason,
                         klt=np.asarray(next_xy, dtype=np.float32))

    def _lose(self, reason):
        self.active = False  # explicit click required; NEVER auto-snap to another hand
        self.reason = reason
        return self._row(None, 'lost', reason)


def raw_missing(reason='no_seed'):
    return dict(raw=None, mp=None, klt=None, source='lost',
                segment=0, reason=reason, side='Manual')


class ManualSelectionUI:
    """OpenCV GUI with pixel-exact clicks and optional tracking review."""
    WIN = 'UnlockHolmes Step 2 - REAL fingertip (not yellow point)'

    def __init__(self, width, height, delay_ms=65):
        self.scale = min(1.0, 1280.0 / width, 820.0 / height)
        self.click_xy = None
        self.delay_ms = max(1, int(delay_ms))
        try:
            cv2.namedWindow(self.WIN, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.WIN, self._mouse)
        except cv2.error as exc:
            raise RuntimeError('OpenCV window unavailable: GUI version of opencv-python required') from exc

    def _mouse(self, event, mx, my, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Use EXACT image pixel under the cursor, no MediaPipe candidate search!
            self.click_xy = np.array([mx/self.scale, my/self.scale], np.float32)

    def present(self, frame, xy=None, banner='TRACKING', extra='SPACE pause   R click again   Q quit'):
        vis = cv2.resize(frame, (round(frame.shape[1]*self.scale),
                                  round(frame.shape[0]*self.scale)))
        if xy is not None:
            p = tuple(np.round(np.asarray(xy)*self.scale).astype(int))
            cv2.circle(vis, p, 7, (0, 0, 255), -1)
            cv2.circle(vis, p, 15, (255, 255, 255), 2)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 72), (25, 25, 25), -1)
        cv2.putText(vis, banner[:83], (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.67, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, extra[:92], (12, 57), cv2.FONT_HERSHEY_SIMPLEX,
                    0.57, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.WIN, vis)

    def prompt(self, frame, xy=None, *, phase='initial'):
        self.click_xy = None
        if phase == 'initial':
            banner='CLICK the actual fingertip pixel. No MediaPipe snapping.'
            extra='Left click start | N next frame if hidden | Q quit'
        elif phase == 'lost':
            banner='TRACK LOST: click the fingertip to RESTART tracking.'
            extra='Left click restart | C continue with blanks | Q quit'
        else:
            banner='REVIEW red dot: is it on the ACTUAL fingertip?'
            extra='C keep / continue | CLICK to fix position | Q quit'
        while True:
            self.present(frame, xy, banner, extra)
            key=cv2.waitKey(40) & 0xFF
            if self.click_xy is not None:
                p = self.click_xy.copy()
                self.click_xy = None
                if 0 <= p[0] < frame.shape[1] and 0 <= p[1] < frame.shape[0]:
                    return 'click', p
            if key in (ord('q'), ord('Q'), 27):
                raise RuntimeError('User cancelled Step 2 manual tracking (no partial results saved)')
            if phase=='initial' and key in (ord('n'), ord('N'), ord('s'), ord('S')):
                return 'skip', None
            if phase!='initial' and key in (ord('c'), ord('C'), 32):
                return 'continue', None

    def playback(self, frame, xy, frame_id, source):
        self.present(frame, xy,
                     f'FRAME {frame_id} | {source}',
                     'SPACE review/pause | R reseed now | Q quit')
        key = cv2.waitKey(self.delay_ms) & 0xff
        if key in (ord('q'), ord('Q'), 27):
            raise RuntimeError('User cancelled Step 2 manual tracking (no partial results saved)')
        if key in (ord('r'), ord('R'), 32):
            return 'reseed' if key in (ord('r'), ord('R')) else 'review'
        return None

    def close(self):
        try:
            cv2.destroyWindow(self.WIN)
        except cv2.error:
            pass


def track_manually(cap, first, last, fps, width, height, args):
    """Manual workflow, one row per video frame, including untracked frames."""
    ui = ManualSelectionUI(width, height, args.playback_delay)
    tracker = ManualFingerTracker(width, height, args.max_jump)
    rows = []
    skip_lost_prompt = False
    index = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if last is not None and index > last:
                break
            if index < first:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if tracker.segment == 0:
                choice, xy = ui.prompt(frame, phase='initial')
                if choice == 'click':
                    row = tracker.seed_point(gray, xy)
                else:
                    row = raw_missing('waiting_for_first_manual_click')
            else:
                row = tracker.step(gray)
                if row['raw'] is None and not skip_lost_prompt:
                    choice, xy = ui.prompt(frame, phase='lost')
                    if choice == 'click':
                        row = tracker.seed_point(gray, xy)
                        row['source'] = 'manual_reseed'
                        skip_lost_prompt = False
                    else:
                        skip_lost_prompt = True
                if args.review_every > 0 and (index - first) > 0 and (index - first) % args.review_every == 0:
                    choice, xy = ui.prompt(frame, row['raw'], phase='review')
                    if choice == 'click':
                        row = tracker.seed_point(gray, xy)
                        row['source'] = 'manual_reseed'
                        skip_lost_prompt = False
            action=ui.playback(frame, row['raw'], index, row['source'])
            if action in ('reseed', 'review'):
                choice, xy=ui.prompt(frame, row['raw'], phase='review')
                if choice=='click':
                    row=tracker.seed_point(gray, xy)
                    row['source']='manual_reseed'
                    skip_lost_prompt=False
            row['frame']=index
            row['time']=index/fps
            rows.append(row)
    finally:
        ui.close()
    return rows, tracker


def serialize_xy(xy, axis):
    return round(float(xy[axis]), 3) if xy is not None else ""


def export_csv(rows, output_path, width, height):
    fields = ["frame", "time_sec", "time_s", "x", "y", "raw_x", "raw_y",
              "corrected_x", "corrected_y", "x_px", "y_px",
              "detected", "valid", "source", "correction_status", "segment",
              "mp_x", "mp_y", "klt_x", "klt_y", "handedness", "reason"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for r in rows:
            p = r["corrected"]
            raw = r["raw"]
            writer.writerow(dict(frame=r["frame"], time_sec=round(r["time"], 6),
                time_s=round(r["time"], 6), x=serialize_xy(p, 0), y=serialize_xy(p, 1),
                x_px=serialize_xy(p, 0), y_px=serialize_xy(p, 1),
                raw_x=serialize_xy(raw, 0), raw_y=serialize_xy(raw, 1),
                corrected_x=serialize_xy(p, 0), corrected_y=serialize_xy(p, 1),
                detected=int(p is not None), valid=int(p is not None),
                source=r["source"], correction_status=r["correction_status"],
                segment=r["segment"], mp_x=serialize_xy(r["mp"], 0),
                mp_y=serialize_xy(r["mp"], 1), klt_x=serialize_xy(r["klt"], 0),
                klt_y=serialize_xy(r["klt"], 1), handedness=r["side"],
                reason=r["reason"]))


def draw_overlay(frame, row, trail):
    annotated = frame.copy()
    if len(trail) > 1:
        cv2.polylines(annotated, [np.array(trail[-120:], dtype=np.int32)], False,
                      (20, 190, 20), 2, cv2.LINE_AA)
    mp_point = row["mp"]
    if mp_point is not None:
        cv2.circle(annotated, tuple(np.round(mp_point).astype(int)), 7,
                   (0, 255, 255), 2)  # yellow: MediaPipe measurement
    point = row["corrected"]
    if point is not None:
        cv2.circle(annotated, tuple(np.round(point).astype(int)), 6,
                   (0, 30, 240), -1)  # red: corrected output
    cv2.putText(annotated, f"f={row['frame']} | {row['source']} | {row['side']}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return annotated


def save_trajectory(rows, path):
    # Plot without Matplotlib so only OpenCV, Numpy, MediaPipe are required.
    points = [r["corrected"] for r in rows if r["corrected"] is not None]
    canvas = np.full((800, 1000, 3), 255, np.uint8)
    if points:
        p = np.stack(points)
        minxy = p.min(axis=0)
        maxxy = p.max(axis=0)
        factor = min(860. / max(1., maxxy[0] - minxy[0]),
                     660. / max(1., maxxy[1] - minxy[1]))
        def project(q):
            return tuple(np.round((q - minxy) * factor + [70, 70]).astype(int))
        last = None
        last_segment = None
        for r in rows:
            q = r["corrected"]
            if q is None:
                last = None
                continue
            cur = project(q)
            if last is not None and last_segment == r["segment"]:
                cv2.line(canvas, last, cur, (30, 145, 50), 2, cv2.LINE_AA)
            last, last_segment = cur, r["segment"]
            cv2.circle(canvas, cur, 2, (50, 50, 220), -1)
        cv2.circle(canvas, project(p[0]), 8, (220, 40, 40), -1)
        cv2.circle(canvas, project(p[-1]), 8, (40, 40, 220), -1)
    else:
        cv2.putText(canvas, "No reliable finger points", (120, 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(canvas, "Camera-space fingertip trajectory (not rectified)",
                (22, 33), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Could not encode trajectory.png")
    encoded.tofile(str(path))  # Unicode-safe Windows output path


def execute(args):
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = Path(args.model).expanduser().resolve() if args.model else Path(__file__).with_name(MP_MODEL_NAME)
    if args.select != "click":
        if not model.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {model} (copy the team's hand_landmarker.task here)")
        model_data = model.read_bytes()
        if len(model_data) < 1_000_000:
            raise RuntimeError("MediaPipe model file looks incomplete")
    else:
        model_data = None  # manual mode uses no MediaPipe / no forced landmark snapping
    meta_start, meta_end = read_metadata_range(args.meta)
    first = (args.start_frame if args.start_frame is not None else meta_start or 0)
    last = args.end_frame if args.end_frame is not None else meta_end
    if first < 0 or (last is not None and last < first):
        raise ValueError("Invalid --start-frame/--end-frame range")
    lm_id = THUMB_TIP if args.finger == "thumb" else INDEX_TIP
    corrections = load_corrections(args.calibration_csv)
    rows = []
    with tempfile.TemporaryDirectory(prefix="unlockholmes_step2_") as temp:
        cap = open_capture(video, temp)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps < 1:
                fps = 30.
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width == 0 or height == 0:
                raise RuntimeError("Invalid video dimensions")
            if args.select == "click":
                rows, tracker = track_manually(cap, first, last, fps, width, height, args)
            else:
                # Auto selection uses preview motion, not the teammate's top-most-finger guess.
                side = args.side
                if args.select == "auto" and args.seed is None and side == "auto":
                    auto_side, scores, samples = choose_auto_side(
                        video, temp, model_data, lm_id, first, args.preview_frames)
                    if auto_side:
                        side = auto_side
                        print(f"[auto hand] {side}: motion={scores}, samples={samples}")
                        if scores["Left"] and scores["Right"] and (
                            min(scores.values()) / max(scores.values()) > 0.75):
                            print("[warning] Both hands move similarly. Prefer --select click or --side Left/Right")
                    else:
                        print("[warning] No hand in preview; tracking will initialize upon first detection")
                tracker = FingerTracker(width, height, side=side,
                                        seed=args.seed, max_jump=args.max_jump,
                                        max_klt_gap=args.max_klt_gap,
                                        reinit_after=args.reinit_after)
                last_ms = -1
                with hand_detector(model_data, "video") as detector:
                    i = -1
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        i += 1
                        if last is not None and i > last:
                            break
                        if i < first:
                            continue
                        time_ms = max(round(i * 1000. / fps), last_ms + 1)
                        last_ms = time_ms
                        found = med_candidates(detect(detector, frame, time_ms), width, height, lm_id)
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        data = tracker.update(i, gray, found)
                        data["frame"] = i
                        data["time"] = i / fps
                        rows.append(data)
        finally:
            cap.release()
        if not rows:
            raise RuntimeError("Video has no readable frames in selected interval")
        anchors = apply_calibration(rows, corrections, args.offset_x, args.offset_y)
        csv_out = out / "finger.csv"
        export_csv(rows, csv_out, width, height)
        # Second pass solely for overlay; prevents buffering all frames on long videos.
        temp_overlay = Path(temp) / "finger_overlay.mp4"
        writer = cv2.VideoWriter(str(temp_overlay), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot create MP4 overlay with OpenCV video writer")
        trail = []
        prev_segment = None
        try:
            # Stream a second pass; no large in-memory frame buffer even in click mode.
            cap2 = open_capture(video, temp)
            try:
                for i in range(first):
                    if not cap2.grab():
                        break
                for row in rows:
                    ok, frame = cap2.read()
                    if not ok:
                        raise RuntimeError("Cannot read video in visualization pass")
                    if row["corrected"] is None or row["segment"] != prev_segment:
                        trail = []
                    if row["corrected"] is not None:
                        trail.append(tuple(np.round(row["corrected"]).astype(int)))
                    prev_segment = row["segment"]
                    writer.write(draw_overlay(frame, row, trail))
            finally:
                cap2.release()
        finally:
            writer.release()
        if not temp_overlay.exists() or temp_overlay.stat().st_size == 0:
            raise RuntimeError("Annotated overlay not produced")
        shutil.copy2(temp_overlay, out / "finger_overlay.mp4")
    save_trajectory(rows, out / "trajectory.png")
    used_sources = sorted(set(r['source'] for r in rows) | {'lost'})
    sources = {src: sum(r['source'] == src for r in rows) for src in used_sources}
    valid_count = sum(r["corrected"] is not None for r in rows)
    report = dict(video=str(video), frames=len(rows), start_frame=first,
                  end_frame=rows[-1]["frame"], fps=fps, width=width, height=height,
                  finger=args.finger, selected_side=(tracker.locked_side if args.select != "click" else "Manual"),
                  valid_frames=valid_count, valid_ratio=valid_count / len(rows),
                  missing_frames=len(rows) - valid_count, sources=sources,
                  calibration_anchors_used=anchors,
                  note="Valid frames are tracked points, not verified contact points or pattern accuracy")
    (out / "tracking_quality.json").write_text(json.dumps(report, indent=2,
                                                    ensure_ascii=False), encoding="utf-8")
    print(f"[Step 2] {valid_count}/{len(rows)} valid, lost={sources['lost']} | {out}")
    return report


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="Input .mp4 or .mov")
    ap.add_argument("--meta", help="Step 1 video_info.json (if available)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--model", help="hand_landmarker.task path (default: beside script)")
    ap.add_argument("--finger", choices=("index", "thumb"), default="index")
    ap.add_argument("--side", choices=("auto", "Left", "Right"), default="auto",
                    help="Handedness label from MediaPipe; front-camera mirroring can reverse it")
    ap.add_argument("--select", choices=("auto", "click"), default="auto",
                    help="Click: TRUE pixel click + manual optical-flow tracking (GUI required); no MediaPipe snapping")
    ap.add_argument("--review-every", type=int, default=15,
                    help="Manual mode: pause to review every N frames, 0 disables; default 15")
    ap.add_argument("--playback-delay", type=int, default=75,
                    help="Manual mode: milliseconds per displayed frame (default 75)")
    ap.add_argument("--seed", type=float, nargs=2, metavar=("X", "Y"),
                    help="Optional initial fingertip position, in original-video pixels")
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--preview-frames", type=int, default=25)
    ap.add_argument("--max-jump", type=float, default=.055,
                    help="Maximum per-frame motion as a fraction of frame diagonal")
    ap.add_argument("--max-klt-gap", type=int, default=2,
                    help="Auto mode only: bridge this many missing MediaPipe frames")
    ap.add_argument("--reinit-after", type=int, default=10,
                    help="After N lost frames, permit new segment if exactly one hand is visible")
    ap.add_argument("--offset-x", type=float, default=0.,
                    help="Constant manual fingertip-to-contact offset (pixels)")
    ap.add_argument("--offset-y", type=float, default=0.)
    ap.add_argument("--calibration-csv", help="CSV columns frame,x,y for verified contact points")
    return ap


if __name__ == "__main__":
    try:
        execute(get_parser().parse_args())
    except ImportError as err:
        if "mediapipe" in str(err):
            raise SystemExit("Please install: python -m pip install opencv-python numpy mediapipe")
        raise
