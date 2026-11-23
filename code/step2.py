#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UnlockHolmes Step 2 — fingertip tracking ONLY (one standalone Python file).

Jiye's method: manually mark ONE fingertip, then track it using pyramidal
Lucas–Kanade optical flow with forward/backward consistency verification.

This file does NOT detect/track phone corners and does NOT apply Homography.
Use your independent Step 3 for phone border tracking (phone_corners.csv),
then match by absolute `frame` when combining them in Step 4.

Examples
--------
    pip install opencv-python numpy
    python step2.py input.mp4
    python step2.py input.mp4 --out results/step2_finger
    python step2.py --meta results/step1/metadata.json --out results/step2_finger
    python step2.py input.mp4 --frame 150 --start 100 --end 240
    python step2.py input.mp4 --annotation annotations/input.json
    python step2.py input.mp4 --reclick --no-video

Click the fingertip ONCE and press Enter (R: reset, Esc: cancel).
Older Jiye annotation JSONs containing `seed` and `corners` are supported;
`corners` is ignored. When starting in the middle of a frame range, tracking
runs both forward and backward from the manually selected seed frame.

Outputs (in --out folder, default outputs/<video stem>/):
    fingertip.csv  : frame, time_sec, time_s, status, finger_x_px, finger_y_px
    tracked.mp4    : fingertip-tracking-only overlay (unless --no-video)
    trajectory.png : fingertip trajectory in original VIDEO pixel coordinates
    fingertip_annotation.json : annotation cache (unless --annotation is passed)

Limitations: tracking is a single-image-point optical-flow estimate, not
finger recognition; drift is possible, and after a failed check the tracker
reports 'lost' for the rest of that directional pass (no re-detection).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class Config:
    # Original Jiye settings. Phone/ECC settings deliberately omitted.
    lk_win: int = 31
    lk_levels: int = 3
    fb_limit: float = 3.0
    finger_jump: float = 80.0


def open_video(video: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video}')
    # Match the independent Step 3: use stored video pixel coordinates,
    # not rotation metadata that OpenCV may apply automatically.
    if hasattr(cv2, 'CAP_PROP_ORIENTATION_AUTO'):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return cap


def frame_at(cap: cv2.VideoCapture, idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f'Could not read video frame {idx}')
    return frame


def track_finger(prev: np.ndarray, cur: np.ndarray,
                 pt: np.ndarray, cfg: Config) -> Optional[np.ndarray]:
    """Jiye's original 1-point KLT + forward/backward verification."""
    lk = dict(
        winSize=(cfg.lk_win, cfg.lk_win),
        maxLevel=cfg.lk_levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                  30, 0.01),
    )
    p0 = np.asarray(pt, np.float32).reshape(1, 1, 2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
    if p1 is None or s1 is None or s1[0, 0] != 1:
        return None
    bk, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
    if bk is None or s2 is None or s2[0, 0] != 1:
        return None
    if not np.isfinite(p1).all() or not np.isfinite(bk).all():
        return None
    if np.linalg.norm(bk[0, 0] - p0[0, 0]) > cfg.fb_limit:
        return None
    if np.linalg.norm(p1[0, 0] - p0[0, 0]) > cfg.finger_jump:
        return None
    return p1[0, 0]


def select_fingertip(frame: np.ndarray) -> list[float]:
    """GUI: click just one fingertip (NO phone corner clicks)."""
    h, w = frame.shape[:2]
    scale = min(3.0, 1400.0 / max(w, 1), 820.0 / max(h, 1))
    view = cv2.resize(frame, (round(w * scale), round(h * scale)))
    points: list[tuple[float, float]] = []
    title = 'Step2: click ONE fingertip / Enter: confirm / R: reset / Esc: quit'
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points[:] = [(x / scale, y / scale)]

    cv2.setMouseCallback(title, callback)
    try:
        while True:
            img = view.copy()
            if points:
                p = (round(points[0][0] * scale), round(points[0][1] * scale))
                cv2.circle(img, p, 6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, 'Click FINGERTIP -> Enter    R: reset    Esc: quit',
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .60,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(title, img)
            key = cv2.waitKey(30) & 255
            if key in (13, 10, 32) and points:
                return [float(v) for v in points[0]]
            if key in (ord('r'), ord('R')):
                points.clear()
            if key in (27, ord('q')):
                raise KeyboardInterrupt('Fingertip selection cancelled')
    finally:
        cv2.destroyWindow(title)


def read_annotation(video: Path, path: Path, chosen_frame: int,
                    reclick: bool) -> tuple[int, np.ndarray]:
    if path.is_file() and not reclick:
        obj = json.loads(path.read_text(encoding='utf-8'))
        if 'seed' not in obj:
            raise ValueError(f'Annotation has no seed: {path}')
        fi = int(obj.get('seed_frame', chosen_frame))
        xy = np.asarray(obj['seed'], dtype=np.float32)
        print(f'[Step 2] Reusing fingertip annotation: {path} (frame {fi})')
        return fi, xy

    cap = open_video(video)
    try:
        frame = frame_at(cap, chosen_frame)
    finally:
        cap.release()
    xy = np.asarray(select_fingertip(frame), dtype=np.float32)
    obj = dict(video=video.name, seed_frame=chosen_frame,
               seed=[float(x) for x in xy])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Step 2] Saved fingertip annotation: {path}')
    return chosen_frame, xy


def track_direction(video: Path, seed_frame: int, seed: np.ndarray,
                    last_frame: int, direction: int, cfg: Config,
                    width: int, height: int) -> dict[int, Optional[np.ndarray]]:
    """Track from the seed in one direction; never silently re-initialize."""
    assert direction in (-1, 1)
    result: dict[int, Optional[np.ndarray]] = {}
    if last_frame == seed_frame:
        return result
    cap = open_video(video)
    try:
        prev = cv2.cvtColor(frame_at(cap, seed_frame), cv2.COLOR_BGR2GRAY)
        pt = np.asarray(seed, np.float32)
        alive = True
        for fi in range(seed_frame + direction, last_frame + direction, direction):
            if not alive:
                result[fi] = None
                continue
            # Sequential forward reads are efficient; seeking handles backward.
            if direction == 1:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f'Could not decode frame {fi}')
            else:
                frame = frame_at(cap, fi)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                nxt = track_finger(prev, gray, pt, cfg)
            except cv2.error:
                nxt = None
            if (nxt is None or not np.isfinite(nxt).all() or
                    not (0 <= nxt[0] < width and 0 <= nxt[1] < height)):
                result[fi] = None
                alive = False
            else:
                pt = nxt
                result[fi] = pt.copy()
            prev = gray
    finally:
        cap.release()
    return result


def write_csv(path: Path, points: dict[int, Optional[np.ndarray]],
              seed_frame: int, fps: float, start: int, end: int):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time_sec', 'time_s', 'status',
                         'finger_x_px', 'finger_y_px'])
        for fi in range(start, end + 1):
            xy = points.get(fi)
            status = 'lost' if xy is None else ('anchor' if fi == seed_frame else 'tracked')
            values = ['', ''] if xy is None else [round(float(xy[0]), 4),
                                                  round(float(xy[1]), 4)]
            writer.writerow([fi, round(fi / fps, 5), round(fi / fps, 5),
                             status, *values])


def draw_output(video: Path, out_dir: Path,
                points: dict[int, Optional[np.ndarray]],
                start: int, end: int, fps: float,
                width: int, height: int, render_video: bool):
    """Pixel-coordinate trajectory and optional fingertip-only overlay video."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    trail = []
    last = None
    for fi in range(start, end + 1):
        xy = points.get(fi)
        if xy is None:
            last = None
            continue
        p = tuple(np.rint(xy).astype(int))
        trail.append(p)
        if last is not None:
            cv2.line(canvas, last, p, (20, 140, 20), 2, cv2.LINE_AA)
        last = p
    if trail:
        cv2.circle(canvas, trail[0], 6, (255, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, trail[-1], 6, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / 'trajectory.png'), canvas)

    if not render_video:
        return
    cap = open_video(video)
    writer = cv2.VideoWriter(str(out_dir / 'tracked.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('Could not create tracked.mp4')
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        trace = []
        last_ok = None
        for fi in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Could not render frame {fi}')
            xy = points.get(fi)
            if xy is not None:
                p = tuple(np.rint(xy).astype(int))
                if last_ok is not None:
                    cv2.line(frame, last_ok, p, (0, 200, 0), 2, cv2.LINE_AA)
                cv2.circle(frame, p, 7, (0, 255, 0), -1, cv2.LINE_AA)
                last_ok = p
            else:
                last_ok = None
            label = 'LOST' if xy is None else 'FINGERTIP OK'
            cv2.putText(frame, f'Step 2 | frame {fi} | {label}', (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, .65,
                        (0, 0, 255) if xy is None else (0, 230, 0),
                        2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
        cap.release()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('video', nargs='?', type=Path,
                        help='Input video (optional if --meta contains source_video)')
    parser.add_argument('--video', dest='video_opt', type=Path,
                        help='Same as positional video (Step 3-like syntax)')
    parser.add_argument('--meta', type=Path,
                        help='Optional Step 1 JSON with source_video/start_frame/end_frame')
    parser.add_argument('--out', type=Path,
                        help='Output directory (default: outputs/<video stem>)')
    parser.add_argument('--annotation', type=Path,
                        help='JSON with seed_frame and seed (also supports old Jiye JSON)')
    parser.add_argument('--frame', type=int,
                        help='Frame on which to click fingertip (default: start frame)')
    parser.add_argument('--start', type=int, help='First output frame (inclusive)')
    parser.add_argument('--end', type=int, help='Last output frame (inclusive)')
    parser.add_argument('--reclick', action='store_true',
                        help='Replace cached fingertip annotation')
    parser.add_argument('--no-video', action='store_true',
                        help='Skip tracked.mp4 for faster batch runs')
    parser.add_argument('--lk-win', type=int, default=31)
    parser.add_argument('--lk-levels', type=int, default=3)
    parser.add_argument('--fb-limit', type=float, default=3.0)
    parser.add_argument('--finger-jump', type=float, default=80.0)
    args = parser.parse_args()

    if args.video and args.video_opt:
        parser.error('Specify video either positionally or with --video, not both')
    meta = {}
    if args.meta:
        meta = json.loads(args.meta.read_text(encoding='utf-8'))
    video = args.video_opt or args.video
    if video is None and meta.get('source_video'):
        video = Path(meta['source_video'])
        if not video.is_file() and args.meta:
            video = args.meta.parent / video
    if video is None:
        parser.error('Video path required (or --meta with source_video)')
    video = video.expanduser().resolve()
    if not video.is_file():
        parser.error(f'Video not found: {video}')

    cap = open_video(video)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total <= 0 or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('Invalid video frame count, FPS or size')
    finally:
        cap.release()

    start = args.start if args.start is not None else int(meta.get('start_frame', 0))
    end = args.end if args.end is not None else int(meta.get('end_frame', total - 1))
    if not (0 <= start <= end < total):
        parser.error(f'Invalid frame range {start}..{end}; video has 0..{total-1}')
    chosen = args.frame if args.frame is not None else start
    if not start <= chosen <= end:
        parser.error('--frame must be within --start .. --end')

    out_dir = args.out or (Path('outputs') / video.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = args.annotation or (out_dir / 'fingertip_annotation.json')
    try:
        seed_frame, seed = read_annotation(video, annotation_path, chosen, args.reclick)
    except cv2.error as exc:
        raise RuntimeError('OpenCV GUI unavailable. Run on a GUI machine or use '
                           '--annotation existing.json') from exc
    if seed.shape != (2,) or not np.isfinite(seed).all():
        parser.error('Invalid fingertip seed coordinate in JSON')
    if not (start <= seed_frame <= end):
        parser.error(f'Cached annotation frame {seed_frame} is outside requested '
                     'range; use --reclick')
    if not (0 <= seed[0] < width and 0 <= seed[1] < height):
        parser.error('Fingertip seed is outside video image')
    if not args.annotation and args.frame is not None and seed_frame != args.frame:
        print(f'[Step 2] NOTE: cached frame {seed_frame} overrides --frame {args.frame}; '
              'use --reclick to change it.')

    cfg = Config(args.lk_win, args.lk_levels, args.fb_limit, args.finger_jump)
    points: dict[int, Optional[np.ndarray]] = {seed_frame: seed}
    if seed_frame > start:
        points.update(track_direction(video, seed_frame, seed, start, -1,
                                      cfg, width, height))
    if seed_frame < end:
        points.update(track_direction(video, seed_frame, seed, end, 1,
                                      cfg, width, height))
    write_csv(out_dir / 'fingertip.csv', points, seed_frame, fps, start, end)
    draw_output(video, out_dir, points, start, end, fps, width, height,
                not args.no_video)
    n_tracked = sum(points.get(fi) is not None for fi in range(start, end+1))
    print(f'[DONE] Step 2 fingertip ONLY | tracked {n_tracked}/{end-start+1} frames')
    print(f'  { (out_dir / "fingertip.csv").resolve() }')
    print(f'  { (out_dir / "trajectory.png").resolve() }')
    if not args.no_video:
        print(f'  { (out_dir / "tracked.mp4").resolve() }')
    print('  Phone corner tracking and Homography: NOT performed here (Step 3 / Step 4).')


if __name__ == '__main__':
    main()
