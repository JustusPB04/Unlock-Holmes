#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KLT + RANSAC Homography phone tracker; fingertip LK; no AI.

Usage: python klt_phone_tracker.py input.mp4 [--max-gap 12] [--output outputs_klt]
First frame: click fingertip once, then SCREEN corners TL, TR, BR, BL.
ENTER confirms, R resets, ESC quits.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LK = dict(winSize=(31, 31), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
FB_LIMIT = 3.0
FINGER_JUMP = 80.0
MIN_INLIERS = 10
MIN_RATIO = .55
MAX_REPROJ = 3.5
MAX_CORNER_STEP = 90.0
EMA_ALPHA = .65  # larger = less lag, smaller = smoother


def click_points(frame, title, count):
    h, w = frame.shape[:2]
    scale = min(3., 1400. / max(h, w))
    size = (round(w * scale), round(h * scale))
    pts = []

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < count:
            pts.append((x / scale, y / scale))

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, click)
    while True:
        shown = cv2.resize(frame, size)
        for i, (x, y) in enumerate(pts):
            p = (round(x * scale), round(y * scale))
            cv2.circle(shown, p, 4, (255, 0, 255), -1)
            cv2.putText(shown, str(i + 1), (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 255), 2)
        cv2.imshow(title, shown)
        k = cv2.waitKey(30) & 255
        if k in (13, 10, 32) and len(pts) == count:
            break
        if k in (ord('r'), ord('R')):
            pts.clear()
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit('Cancelled')
    cv2.destroyWindow(title)
    return np.asarray(pts, np.float32)


def klt_step(prev, curr, points, max_jump=None):
    """Forward-backward checked LK. Returns next points and per-point valid mask."""
    if len(points) == 0:
        return points.copy(), np.zeros(0, bool)
    p0 = points.reshape(-1, 1, 2).astype(np.float32)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p0, None, **LK)
    if p1 is None or s1 is None:
        return points.copy(), np.zeros(len(points), bool)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(curr, prev, p1, None, **LK)
    if back is None or s2 is None:
        return points.copy(), np.zeros(len(points), bool)
    a, b, c = p0[:, 0], p1[:, 0], back[:, 0]
    valid = ((s1[:, 0] == 1) & (s2[:, 0] == 1) &
             np.isfinite(b).all(axis=1) &
             (np.linalg.norm(c - a, axis=1) <= FB_LIMIT))
    if max_jump is not None:
        valid &= np.linalg.norm(b - a, axis=1) <= max_jump
    return b, valid


def inside_mask(shape, corners, fingertip=None):
    """Only phone screen, slightly inset to avoid moving hand/background edges."""
    mask = np.zeros(shape, np.uint8)
    center = corners.mean(axis=0)
    inset = center + (corners - center) * .94
    cv2.fillConvexPoly(mask, np.round(inset).astype(np.int32), 255)
    if fingertip is not None and np.isfinite(fingertip).all():
        cv2.circle(mask, tuple(np.round(fingertip).astype(int)), 30, 0, -1)
    return mask


def new_features(gray, corners, existing, fingertip, max_new=250):
    mask = inside_mask(gray.shape, corners, fingertip)
    for p in existing:
        cv2.circle(mask, tuple(np.round(p).astype(int)), 12, 0, -1)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=max_new, qualityLevel=.008,
                                  minDistance=7, mask=mask, blockSize=5)
    return np.empty((0, 2), np.float32) if pts is None else pts[:, 0]


def good_homography(src, dst, corners):
    if len(src) < MIN_INLIERS:
        return None, None
    H, inlier = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or inlier is None or not np.isfinite(H).all():
        return None, None
    keep = inlier.ravel().astype(bool)
    if keep.sum() < MIN_INLIERS or keep.mean() < MIN_RATIO:
        return None, None
    predicted = cv2.perspectiveTransform(src[keep].reshape(-1, 1, 2), H)[:, 0]
    error = np.median(np.linalg.norm(predicted - dst[keep], axis=1))
    if error > MAX_REPROJ:
        return None, None
    transformed = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H)[:, 0]
    if not np.isfinite(transformed).all():
        return None, None
    # Reject degenerate / flipped / implausibly jumping quadrilaterals.
    area0 = cv2.contourArea(corners.astype(np.float32), oriented=True)
    area1 = cv2.contourArea(transformed.astype(np.float32), oriented=True)
    if area0 * area1 <= 0 or not (.55 <= abs(area1 / area0) <= 1.8):
        return None, None
    if np.linalg.norm(transformed - corners, axis=1).max() > MAX_CORNER_STEP:
        return None, None
    # Inliers must cover a meaningful part of the screen (not just one corner).
    bbox = np.ptp(src[keep], axis=0)
    phone_bbox = np.ptp(corners, axis=0)
    if np.any(bbox < np.maximum(phone_bbox * .22, 8)):
        return None, None
    return transformed, keep


def screen_coords(finger, corners):
    target = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.perspectiveTransform(finger.reshape(1, 1, 2), H)[0, 0]


def interpolate_short_gaps(values, valid, max_gap):
    """Only interpolate between known endpoints, never extrapolate."""
    result = values.copy()
    estimated = np.zeros(len(values), bool)
    known = np.flatnonzero(valid)
    for left, right in zip(known[:-1], known[1:]):
        gap = right - left - 1
        if 0 < gap <= max_gap:
            for t in range(left + 1, right):
                a = (t - left) / (right - left)
                result[t] = (1 - a) * values[left] + a * values[right]
                estimated[t] = True
    return result, estimated


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('video', nargs='?', default='inputs/input.mp4')
    ap.add_argument('--output', default='outputs_klt')
    ap.add_argument('--max-gap', type=int, default=12)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video: {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit('Empty video')
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    finger0 = click_points(frames[0], 'Click fingertip, ENTER', 1)[0]
    corners0 = click_points(frames[0], 'Screen corners: TL TR BR BL, ENTER', 4)
    n = len(frames)
    fingers = np.full((n, 2), np.nan, np.float32)
    corners_out = np.full((n, 4, 2), np.nan, np.float32)
    finger_ok = np.zeros(n, bool)
    phone_ok = np.zeros(n, bool)
    inlier_counts = np.zeros(n, int)
    fingers[0], corners_out[0] = finger0, corners0
    finger_ok[0] = phone_ok[0] = True

    # Points are tracked only on the phone, not the moving finger.
    corners = corners0.copy()
    points = new_features(grays[0], corners, np.empty((0, 2)), finger0)
    if len(points) < MIN_INLIERS:
        print('WARNING: too few screen features; use brighter/textured screen video')
    finger = finger0.copy()
    alive = True
    for t in range(1, n):
        prev, curr = grays[t - 1], grays[t]
        if alive:
            nxt, ok = klt_step(prev, curr, finger.reshape(1, 2), FINGER_JUMP)
            if ok[0]:
                finger = nxt[0]
                fingers[t], finger_ok[t] = finger, True
            else:
                alive = False  # preserve original fingertip LOST behavior

        next_pts, valid = klt_step(prev, curr, points)
        src, dst = points[valid], next_pts[valid]
        new_corners, inliers = good_homography(src, dst, corners)
        if new_corners is not None:
            # Smooth geometry, not individual independently tracked corners.
            corners = (EMA_ALPHA * new_corners + (1 - EMA_ALPHA) * corners).astype(np.float32)
            corners_out[t] = corners
            phone_ok[t] = True
            inlier_counts[t] = int(inliers.sum())
            points = dst[inliers]  # discard outliers before next frame
        else:
            # Never silently report an old corner as a successful observation.
            # Keep previous estimate internally, and attempt fresh KLT features.
            points = np.empty((0, 2), np.float32)

        if len(points) < 120:
            added = new_features(curr, corners, points, fingers[t] if finger_ok[t] else None)
            points = np.vstack((points, added)) if len(points) else added
        if t % 30 == 0:
            print(f'frame {t}/{n-1}: phone={"OK" if phone_ok[t] else "LOST"}, '
                  f'KLT points={len(points)}, inliers={inlier_counts[t]}')

    normalized = np.full((n, 2), np.nan, np.float32)
    valid = finger_ok & phone_ok
    for t in np.flatnonzero(valid):
        normalized[t] = screen_coords(fingers[t], corners_out[t])
    filled, interpolated = interpolate_short_gaps(normalized, valid, args.max_gap)

    with (out / 'trajectory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time_s', 'status', 'interpolated', 'inliers',
                         'finger_x_px', 'finger_y_px',
                         *[f'corner{i}_{axis}' for i in range(1, 5) for axis in ('x', 'y')],
                         'finger_x_screen_ratio', 'finger_y_screen_ratio'])
        def cell(x):
            return '' if not np.isfinite(x) else round(float(x), 4)
        for t in range(n):
            status = ('ok' if valid[t] else 'interpolated' if interpolated[t]
                      else 'finger_lost' if not finger_ok[t] else 'phone_lost')
            writer.writerow([t, round(t / fps, 4), status, int(interpolated[t]),
                             inlier_counts[t], *map(cell, fingers[t]),
                             *map(cell, corners_out[t].ravel()), *map(cell, filled[t])])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fingers[:, 0], fingers[:, 1], '.-', ms=2)
    axes[0].invert_yaxis()
    axes[0].set_title('Fingertip in video pixels')
    axes[0].set_xlabel('x (px)'); axes[0].set_ylabel('y (px)')
    axes[1].plot(filled[:, 0], filled[:, 1], '-', lw=1.5)
    if interpolated.any():
        axes[1].scatter(filled[interpolated, 0], filled[interpolated, 1],
                        s=10, marker='x', label='interpolated')
        axes[1].legend()
    axes[1].add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, color='black'))
    axes[1].set_xlim(-.2, 1.2); axes[1].set_ylim(1.2, -.2)
    axes[1].set_title('Fingertip relative to phone screen')
    axes[1].set_xlabel('x (screen ratio)'); axes[1].set_ylabel('y (screen ratio)')
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'trajectory.png', dpi=150)
    plt.close(fig)

    h, w = frames[0].shape[:2]
    video = cv2.VideoWriter(str(out / 'tracked.mp4'),
                            cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    trail = []
    for t, frame in enumerate(frames):
        img = frame.copy()
        if phone_ok[t]:
            poly = np.round(corners_out[t]).astype(np.int32)
            cv2.polylines(img, [poly], True, (0, 215, 255), 2)
            for i, p in enumerate(poly):
                cv2.circle(img, tuple(p), 5, (0, 215, 255), -1)
                cv2.putText(img, str(i + 1), tuple(p + 7),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 215, 255), 2)
        if finger_ok[t]:
            p = tuple(np.round(fingers[t]).astype(int))
            trail.append(p)
            if len(trail) > 1:
                cv2.polylines(img, [np.asarray(trail, np.int32)], False, (0, 255, 0), 2)
            cv2.circle(img, p, 6, (0, 255, 0), -1)
        cv2.putText(img, f'frame {t}  phone:{"OK" if phone_ok[t] else "LOST"} '
                    f'finger:{"OK" if finger_ok[t] else "LOST"} inliers:{inlier_counts[t]}',
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
        video.write(img)
    video.release()
    print(f'Done: {out}/trajectory.csv, trajectory.png, tracked.mp4')
    print(f'Phone OK {phone_ok.sum()}/{n}, finger OK {finger_ok.sum()}/{n}, '
          f'interpolated {interpolated.sum()} frames')


if __name__ == '__main__':
    main()
