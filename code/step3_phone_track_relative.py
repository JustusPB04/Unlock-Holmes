"""UnlockHolmes Step 3: track four phone corners using local OpenCV only.



Selection uses Step 1 anchor frame (can be outside the analysis interval).

Outputs per-frame corners, tracking quality, and an overlay video.

"""

from __future__ import annotations



import argparse

import csv

import json

from pathlib import Path



import cv2

import numpy as np



NAMES = ('TL', 'TR', 'BR', 'BL')

WINDOW = 'UnlockHolmes Step3 - phone corners (TL TR BR BL)'





def arguments():

    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument('--meta', type=Path, required=True, help='Step 1 video_info.json')

    p.add_argument('--video', type=Path, default=None, help='Override source_video in Step 1 metadata')

    p.add_argument('--out', type=Path, default=Path('results/step3'))

    p.add_argument('--corners-json', type=Path, help='Skip GUI; JSON with TL/TR/BR/BL or list of 4 [x,y] corners')

    p.add_argument('--auto-init', action='store_true', help='Attempt quadrilateral detection at anchor; manually adjust in GUI')

    p.add_argument('--no-gui', action='store_true', help='Require --corners-json, or --auto-init if detection succeeds')

    p.add_argument('--show', action='store_true', help='Show tracking progress (Q to close preview, tracking continues)')
    p.add_argument('--select-zoom', type=float, default=2.0, help='Initial zoom for selecting corners (1.0 = full view)')

    p.add_argument('--min-inliers', type=int, default=8)

    p.add_argument('--min-inlier-ratio', type=float, default=0.45)

    p.add_argument('--max-shift-ratio', type=float, default=0.04,
                   help='Max corner displacement per frame / phone screen diagonal (default 4%%)')
    p.add_argument('--max-deformation-ratio', type=float, default=0.025,
                   help='Max corner motion residual after removing mean translation / screen diagonal (default 2.5%%)')
    p.add_argument('--max-corner-shift', type=float, default=None,
                   help='Optional additional ABSOLUTE px cap (default disabled)')

    return p.parse_args()





def frame_at(cap, i):

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))

    ok, im = cap.read()

    if not ok or im is None:

        raise RuntimeError(f'Unable to read video frame {i}')

    return im





def ordered_quad(raw):

    pts = np.asarray(raw, dtype=np.float32)

    if pts.shape != (4, 2) or not np.isfinite(pts).all():

        raise ValueError('Expected four valid [x,y] points')

    # Preserve requested TL,TR,BR,BL ordering; don't reorder during tracking.
    if abs(cv2.contourArea(pts)) < 100:

        raise ValueError('Quadrilateral area too small')

    return pts





def check_quad(pts, w, h):

    pts = ordered_quad(pts)

    if np.any(pts[:, 0] < -0.1 * w) or np.any(pts[:, 0] > 1.1 * w) or np.any(pts[:, 1] < -0.1 * h) or np.any(pts[:, 1] > 1.1 * h):

        raise ValueError('Phone corners too far outside the image')

    if not cv2.isContourConvex(pts.astype(np.float32)):

        raise ValueError('Corners must form a convex TL/TR/BR/BL quadrilateral')

    return pts





def auto_detect(frame):

    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 45, 130)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    options = []

    for c in contours:

        peri = cv2.arcLength(c, True)

        poly = cv2.approxPolyDP(c, 0.025 * peri, True)

        if len(poly) != 4 or not cv2.isContourConvex(poly):

            continue

        area = cv2.contourArea(poly)

        if area < w * h * 0.015 or area > w * h * 0.90:

            continue

        p = poly[:, 0, :].astype(np.float32)

        s, d = p.sum(axis=1), np.diff(p, axis=1)[:, 0]

        ids = [int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]

        if len(set(ids)) != 4:

            continue

        q = p[ids]

        if cv2.contourArea(q) < 100:

            continue

        options.append((area, q))

    return max(options, key=lambda x: x[0])[1] if options else None





def load_corners(path):

    data = json.loads(path.read_text(encoding='utf-8'))

    if isinstance(data, dict):

        data = data.get('corners', data)

        if isinstance(data, dict):

            data = [data[k] for k in NAMES]

    return ordered_quad(data)





def select_corners(frame, initial=None, initial_zoom=2.0):
    """Select four virtual screen corners from a single zoomed image.

    The displayed image is a cropped region enlarged to fit the selection
    window. Clicks are converted back to full-resolution video coordinates.
    Right-click to re-center; +/- zoom; 0 resets to full view.
    """
    h, w = frame.shape[:2]
    clicks = [] if initial is None else [list(map(float, p)) for p in initial]
    state = {
        'zoom': max(1.0, float(initial_zoom)),
        'cx': float(w) / 2.0,
        'cy': float(h) / 2.0,
        'viewport': (0., 0., float(w), float(h)),
        'display': (w, h),
    }
    # Keep display dimensions fixed across zoom levels, so cursor-to-video
    # mapping does not change due to different window sizes.
    display_scale = min(1.0, 1200. / w, 800. / h)
    dw, dh = round(w * display_scale), round(h * display_scale)
    state['display'] = (dw, dh)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def to_original(x, y):
        x0, y0, cw, ch = state['viewport']
        return [float(x0 + x * cw / dw), float(y0 + y * ch / dh)]

    def mouse(event, x, y, flags, param):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        if not (0 <= x < dw and 0 <= y < dh):
            return
        original = to_original(x, y)
        if event == cv2.EVENT_RBUTTONDOWN:
            state['cx'], state['cy'] = original
        else:
            if len(clicks) == 4:
                clicks.clear()
            clicks.append(original)

    cv2.setMouseCallback(WINDOW, mouse)
    try:
        while True:
            zoom = state['zoom']
            crop_w = w / zoom
            crop_h = h / zoom
            x0 = max(0., min(float(w) - crop_w, state['cx'] - crop_w / 2))
            y0 = max(0., min(float(h) - crop_h, state['cy'] - crop_h / 2))
            # Convert to pixel bounds with integer crop for crisp visuals.
            x0_i, y0_i = int(round(x0)), int(round(y0))
            x1_i = min(w, int(round(x0 + crop_w)))
            y1_i = min(h, int(round(y0 + crop_h)))
            actual_w = x1_i - x0_i
            actual_h = y1_i - y0_i
            state['viewport'] = (float(x0_i), float(y0_i), float(actual_w), float(actual_h))
            crop = frame[y0_i:y1_i, x0_i:x1_i]
            img = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)

            def screen_pos(p):
                px = round((p[0] - x0_i) / actual_w * dw)
                py = round((p[1] - y0_i) / actual_h * dh)
                return (px, py)

            for k, p in enumerate(clicks):
                px, py = screen_pos(p)
                if 0 <= px < dw and 0 <= py < dh:
                    # Tiny crosshair so the intersection stays visible.
                    cv2.drawMarker(img, (px, py), (0, 255, 255), cv2.MARKER_CROSS,
                                   markerSize=9, thickness=1, line_type=cv2.LINE_AA)
                    cv2.putText(img, NAMES[k], (px + 8, py - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1, cv2.LINE_AA)
            if len(clicks) == 4:
                q = np.array([screen_pos(p) for p in clicks], np.int32)
                cv2.polylines(img, [q], True, (0, 220, 220), 1, cv2.LINE_AA)

            status = f'{NAMES[len(clicks)] if len(clicks)<4 else "DONE"} | zoom {zoom:.1f}x | +/- zoom | right click pan | 0 reset | Backspace undo | Enter save | R reset | Q quit'
            cv2.rectangle(img, (0, 0), (dw, 28), (20, 20, 20), -1)
            cv2.putText(img, status, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, img)
            key = cv2.waitKey(30) & 0xff
            if key in (ord('q'), 27):
                raise KeyboardInterrupt('Phone selection cancelled')
            if key in (ord('r'), ord('R')):
                clicks.clear()
            if key in (8, 127) and clicks:
                clicks.pop()
            if key in (ord('+'), ord('=')):
                state['zoom'] = min(8.0, state['zoom'] * 1.25)
            if key in (ord('-'), ord('_')):
                state['zoom'] = max(1.0, state['zoom'] / 1.25)
            if key == ord('0'):
                state['zoom'] = 1.0
                state['cx'], state['cy'] = float(w)/2, float(h)/2
            if key in (13, 10, ord('w')) and len(clicks) == 4:
                try:
                    return check_quad(clicks, w, h)
                except ValueError as exc:
                    print('[WARN]', exc, 'Press R and select again.')
    finally:
        cv2.destroyWindow(WINDOW)


def feature_points(gray, quad, exclusion=None, max_corners=250):

    mask = np.zeros(gray.shape[:2], np.uint8)

    # Most stable features are on the phone, not the moving hand/background.
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)

    mask = cv2.erode(mask, np.ones((13, 13), np.uint8), iterations=1)

    if exclusion is not None and len(exclusion):

        for p in exclusion.reshape(-1, 2):

            cv2.circle(mask, tuple(np.rint(p).astype(int)), 8, 0, -1)

    return cv2.goodFeaturesToTrack(gray, maxCorners=max_corners, qualityLevel=0.012,

                                   minDistance=6, mask=mask, blockSize=5)





def screen_diagonal(quad):
    """Screen-relative scale from opposite edges, independent of frame resolution.

    TL->BL and TR->BR are the two short edges in this project's portrait
    screen coordinates, even when the device appears rotated in the video.
    """
    q = np.asarray(quad, dtype=np.float64)
    width = 0.5 * (np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2]))
    height = 0.5 * (np.linalg.norm(q[0] - q[1]) + np.linalg.norm(q[3] - q[2]))
    return float(np.hypot(width, height))


def track_one(prev_gray, gray, prev_quad, points, cfg):
    """Return (quad, features, inliers, ratio, metrics), rejecting implausible motion."""
    diag = screen_diagonal(prev_quad)
    allowed_shift = diag * cfg.max_shift_ratio
    if cfg.max_corner_shift is not None:
        allowed_shift = min(allowed_shift, cfg.max_corner_shift)
    allowed_deform = diag * cfg.max_deformation_ratio
    metrics = {
        'reason': '', 'screen_diagonal_px': diag,
        'max_shift_px': None, 'allowed_shift_px': allowed_shift,
        'deformation_px': None, 'allowed_deformation_px': allowed_deform,
        'area_ratio': None,
    }

    def reject(reason, n=0, ratio=0.0):
        metrics['reason'] = reason
        return None, None, int(n), float(ratio), metrics

    if points is None or len(points) < cfg.min_inliers:
        return reject('not_enough_features')

    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, points, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if nxt is None or st is None:
        return reject('forward_flow_failed')

    back, sb, _ = cv2.calcOpticalFlowPyrLK(
        gray, prev_gray, nxt, None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if back is None or sb is None:
        return reject('backward_flow_failed')

    old = points.reshape(-1, 2)
    new = nxt.reshape(-1, 2)
    err = np.linalg.norm(old - back.reshape(-1, 2), axis=1)
    valid = (st.reshape(-1) > 0) & (sb.reshape(-1) > 0) & (err < 2.5)
    if int(valid.sum()) < max(cfg.min_inliers, 4):
        return reject('not_enough_bidirectional_points', valid.sum())
    old, new = old[valid], new[valid]

    H, inlier = cv2.findHomography(old, new, cv2.RANSAC, 3.0)
    if H is None or inlier is None:
        return reject('homography_failed')
    good = inlier.reshape(-1).astype(bool)
    count, ratio = int(good.sum()), float(good.mean())
    if count < cfg.min_inliers or ratio < cfg.min_inlier_ratio:
        return reject('not_enough_ransac_inliers', count, ratio)

    next_quad = cv2.perspectiveTransform(prev_quad.reshape(1, 4, 2), H)[0]
    height, width = gray.shape
    try:
        check_quad(next_quad, width, height)
    except ValueError:
        return reject('invalid_quad', count, ratio)

    motion = np.asarray(next_quad, float) - np.asarray(prev_quad, float)
    max_shift = float(np.linalg.norm(motion, axis=1).max())
    mean_motion = motion.mean(axis=0)
    deformation = float(np.linalg.norm(motion - mean_motion, axis=1).max())
    prev_area = abs(cv2.contourArea(prev_quad))
    curr_area = abs(cv2.contourArea(next_quad))
    area_ratio = float(curr_area / max(prev_area, 1e-6))
    metrics.update(max_shift_px=max_shift, deformation_px=deformation, area_ratio=area_ratio)

    if max_shift > allowed_shift:
        return reject('corner_shift_exceeded', count, ratio)
    if deformation > allowed_deform:
        return reject('deformation_exceeded', count, ratio)
    if not 0.65 <= area_ratio <= 1.5:
        return reject('area_change_exceeded', count, ratio)

    metrics['reason'] = 'accepted'
    return next_quad, new[good].reshape(-1, 1, 2).astype(np.float32), count, ratio, metrics


def run_direction(cap, anchor_idx, target_indices, anchor_gray, anchor_quad, cfg):
    if not target_indices:
        return {}
    prev_gray = anchor_gray
    quad = anchor_quad.copy()
    points = feature_points(prev_gray, quad)
    prev_idx = anchor_idx
    outcomes = {}
    for pos, idx in enumerate(target_indices):
        img = frame_at(cap, idx)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if abs(idx - prev_idx) != 1:
            raise RuntimeError('Tracking indices must be sequential from anchor')
        q, good_pts, n, ratio, metrics = track_one(prev_gray, gray, quad, points, cfg)
        if q is None:
            # Do not propagate an implausible quad or quietly label it tracked.
            outcomes[idx] = (None, 'lost', n, ratio, metrics)
            for later in target_indices[pos+1:]:
                later_metrics = {'reason': 'blocked_after_failure_at_' + str(idx)}
                outcomes[later] = (None, 'lost', 0, 0.0, later_metrics)
            print(f'[REJECT] frame {idx}: {metrics["reason"]} | '
                  f'max shift={metrics["max_shift_px"]} / {metrics["allowed_shift_px"]:.2f}px | '
                  f'deformation={metrics["deformation_px"]} / {metrics["allowed_deformation_px"]:.2f}px')
            break
        outcomes[idx] = (q.copy(), 'tracked', n, ratio, metrics)
        quad, prev_gray, prev_idx = q, gray, idx
        fresh = feature_points(gray, quad, good_pts, max_corners=250)
        if fresh is not None and len(good_pts) > 0:
            points = np.concatenate([good_pts, fresh], axis=0)[:350]
        else:
            points = good_pts if fresh is None else fresh
    return outcomes


def overlay(frame, idx, quad, status, count=0, ratio=0.0):

    vis = frame.copy()

    color = (0, 220, 0) if status in ('anchor', 'tracked') else (0, 0, 255)

    if quad is not None:

        poly = np.rint(quad).astype(np.int32)

        cv2.polylines(vis, [poly], True, color, 3)

        for label, p in zip(NAMES, poly):

            cv2.circle(vis, tuple(p), 6, (0, 255, 255), -1)

            cv2.putText(vis, label, tuple(p + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(vis, f'FRAME {idx} | {status.upper()} | inliers {count}, ratio {ratio:.2f}',

                (18, 32), cv2.FONT_HERSHEY_SIMPLEX, .68, (0, 0, 0), 4)

    cv2.putText(vis, f'FRAME {idx} | {status.upper()} | inliers {count}, ratio {ratio:.2f}',

                (18, 32), cv2.FONT_HERSHEY_SIMPLEX, .68, color, 2)

    return vis





def main():

    a = arguments()
    if not (0 < a.max_shift_ratio <= 1 and 0 < a.max_deformation_ratio <= 1):
        raise ValueError('Movement and deformation ratios must be in (0, 1]')
    if a.max_corner_shift is not None and a.max_corner_shift <= 0:
        raise ValueError('--max-corner-shift must be positive')

    info = json.loads(a.meta.read_text(encoding='utf-8'))

    src = a.video or Path(info['source_video'])

    if not src.is_file():

        raise FileNotFoundError(f'Video not found: {src}. Supply --video video\\filename.mp4')

    cap = cv2.VideoCapture(str(src))

    if not cap.isOpened():

        raise RuntimeError(f'Cannot open video: {src}')

    try:

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fps = float(cap.get(cv2.CAP_PROP_FPS))

        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        anchor, start, end = (int(info[k]) for k in ('anchor_frame', 'start_frame', 'end_frame'))

        if not (0 <= anchor < total and 0 <= start <= end < total and fps > 0):

            raise ValueError('Invalid anchor/start/end frame numbers or FPS')

        frame = frame_at(cap, anchor)

        guess = auto_detect(frame) if a.auto_init else None

        if a.corners_json:

            quad = check_quad(load_corners(a.corners_json), w, h)

        elif a.no_gui:

            if guess is None:

                raise ValueError('In --no-gui mode, use --corners-json or successful --auto-init')

            quad = check_quad(guess, w, h)

        else:

            print('[Step3] Click phone corners in order TL -> TR -> BR -> BL, then Enter.')

            print('R=reset, Backspace=undo, Q=quit. Auto detected corners must be visually checked.')

            quad = select_corners(frame, guess, a.select_zoom)

        a.out.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(a.out / 'phone_anchor.jpg'), overlay(frame, anchor, quad, 'anchor'))

        (a.out / 'phone_anchor.json').write_text(json.dumps({'anchor_frame': anchor,

                    'corners': {n: [round(float(v), 3) for v in p] for n, p in zip(NAMES, quad)}}, indent=2), encoding='utf-8')

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        forward = list(range(anchor + 1, end + 1)) if end > anchor else []

        backward = list(range(anchor - 1, start - 1, -1)) if start < anchor else []

        results = {anchor: (quad.copy(), 'anchor', 0, 1.0, {
            'reason': 'anchor', 'screen_diagonal_px': screen_diagonal(quad),
            'max_shift_px': 0.0, 'allowed_shift_px': screen_diagonal(quad) * a.max_shift_ratio,
            'deformation_px': 0.0,
            'allowed_deformation_px': screen_diagonal(quad) * a.max_deformation_ratio,
            'area_ratio': 1.0,
        })}

        results.update(run_direction(cap, anchor, forward, gray, quad, a))

        results.update(run_direction(cap, anchor, backward, gray, quad, a))

        # An anchor outside the analysis window is valid: process all required frames between anchor and interval.
        path_csv = a.out / 'phone_corners.csv'

        path_video = a.out / 'phone_overlay.mp4'

        writer = cv2.VideoWriter(str(path_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        if not writer.isOpened():

            raise RuntimeError('Cannot open MP4 output writer')

        fields = ['frame', 'time_sec', 'status', 'inliers', 'inlier_ratio'] + [f'{k}_{dim}' for k in NAMES for dim in ('x', 'y')]
        metric_fields = ['frame', 'status', 'reason', 'inliers', 'inlier_ratio', 'screen_diagonal_px',
                         'max_shift_px', 'allowed_shift_px', 'deformation_px',
                         'allowed_deformation_px', 'area_ratio']

        ok_frames = 0

        try:
            with path_csv.open('w', newline='', encoding='utf-8') as f, \
                 (a.out / 'motion_diagnostics.csv').open('w', newline='', encoding='utf-8') as d:
                csv_writer = csv.DictWriter(f, fieldnames=fields)
                metrics_writer = csv.DictWriter(d, fieldnames=metric_fields)
                csv_writer.writeheader()
                metrics_writer.writeheader()
                for idx in range(start, end + 1):
                    q, status, cnt, ratio, metrics = results.get(
                        idx, (None, 'lost', 0, 0.0, {'reason': 'not_computed'}))
                    row = dict(frame=idx, time_sec=round(idx / fps, 4),
                               status=status, inliers=cnt, inlier_ratio=round(ratio, 3))
                    for name, pt in zip(NAMES, q if q is not None else [[None, None]] * 4):
                        row[f'{name}_x'] = '' if pt[0] is None else round(float(pt[0]), 3)
                        row[f'{name}_y'] = '' if pt[1] is None else round(float(pt[1]), 3)
                    csv_writer.writerow(row)
                    diag_row = dict(frame=idx, status=status, inliers=cnt,
                                    inlier_ratio=round(ratio, 3))
                    for k in metric_fields[2:]:
                        if k not in ('inliers', 'inlier_ratio'):
                            value = metrics.get(k, '')
                            diag_row[k] = '' if value is None else (round(value, 5) if isinstance(value, float) else value)
                    metrics_writer.writerow(diag_row)
                    vis = overlay(frame_at(cap, idx), idx, q, status, cnt, ratio)
                    if status == 'lost':
                        cv2.putText(vis, str(metrics.get('reason', 'lost'))[:60], (18, 65),
                                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                    writer.write(vis)
                    ok_frames += status != 'lost'
                    if a.show:
                        cv2.imshow('UnlockHolmes Step3 - preview', vis)
                        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                            a.show = False
                            cv2.destroyWindow('UnlockHolmes Step3 - preview')
        finally:

            writer.release()

            if a.show:

                cv2.destroyAllWindows()

        print(f'[DONE] Step 3: valid {ok_frames}/{end - start + 1} frames')

        print(' ', path_csv.resolve())

        print(' ', path_video.resolve())

        print(' ', (a.out / 'phone_anchor.jpg').resolve())
        print(' ', (a.out / 'motion_diagnostics.csv').resolve())

    finally:

        cap.release()





if __name__ == '__main__':

    try:

        main()

    except KeyboardInterrupt as e:

        print(f'[CANCELLED] {e}')

        raise SystemExit(1)
