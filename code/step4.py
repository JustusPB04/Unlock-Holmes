#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UnlockHolmes Step 4: fingertip camera pixels -> phone-plane coordinates (u,v).

Compatible with:
  Step 1: results/vXX/step1/video_info.json
  Step 2 (fingertip only): results/vXX/step2/fingertip.csv
  Step 3 V4: results/vXX/step3_v4/phone_corners.csv

Match the two CSVs using absolute frame indices, then apply a per-frame
perspective transform. Step 4 does not guess the Android pattern.

Example:
  python code/step4.py --video video/v36.mov \
      --meta results/v36/step1/video_info.json \
      --finger results/v36/step2/fingertip.csv \
      --phone results/v36/step3_v4/phone_corners.csv \
      --out results/v36/step4_v4 --show
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

NAMES = ('TL', 'TR', 'BR', 'BL')
DEST = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
VALID_PHONE_STATUSES = {'anchor', 'tracked', 'ok', 'recovered'}
VALID_FINGER_STATUSES = {'anchor', 'tracked', 'ok', 'recovered', 'mediapipe', 'klt_short', 'manual'}


def args_parser(argv=None):
    p = argparse.ArgumentParser(description='Step 4: normalize fingertip using tracked phone corners')
    p.add_argument('--video', type=Path, required=True, help='Original .mov/.mp4 video')
    p.add_argument('--meta', type=Path, required=True, help='Step 1 video_info.json')
    p.add_argument('--finger', type=Path, required=True, help='Step 2 fingertip.csv')
    p.add_argument('--phone', type=Path, required=True, help='Step 3 phone_corners.csv')
    p.add_argument('--out', type=Path, default=Path('results/step4'))
    p.add_argument('--show', action='store_true', help='Show two preview windows')
    p.add_argument('--canvas', type=int, default=600, help='Normalized preview size')
    p.add_argument('--margin', type=float, default=0.15)
    return p.parse_args(argv)


def read_csv_by_frame(path: Path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'frame' not in reader.fieldnames:
            raise ValueError(f"Missing 'frame' column: {path}")
        out = {}
        for r in reader:
            raw = (r.get('frame') or '').strip()
            if not raw:
                continue
            fi = int(raw)
            if fi in out:
                raise ValueError(f'Duplicate frame {fi} in {path}')
            out[fi] = r
        return out


def optional_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def get_finger(row):
    """Accept new Step 2 fingertip.csv, with fallback for earlier finger.csv."""
    if row is None:
        return None, 'missing_finger_frame', ''
    status = str(row.get('status', '')).strip().lower()
    legacy_source = str(row.get('source', '')).strip().lower()
    if status == 'lost' or legacy_source == 'lost':
        return None, 'finger_lost', status or legacy_source
    if status and status not in VALID_FINGER_STATUSES:
        return None, f'bad_finger_status:{status}', status
    # New finger-only Step 2 format; older step2 versions produced x and y.
    if ('finger_x_px' in row) or ('finger_y_px' in row):
        x, y = optional_float(row.get('finger_x_px')), optional_float(row.get('finger_y_px'))
    else:
        x, y = optional_float(row.get('x')), optional_float(row.get('y'))
    if x is None or y is None:
        return None, 'missing_fingertip', status or legacy_source
    return (x, y), '', status or legacy_source


def get_quad(row):
    if row is None:
        return None, 'missing_phone_frame'
    status = str(row.get('status', '')).strip().lower()
    if status not in VALID_PHONE_STATUSES:
        return None, 'bad_phone_status:' + (status or 'empty')
    values = [optional_float(row.get(f'{name}_{axis}')) for name in NAMES for axis in ('x', 'y')]
    if any(v is None for v in values):
        return None, 'missing_phone_corners'
    q = np.asarray(values, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return None, 'invalid_phone_geometry'
    area = abs(float(cv2.contourArea(q)))
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if area < 100 or min(sides) < 8:
      return None, 'invalid_phone_geometry'

    return q, ''


def transform_point(q, xy):
    H = cv2.getPerspectiveTransform(q.astype(np.float32), DEST)
    out = cv2.perspectiveTransform(np.asarray(xy, dtype=np.float32).reshape(1, 1, 2), H)[0, 0]
    if not np.isfinite(out).all():
        return None
    return float(out[0]), float(out[1])


def to_canvas(u, v, size, margin):
    return (round(size * (margin + u * (1 - 2 * margin))),
            round(size * (margin + v * (1 - 2 * margin))))


def draw_canvas(trail, current, size, margin):
    image = np.full((size, size, 3), 248, dtype=np.uint8)
    box = [to_canvas(u, v, size, margin) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
    cv2.polylines(image, [np.asarray(box, np.int32)], True, (75, 75, 75), 2)
    for label, coord in [('TL', (0, 0)), ('TR', (1, 0)), ('BR', (1, 1)), ('BL', (0, 1))]:
        xy = to_canvas(*coord, size, margin)
        cv2.circle(image, xy, 5, (60, 60, 60), -1)
        cv2.putText(image, label, (xy[0] + 8, xy[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1, cv2.LINE_AA)
    last = None
    for u, v, continuous in trail[-2000:]:
        now = to_canvas(u, v, size, margin)
        if last is not None and continuous:
            cv2.line(image, last, now, (48, 122, 210), 2, cv2.LINE_AA)
        last = now
    if current is not None:
        cv2.circle(image, to_canvas(*current, size, margin), 6, (20, 20, 225), -1)
    cv2.putText(image, 'Normalized phone plane (not 3x3 grid)', (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (35, 35, 35), 1, cv2.LINE_AA)
    return image


def main(argv=None):
    a = args_parser(argv)
    if a.canvas < 250 or not (0 < a.margin < .4):
        raise ValueError('Use --canvas >= 250 and 0 < --margin < 0.4')
    for path in (a.video, a.meta, a.finger, a.phone):
        if not path.is_file():
            raise FileNotFoundError(f'File not found: {path}')

    meta = json.loads(a.meta.read_text(encoding='utf-8'))
    start, end = int(meta['start_frame']), int(meta['end_frame'])
    if start > end:
        raise ValueError('Invalid Step 1 start/end range')
    fingers = read_csv_by_frame(a.finger)
    phones = read_csv_by_frame(a.phone)

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open input video: {a.video}')
    # Critical for MOV with rotation metadata: Step 2 and Step 3 use stored pixels.
    if hasattr(cv2, 'CAP_PROP_ORIENTATION_AUTO'):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = float(meta.get('fps') or cap.get(cv2.CAP_PROP_FPS) or 24)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or w <= 0 or h <= 0:
        cap.release()
        raise ValueError('Invalid video FPS or dimensions')
    if start < 0 or (total > 0 and end >= total):
        cap.release()
        raise ValueError(f'Step 1 frame range {start}..{end} does not fit video length {total}')

    warnings = []
    mw, mh = meta.get('width'), meta.get('height')
    if mw is not None and mh is not None and (int(mw), int(mh)) != (w, h):
        note = (f'Step 1 reports {mw}x{mh}, but Step 2/3/4 stored-pixel video is '
                f'{w}x{h}. Check Step 1 orientation metadata.')
        warnings.append(note)
        print('[WARNING]', note)

    # Detect clearly mismatched input coordinates before writing misleading results.
    observed_quads = []
    for row in phones.values():
        q, _ = get_quad(row)
        if q is not None:
            observed_quads.append(q)
        if len(observed_quads) >= 5:
            break
    if observed_quads:
        qxy = np.vstack(observed_quads)
        if (np.any(qxy[:, 0] < -2) or np.any(qxy[:, 1] < -2)
                or np.any(qxy[:, 0] >= w + 2) or np.any(qxy[:, 1] >= h + 2)):
            cap.release()
            raise ValueError('Step 3 phone coordinates are outside Step 4 video dimensions: '
                             'check video rotation/orientation before projecting')

    a.out.mkdir(parents=True, exist_ok=True)
    csv_out = a.out / 'screen_trajectory.csv'
    video_out = a.out / 'screen_overlay.mp4'
    normalized_out = a.out / 'normalized_trajectory.mp4'
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    writer_norm = cv2.VideoWriter(str(normalized_out), cv2.VideoWriter_fourcc(*'mp4v'),
                                  fps, (a.canvas, a.canvas))
    if not writer.isOpened() or not writer_norm.isOpened():
        cap.release(); writer.release(); writer_norm.release()
        raise RuntimeError('Cannot open output video writer')

    fieldnames = ['frame', 'time_sec', 'status', 'reason', 'finger_source', 'finger_x',
                  'finger_y', 'u', 'v', 'inside_screen', 'phone_status', 'phone_inliers',
                  'phone_inlier_ratio']
    counts = {'ok': 0, 'missing_finger': 0, 'invalid_phone': 0, 'outside_screen': 0}
    trail = []
    previous_ok = False
    rows = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        with csv_out.open('w', newline='', encoding='utf-8-sig') as outf:
            wr = csv.DictWriter(outf, fieldnames=fieldnames)
            wr.writeheader()
            for fi in range(start, end + 1):
                read_ok, frame = cap.read()
                if not read_ok:
                    warnings.append(f'Video stopped decoding at frame {fi}')
                    print(f'[WARN] Video ended early at frame {fi}')
                    break
                fr = fingers.get(fi)
                ph = phones.get(fi)
                quad, phone_reason = get_quad(ph)
                finger_xy, finger_reason, finger_source = get_finger(fr)
                status = 'ok'
                reason = ''
                pos = None
                if quad is None:
                    status, reason = 'invalid_phone', phone_reason
                    counts[status] += 1
                elif finger_xy is None:
                    status, reason = 'missing_finger', finger_reason
                    counts[status] += 1
                else:
                    pos = transform_point(quad, finger_xy)
                    if pos is None:
                        status, reason = 'invalid_phone', 'projection_failed'
                        counts[status] += 1
                    else:
                        counts['ok'] += 1
                        if not (0 <= pos[0] <= 1 and 0 <= pos[1] <= 1):
                            counts['outside_screen'] += 1
                        trail.append((pos[0], pos[1], previous_ok))
                previous_ok = status == 'ok'
                if quad is not None:
                    cv2.polylines(frame, [np.int32(np.rint(quad))], True,
                                  (0, 220, 0), 2, cv2.LINE_AA)
                if finger_xy is not None:
                    cv2.circle(frame, tuple(round(v) for v in finger_xy), 6,
                               (0, 0, 255), -1)
                msg = (f'Frame {fi} | {status}' +
                       (f' | u={pos[0]:.3f} v={pos[1]:.3f}' if pos is not None else ''))
                cv2.putText(frame, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, msg, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (255, 255, 255), 1, cv2.LINE_AA)
                canvas = draw_canvas(trail, pos, a.canvas, a.margin)
                writer.write(frame)
                writer_norm.write(canvas)
                wr.writerow({'frame': fi, 'time_sec': round(fi / fps, 5), 'status': status,
                             'reason': reason, 'finger_source': finger_source,
                             'finger_x': '' if finger_xy is None else finger_xy[0],
                             'finger_y': '' if finger_xy is None else finger_xy[1],
                             'u': '' if pos is None else round(pos[0], 6),
                             'v': '' if pos is None else round(pos[1], 6),
                             'inside_screen': '' if pos is None else int(0 <= pos[0] <= 1 and 0 <= pos[1] <= 1),
                             'phone_status': ph.get('status', '') if ph else '',
                             'phone_inliers': ph.get('inliers', '') if ph else '',
                             'phone_inlier_ratio': ph.get('inlier_ratio', '') if ph else ''})
                rows += 1
                if a.show:
                    scale = min(1., 850/w, 850/h)
                    preview = cv2.resize(frame, (round(w*scale), round(h*scale)))
                    cv2.imshow('Step4 - camera', preview)
                    cv2.imshow('Step4 - normalized', canvas)
                    if cv2.waitKey(1) & 255 in (27, ord('q')):
                        warnings.append('User stopped preview; outputs are partial')
                        print('[INFO] Preview stopped by user; outputs are partial')
                        break
    finally:
        cap.release()
        writer.release()
        writer_norm.release()
        if a.show:
            cv2.destroyAllWindows()

    summary = {
        'frames_processed': rows, 'start_frame': start, 'end_frame': end,
        'valid_projection_frames': counts['ok'],
        'missing_fingertip_frames': counts['missing_finger'],
        'invalid_phone_frames': counts['invalid_phone'],
        'projected_outside_screen_frames': counts['outside_screen'],
        'video_dimensions_stored_px': [w, h],
        'finger_csv': str(a.finger), 'phone_csv': str(a.phone),
        'corner_convention': 'TL->(0,0), TR->(1,0), BR->(1,1), BL->(0,1), no reordering',
        'warnings': warnings + [
            'This is a planar projection of visible fingertip, not the physical contact point.',
            'Phone tracking drift propagates into normalized coordinates.',
            'recovered phone poses are estimates; inspect the Step 3 phone_overlay.mp4.',
            'No Android pattern nodes are inferred in this step.']
    }
    (a.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding='utf-8')
    print(f'[DONE] Step 4 | valid {counts["ok"]}/{rows}, outside: {counts["outside_screen"]}, '
          f'missing finger: {counts["missing_finger"]}, invalid phone: {counts["invalid_phone"]}')
    for p in (csv_out, video_out, normalized_out, a.out / 'summary.json'):
        print(' ', p.resolve())



if __name__ == '__main__':
    main()
