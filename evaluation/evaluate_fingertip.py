"""UnlockHolmes Step 2 manual fingertip/contact-point evaluation.

Annotate the visible estimated screen-contact point at chosen video frames.
Compare original tracked point (raw_x/raw_y) with corrected output
(corrected_x/corrected_y, falling back to x/y when applicable).

Example (from project root):
  python evaluation/evaluate_fingertip.py --video video/v22.mp4 \
    --finger results/v22/step2/finger.csv --out results/eval/v22/step2 \
    --frames 23,30,35,43,48,53,58,63,68,75

Requirements: opencv-python, numpy, matplotlib.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--finger', type=Path, required=True, help='Step2 finger.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=str, default='', help='Comma-separated frame numbers (0-based)')
    p.add_argument('--num-frames', type=int, default=10, help='Evenly sample this many frames if --frames not specified')
    p.add_argument('--max-width', type=int, default=1200)
    p.add_argument('--max-height', type=int, default=820)
    p.add_argument('--zoom', type=float, default=4.0, help='Enlarge the fingertip crop by this factor')
    p.add_argument('--crop-radius', type=int, default=115, help='Crop radius around tracked fingertip in source pixels')
    return p.parse_args()


def float_or_none(value) -> Optional[float]:
    try:
        z = float(value)
        return z if math.isfinite(z) else None
    except (ValueError, TypeError):
        return None


def xy_from_row(row, xkey, ykey):
    x, y = float_or_none(row.get(xkey)), float_or_none(row.get(ykey))
    return (x, y) if x is not None and y is not None else None


def get_points(row):
    raw = xy_from_row(row, 'raw_x', 'raw_y')
    if raw is None:
        raw = xy_from_row(row, 'x', 'y')
    corrected = xy_from_row(row, 'corrected_x', 'corrected_y')
    # A raw_fallback isn't a calibrated correction. Do not count it as corrected.
    if row.get('correction_status', '').strip().lower() != 'corrected' and 'correction_status' in row:
        corrected = None
    return raw, corrected


def load_tracks(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames or 'frame' not in rows.fieldnames:
            raise ValueError('finger.csv must have frame column')
        data = {}
        for row in rows:
            if row.get('frame', '').strip():
                data[int(row['frame'])] = row
        return data


def annotation_gui(frame, index, raw, corrected, max_width, max_height, crop_radius=115, zoom=4.0):
    """One stable enlarged crop centered on the fingertip; click maps to original pixels."""
    h, w = frame.shape[:2]
    center = corrected if corrected is not None else raw
    if center is None:
        center = (w / 2.0, h / 2.0)

    radius = max(35, int(crop_radius))
    x0 = max(0, int(round(center[0])) - radius)
    y0 = max(0, int(round(center[1])) - radius)
    x1 = min(w, int(round(center[0])) + radius + 1)
    y1 = min(h, int(round(center[1])) + radius + 1)
    # Keep the requested crop centered as much as possible near image borders.
    desired = min(2 * radius + 1, w)
    if x1 - x0 < desired:
        if x0 == 0: x1 = min(w, desired)
        else: x0 = max(0, w - desired)
    desired = min(2 * radius + 1, h)
    if y1 - y0 < desired:
        if y0 == 0: y1 = min(h, desired)
        else: y0 = max(0, h - desired)

    crop = frame[y0:y1, x0:x1]
    top = 54
    factor = min(max(1.0, zoom), max_width / crop.shape[1], (max_height - top) / crop.shape[0])
    display_w = max(1, round(crop.shape[1] * factor))
    display_h = max(1, round(crop.shape[0] * factor))
    win = 'Step2 Eval - enlarged fingertip (single view)'
    state = {'click': None}

    def mouse(event, mx, my, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and top <= my < top + display_h and 0 <= mx < display_w:
            state['click'] = (
                min(w - 1.0, max(0.0, x0 + mx / factor)),
                min(h - 1.0, max(0.0, y0 + (my - top) / factor)),
            )

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, mouse)
    try:
        while True:
            scaled = cv2.resize(crop, (display_w, display_h), interpolation=cv2.INTER_CUBIC)
            # Small hollow rings, no labels over the fingertip.
            def mark(pt, color):
                if pt is None or not (x0 <= pt[0] < x1 and y0 <= pt[1] < y1):
                    return
                px = round((pt[0] - x0) * factor)
                py = round((pt[1] - y0) * factor)
                cv2.circle(scaled, (px, py), 3, color, 1, cv2.LINE_AA)
            mark(raw, (0, 255, 255))
            mark(corrected, (0, 0, 255))
            mark(state['click'], (0, 255, 0))
            canvas = np.zeros((display_h + top, display_w, 3), dtype=np.uint8)
            canvas[top:] = scaled
            cv2.putText(canvas, f'Frame {index} | Zoom x{factor:.1f}', (9, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'Click = contact | Enter = save | R = reset | S = skip | Q = quit',
                        (9, 43), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(35) & 0xff
            if key in (13, 10, ord('w'), ord('W')) and state['click'] is not None:
                return state['click'], False
            if key in (ord('s'), ord('S')):
                return None, False
            if key in (ord('r'), ord('R')):
                state['click'] = None
            if key in (ord('q'), ord('Q'), 27):
                return None, True
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return None, True
            except cv2.error:
                return None, True
    finally:
        cv2.destroyWindow(win)


def dist(a, b):
    return float(math.hypot(a[0]-b[0], a[1]-b[1])) if a is not None and b is not None else None


def save_plots(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid = [r for r in rows if r['manual_x'] != '']
    if not valid:
        return
    xs = [r['frame'] for r in valid]
    raw_err = [float(r['raw_error_px']) if r['raw_error_px'] != '' else np.nan for r in valid]
    cor_err = [float(r['corrected_error_px']) if r['corrected_error_px'] != '' else np.nan for r in valid]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(xs, raw_err, 'o-', label='Raw track error')
    ax.plot(xs, cor_err, 's-', label='Corrected track error')
    ax.set(xlabel='Video frame', ylabel='Distance to manually clicked contact (pixels)', title='Step 2 fingertip/contact-point evaluation')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out/'error_by_frame.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = [np.array(raw_err), np.array(cor_err)]
    means = [float(np.nanmean(x)) if np.isfinite(x).any() else 0.0 for x in groups]
    ax.bar(['Raw', 'Corrected'], means)
    for i, val in enumerate(means):
        ax.text(i, val, f'{val:.2f}px', ha='center', va='bottom')
    ax.set(ylabel='Mean error (pixels)', title='Mean contact-point localization error')
    ax.grid(axis='y', alpha=.3); fig.tight_layout()
    fig.savefig(out/'mean_error_comparison.png', dpi=170)
    plt.close(fig)


def main():
    a = parse_args()
    if not a.video.is_file():
        raise FileNotFoundError(f'Video not found: {a.video}')
    if not a.finger.is_file():
        raise FileNotFoundError(f'CSV not found: {a.finger}')
    track = load_tracks(a.finger)
    if not track:
        raise ValueError('No tracking rows found')
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot read video: {a.video}')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if a.frames.strip():
        frames = sorted(set(int(s.strip()) for s in a.frames.split(',') if s.strip()))
    else:
        available = sorted(i for i in track if 0 <= i < total)
        frames = [available[i] for i in np.linspace(0, len(available)-1, min(a.num_frames, len(available)), dtype=int)]
        frames = sorted(set(frames))
    if any(i < 0 or i >= total for i in frames):
        raise ValueError(f'Frame outside video range 0..{total-1}')
    if any(i not in track for i in frames):
        missing = [i for i in frames if i not in track]
        raise ValueError(f'Frames not in finger.csv: {missing}')
    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    annotations = {}
    cancelled = False
    try:
        for i in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, image = cap.read()
            if not ok:
                print(f'[WARN] Could not read frame {i}; skipping')
                continue
            row = track[i]
            raw, corrected = get_points(row)
            clicked, quit_now = annotation_gui(image, i, raw, corrected, a.max_width, a.max_height, a.crop_radius, a.zoom)
            if quit_now:
                cancelled = True
                break
            annotations[str(i)] = None if clicked is None else [round(clicked[0],3), round(clicked[1],3)]
            record = {
                'frame': i, 'time_sec': round(i/fps, 5) if fps > 0 else '',
                'manual_x': round(clicked[0],3) if clicked else '',
                'manual_y': round(clicked[1],3) if clicked else '',
                'raw_x': round(raw[0],3) if raw else '', 'raw_y': round(raw[1],3) if raw else '',
                'corrected_x': round(corrected[0],3) if corrected else '',
                'corrected_y': round(corrected[1],3) if corrected else '',
                'raw_error_px': round(dist(raw, clicked), 4) if raw and clicked else '',
                'corrected_error_px': round(dist(corrected, clicked), 4) if corrected and clicked else '',
                'correction_status': row.get('correction_status',''),
                'annotation_status': 'annotated' if clicked else 'skipped',
            }
            records.append(record)
            print(f"Frame {i}: {record['annotation_status']} | raw={record['raw_error_px']} | corrected={record['corrected_error_px']}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    csv_path = a.out/'fingertip_eval.csv'
    fieldnames = ['frame','time_sec','manual_x','manual_y','raw_x','raw_y','corrected_x','corrected_y',
                  'raw_error_px','corrected_error_px','correction_status','annotation_status']
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(records)
    ann_path = a.out/'manual_contact_points.json'
    ann_path.write_text(json.dumps({'source_video':str(a.video), 'frames':annotations,
                                    'note':'Estimated visible contact points are manual annotations, not exact physical ground truth.'},
                                   indent=2, ensure_ascii=False), encoding='utf-8')
    def stats(field):
        vals = [float(r[field]) for r in records if r[field] != '']
        return {'count':len(vals), 'mean_px':round(float(np.mean(vals)),4) if vals else None,
                'median_px':round(float(np.median(vals)),4) if vals else None,
                'max_px':round(float(max(vals)),4) if vals else None}
    paired = [r for r in records if r['raw_error_px'] != '' and r['corrected_error_px'] != '']
    improvement = (float(np.mean([float(r['raw_error_px'])-float(r['corrected_error_px']) for r in paired]))
                   if paired else None)
    summary = {'requested_frames':frames, 'processed_frames':len(records),
               'annotated_frames':sum(r['annotation_status']=='annotated' for r in records),
               'skipped_frames':sum(r['annotation_status']=='skipped' for r in records),
               'raw_error':stats('raw_error_px'), 'corrected_error':stats('corrected_error_px'),
               'paired_frame_count':len(paired),
               'mean_improvement_px_on_paired_frames':round(improvement,4) if improvement is not None else None,
               'cancelled_early':cancelled,
               'interpretation':'Positive improvement means corrected is closer to manually clicked contact point.',
               'limitations':'Manual screen contact point may be occluded; do not guess, skip uncertain frames.'}
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    save_plots(records, a.out)
    print('\n[DONE] Step 2 Eval')
    print('Results:', a.out.resolve())
    print('Raw mean error:', summary['raw_error']['mean_px'])
    print('Corrected mean error:', summary['corrected_error']['mean_px'])
    print('Paired mean improvement:', summary['mean_improvement_px_on_paired_frames'])


if __name__ == '__main__':
    main()
