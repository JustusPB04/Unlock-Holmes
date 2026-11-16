"""UnlockHolmes Step 4 evaluation: isolate Step 2 vs Step 3 effects.

Compare normalized screen coordinates for the same manually annotated frames:
 A = raw fingertip + tracked phone corners
 B = corrected fingertip + tracked phone corners (current pipeline)
 C = corrected fingertip + manually annotated phone corners
 D = manually annotated contact point + manually annotated corners (reference)

The manual annotations are approximate, not laboratory ground truth.
Run from project root. Requires numpy, opencv-python, matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

LABELS = ('TL', 'TR', 'BR', 'BL')
DEST = np.float32([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
VALID_STATUSES = {'anchor', 'tracked', 'ok', 'recovered'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--finger', type=Path, required=True, help='results/v22/step2/finger.csv')
    p.add_argument('--phone', type=Path, required=True, help='results/v22/step3/phone_corners.csv')
    p.add_argument('--finger-manual', type=Path, required=True, help='results/eval/v22/step2/manual_contact_points.json')
    p.add_argument('--phone-manual', type=Path, required=True, help='results/eval/v22/step3/manual_corners.json')
    p.add_argument('--out', type=Path, required=True, help='results/eval/v22/step4')
    return p.parse_args()


def value(s):
    try:
        n = float(s)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def coord(row, x, y):
    if not row:
        return None
    xx, yy = value(row.get(x)), value(row.get(y))
    return (xx, yy) if xx is not None and yy is not None else None


def read_frame_csv(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if 'frame' not in (reader.fieldnames or []):
            raise ValueError(f'Missing frame column: {path}')
        return {int(r['frame']): r for r in reader if str(r.get('frame', '')).strip()}


def load_finger_manual(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    frame_values = data.get('frames', data)
    result = {}
    for k, pt in frame_values.items():
        if not str(k).isdigit() or pt is None:
            continue
        if isinstance(pt, dict):
            pt = [pt.get('x'), pt.get('y')]
        if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(value(v) is not None for v in pt):
            result[int(k)] = (float(pt[0]), float(pt[1]))
    return result


def load_phone_manual(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    frame_values = data.get('frames', data)
    result = {}
    for k, frame in frame_values.items():
        if not str(k).isdigit() or frame is None:
            continue
        if isinstance(frame, dict):
            try:
                frame = [frame[label] for label in LABELS]
            except KeyError:
                continue
        try:
            q = np.asarray(frame, np.float32).reshape(4, 2)
        except (ValueError, TypeError):
            continue
        if valid_quad(q):
            result[int(k)] = q
    return result


def valid_quad(q):
    if q is None or q.shape != (4, 2) or not np.isfinite(q).all():
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if abs(cv2.contourArea(q)) < 100:
        return False
    if np.min(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)) < 8:
        return False
    return True


def phone_quad(row):
    if not row or str(row.get('status', '')).strip().lower() not in VALID_STATUSES:
        return None
    xy = [value(row.get(f'{name}_{axis}')) for name in LABELS for axis in ('x', 'y')]
    if any(v is None for v in xy):
        return None
    q = np.asarray(xy, np.float32).reshape(4, 2)
    return q if valid_quad(q) else None


def project(pt, quad):
    if pt is None or quad is None:
        return None
    try:
        H = cv2.getPerspectiveTransform(quad, DEST)
        out = cv2.perspectiveTransform(np.array([[pt]], np.float32), H)[0, 0]
    except cv2.error:
        return None
    return tuple(float(x) for x in out) if np.isfinite(out).all() else None


def dist(a, b):
    return float(math.dist(a, b)) if a is not None and b is not None else None


def summary_stats(items):
    vals = [float(v) for v in items if v is not None and math.isfinite(float(v))]
    if not vals:
        return {'count': 0, 'mean': None, 'median': None, 'max': None}
    return {'count': len(vals), 'mean': round(float(np.mean(vals)), 6),
            'median': round(float(np.median(vals)), 6), 'max': round(max(vals), 6)}


def plots(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'A': '#d97706', 'B': '#2563eb', 'C': '#16a34a', 'D': '#111827'}
    fig, ax = plt.subplots(figsize=(10, 5))
    for case in ('A', 'B', 'C'):
        xs, ys = [], []
        for r in rows:
            error = r.get(f'{case}_error_to_D')
            if error is not None:
                xs.append(r['frame']); ys.append(error)
        if xs:
            ax.plot(xs, ys, 'o-', color=colors[case], label=f'{case} vs D')
    ax.set(title='Normalized coordinate error relative to manual reference D',
           xlabel='Frame', ylabel='Euclidean distance in normalized coordinates')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out/'error_comparison.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    for case in ('A', 'B', 'C', 'D'):
        observed = [(r['frame'], r[f'{case}_u'], r[f'{case}_v']) for r in rows
                    if r[f'{case}_u'] is not None and r[f'{case}_v'] is not None]
        if not observed:
            continue
        observed.sort(key=lambda x: x[0])
        xs = [p[1] for p in observed]; ys = [p[2] for p in observed]
        ax.plot(xs, ys, 'o--', lw=1.4, ms=4, color=colors[case], label=case)
        ax.annotate(f'{case} start', (xs[0], ys[0]), fontsize=7, color=colors[case], xytext=(4, 5), textcoords='offset points')
    ax.set(xlabel='u (left to right)', ylabel='v (top to bottom)',
           title='Sampled normalized fingertip trajectories (annotated frames only)')
    ax.set_aspect('equal', adjustable='box'); ax.invert_yaxis()
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out/'trajectory_comparison.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label in [('A_B', 'Step2 correction: A -> B'), ('B_C', 'Step3 annotation: B -> C'),
                       ('C_D', 'Residual Step2: C -> D')]:
        x = [r['frame'] for r in rows if r[key] is not None]
        y = [r[key] for r in rows if r[key] is not None]
        if x:
            ax.plot(x, y, 'o-', label=label)
    ax.set(xlabel='Frame', ylabel='Normalized displacement', title='Effect sizes by correction stage')
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out/'stage_effects.png', dpi=170)
    plt.close(fig)


def main():
    a = parse_args()
    for file in (a.finger, a.phone, a.finger_manual, a.phone_manual):
        if not file.is_file():
            raise FileNotFoundError(f'Missing input: {file}')
    fingers = read_frame_csv(a.finger)
    phones = read_frame_csv(a.phone)
    manual_fingers = load_finger_manual(a.finger_manual)
    manual_phones = load_phone_manual(a.phone_manual)
    common = sorted(set(fingers) & set(phones) & set(manual_fingers) & set(manual_phones))
    if not common:
        raise ValueError('No frames have all four inputs. Check eval JSON frame numbers and paths.')
    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    for frame in common:
        finger_row = fingers[frame]
        raw = coord(finger_row, 'raw_x', 'raw_y')
        corrected = coord(finger_row, 'corrected_x', 'corrected_y')
        if str(finger_row.get('correction_status', '')).strip().lower() != 'corrected':
            corrected = None  # Do not count fallback as correction.
        qa = phone_quad(phones[frame])
        qm = manual_phones[frame]
        projected = {
            'A': project(raw, qa),
            'B': project(corrected, qa),
            'C': project(corrected, qm),
            'D': project(manual_fingers[frame], qm),
        }
        row = {'frame': frame, 'time_sec': value(finger_row.get('time_sec')),
               'phone_status': phones[frame].get('status', ''),
               'correction_status': finger_row.get('correction_status', '')}
        for case, uv in projected.items():
            row[f'{case}_u'] = uv[0] if uv else None
            row[f'{case}_v'] = uv[1] if uv else None
        for case in ('A', 'B', 'C'):
            row[f'{case}_error_to_D'] = dist(projected[case], projected['D'])
        row['A_B'] = dist(projected['A'], projected['B'])
        row['B_C'] = dist(projected['B'], projected['C'])
        row['C_D'] = dist(projected['C'], projected['D'])
        records.append(row)

    fields = (['frame', 'time_sec', 'phone_status', 'correction_status'] +
              [f'{case}_{axis}' for case in ('A', 'B', 'C', 'D') for axis in ('u', 'v')] +
              [f'{case}_error_to_D' for case in ('A', 'B', 'C')] + ['A_B', 'B_C', 'C_D'])
    with (a.out/'homography_eval.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else ('' if v is None else v))
                             for k, v in rec.items()})

    # Compare A/B/C on EXACTLY the same complete frames to avoid sampling bias.
    paired = [r for r in records if all(r[f'{case}_error_to_D'] is not None for case in ('A', 'B', 'C'))]
    report = {
        'common_annotated_frames': common,
        'frame_count': len(records),
        'complete_paired_frames': len(paired),
        'cases': {
            'A': 'Raw Step2 + automatic Step3',
            'B': 'Corrected Step2 + automatic Step3 (current pipeline)',
            'C': 'Corrected Step2 + manual Step3',
            'D': 'Manual contact point + manual Step3 (approximate reference)',
        },
        'error_to_D_normalized': {case: summary_stats([r[f'{case}_error_to_D'] for r in paired])
                                   for case in ('A', 'B', 'C')},
        'stage_change_magnitude_normalized': {
            'A_to_B': summary_stats([r['A_B'] for r in paired]),
            'B_to_C': summary_stats([r['B_C'] for r in paired]),
            'C_to_D': summary_stats([r['C_D'] for r in paired]),
        },
        'mean_error_change_A_to_B': (round(float(np.mean([r['A_error_to_D']-r['B_error_to_D'] for r in paired])), 6) if paired else None),
        'mean_error_change_B_to_C': (round(float(np.mean([r['B_error_to_D']-r['C_error_to_D'] for r in paired])), 6) if paired else None),
        'note': ('Positive mean_error_change means the later case was closer to D. '
                 'The stage_change_magnitude is a displacement, not necessarily an accuracy gain. '
                 'Manual annotations are approximate. This measures only sampled frames, not full-pattern correctness.'),
    }
    (a.out/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    plots(records, a.out)
    print('[DONE] Step 4 Homography Eval')
    print('Results:', a.out.resolve())
    print('Paired frames:', len(paired), '/', len(common))
    for case in ('A','B','C'):
        print(f'  {case} mean error vs D:', report['error_to_D_normalized'][case]['mean'])
    print('  A->B mean accuracy gain:', report['mean_error_change_A_to_B'])
    print('  B->C mean accuracy gain:', report['mean_error_change_B_to_C'])


if __name__ == '__main__':
    main()
