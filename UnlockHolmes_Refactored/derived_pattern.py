#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruct Android-style 3x3 pattern from KLT trajectory.csv.

The tracking stage is unchanged. Defaults approximate the USER-PROVIDED
reference screenshot, NOT a universal Galaxy specification.

Usage: python derived_pattern.py outputs_klt/trajectory.csv
       python derived_pattern.py outputs_klt/trajectory.csv --screen-aspect 2.17
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_points(path):
    points = []
    frames = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                x, y = float(row['finger_x_screen_ratio']), float(row['finger_y_screen_ratio'])
                if np.isfinite(x) and np.isfinite(y):
                    points.append((x, y))
                    frames.append(int(row.get('frame', i)))
            except (ValueError, KeyError):
                pass
    return np.asarray(points, float).reshape(-1, 2), np.asarray(frames, int)


def grid_centers(width, cx, cy, aspect):
    height = width / aspect  # square in screen-width physical units
    return np.asarray([(cx + (col - 1) * width / 2,
                        cy + (row - 1) * height / 2)
                       for row in range(3) for col in range(3)], float)


def android_expand(nodes):
    result = []
    for node in nodes:
        if node in result:
            continue
        if result:
            a, b = result[-1] - 1, node - 1
            ra, ca = divmod(a, 3)
            rb, cb = divmod(b, 3)
            dr, dc = rb - ra, cb - ca
            if dr % 2 == 0 and dc % 2 == 0 and (abs(dr) == 2 or abs(dc) == 2):
                mid = ((ra + rb) // 2) * 3 + (ca + cb) // 2 + 1
                if mid not in result:
                    result.append(mid)
        result.append(node)
    return result


def turn_indices(xy, frames, window=3, angle_deg=48, min_motion=.07):
    """Local corner candidates from smoothed trajectory in physical grid units.

    A turn is accepted only if both adjacent arms move enough and the
    deflection is pronounced. Frame discontinuities cannot form turns.
    """
    n = len(xy)
    if n < 2 * window + 1:
        return []
    smooth = xy.copy()
    for i in range(1, n - 1):
        if frames[i + 1] - frames[i - 1] <= 2:
            smooth[i] = .25 * xy[i - 1] + .5 * xy[i] + .25 * xy[i + 1]
    candidates = []
    for i in range(window, n - window):
        if frames[i + window] - frames[i - window] != 2 * window:
            continue
        v1 = smooth[i] - smooth[i - window]
        v2 = smooth[i + window] - smooth[i]
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if min(l1, l2) < min_motion:
            continue
        cosine = np.clip(np.dot(v1, v2) / (l1 * l2), -1., 1.)
        angle = float(np.degrees(np.arccos(cosine)))
        if angle >= angle_deg:
            candidates.append((i, angle))
    # Keep the strongest turn in each small cluster; avoid noise duplicates.
    selected = []
    for i, angle in sorted(candidates, key=lambda t: -t[1]):
        if all(abs(i - j) > window * 2 for j, _ in selected):
            selected.append((i, angle))
    return sorted(selected)


def reconstruct(points, frames, centers, width, aspect, hit_fraction,
                turn_angle, turn_radius):
    if not len(points):
        return [], [], []
    scale = np.asarray([1., aspect])
    physical = points * scale
    physical_nodes = centers * scale
    distances = np.linalg.norm(physical[:, None, :] - physical_nodes[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    nearest_dist = distances[np.arange(len(points)), nearest]
    cell = width / 2
    hit_radius = cell * hit_fraction

    # Candidate hits in chronological order, including a start candidate.
    events = []
    if nearest_dist[0] <= cell * turn_radius:
        events.append((0, int(nearest[0]) + 1, 'start'))
    for i, d in enumerate(nearest_dist):
        if d <= hit_radius:
            events.append((i, int(nearest[i]) + 1, 'proximity'))

    turns = turn_indices(physical, frames, angle_deg=turn_angle,
                         min_motion=cell * .25)
    for i, angle in turns:
        if nearest_dist[i] <= cell * turn_radius:
            events.append((i, int(nearest[i]) + 1, 'turn'))

    # Remove repeated hits, but preserve chronological order and avoid
    # adding nodes solely from small jitter around an already visited node.
    events.sort(key=lambda e: (e[0], 0 if e[2] == 'turn' else 1))
    raw = []
    accepted = []
    for i, node, source in events:
        if node in raw:
            continue
        if raw and i - accepted[-1][0] < 2:
            continue
        raw.append(node)
        accepted.append((i, node, source))
    return android_expand(raw), raw, accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', help='Existing KLT trajectory.csv')
    ap.add_argument('--grid-width', type=float, default=.518,
                    help='1-to-3 node distance / screen width; screenshot estimate')
    ap.add_argument('--grid-center-x', type=float, default=.5)
    ap.add_argument('--grid-center-y', type=float, default=.623)
    ap.add_argument('--screen-aspect', type=float, default=2.22,
                    help='screen height / width; 1.53 matches reference IMAGE, not necessarily Galaxy')
    ap.add_argument('--hit-fraction', type=float, default=.62,
                    help='proximity radius / adjacent-node distance')
    ap.add_argument('--turn-angle', type=float, default=48.,
                    help='minimum direction change in degrees')
    ap.add_argument('--turn-radius', type=float, default=.95,
                    help='maximum turn-to-node distance / adjacent-node distance')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    if not (0 < args.grid_width <= 1 and args.screen_aspect > 0 and
            0 <= args.grid_center_x <= 1 and 0 <= args.grid_center_y <= 1 and
            0 < args.hit_fraction <= 1 and 0 < args.turn_radius <= 2 and
            0 < args.turn_angle <= 180):
        ap.error('Invalid grid geometry or detection thresholds')

    points, frames = read_points(args.csv)
    if not len(points):
        raise SystemExit('No valid trajectory points found')
    centers = grid_centers(args.grid_width, args.grid_center_x,
                           args.grid_center_y, args.screen_aspect)
    predicted, raw, events = reconstruct(
        points, frames, centers, args.grid_width, args.screen_aspect,
        args.hit_fraction, args.turn_angle, args.turn_radius)
    output = Path(args.output) if args.output else Path(args.csv).parent
    output.mkdir(parents=True, exist_ok=True)
    result = {
        'predicted_pattern': predicted, 'raw_detected_nodes': raw,
        'node_events': [{'frame': int(frames[i]), 'node': node, 'method': method}
                        for i, node, method in events],
        'grid_width_ratio': args.grid_width,
        'grid_center': [args.grid_center_x, args.grid_center_y],
        'screen_aspect': args.screen_aspect,
        'hit_fraction': args.hit_fraction,
        'turn_angle': args.turn_angle, 'turn_radius': args.turn_radius,
        'trajectory_points': len(points),
        'note': 'Grid defaults estimated from reference screenshot, not verified Galaxy measurements.'
    }
    (output / 'pattern.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

    fig, ax = plt.subplots(figsize=(5, 7))
    ax.plot(points[:, 0], points[:, 1], '-', color='tab:blue', lw=1.5,
            alpha=.8, label='Observed fingertip path')
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='black'))
    for idx, (x, y) in enumerate(centers, 1):
        ax.scatter(x, y, s=210, facecolors='white', edgecolors='black', zorder=4)
        ax.text(x, y, str(idx), ha='center', va='center', zorder=5)
    if predicted:
        path = centers[np.asarray(predicted) - 1]
        ax.plot(path[:, 0], path[:, 1], '-o', color='tab:red', lw=2,
                ms=5, label='Estimated pattern')
        ax.scatter(path[0, 0], path[0, 1], s=100, color='green', zorder=6)
    for i, node, method in events:
        if method == 'turn':
            ax.scatter(points[i, 0], points[i, 1], marker='x', color='purple',
                       s=45, zorder=7)
    ax.set(xlim=(-.08, 1.08), ylim=(1.08, -.08),
           xlabel='Screen width ratio', ylabel='Screen height ratio',
           title='Estimated 3x3 pattern: ' + '-'.join(map(str, predicted)))
    ax.set_aspect(1 / args.screen_aspect)
    ax.grid(alpha=.2)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(output / 'pattern.png', dpi=170)
    plt.close(fig)
    print('Estimated pattern:', ' -> '.join(map(str, predicted)) or '(none)')
    print('Saved:', output / 'pattern.png', 'and', output / 'pattern.json')


if __name__ == '__main__':
    main()
