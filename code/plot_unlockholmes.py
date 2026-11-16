"""Plot UnlockHolmes Step 2/3/4 CSV results as PNGs (no GUI required).

Example:
  python final/plot_unlockholmes.py --results results/v22
Requires: matplotlib, numpy
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows_from(path: Path):
    if not path.is_file():
        print(f'[SKIP] Missing {path}')
        return []
    with path.open('r', encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def number(row, name):
    try:
        result = float(row.get(name, ''))
        return result if np.isfinite(result) else np.nan
    except (ValueError, TypeError):
        return np.nan


def col(rows, key):
    return np.asarray([number(r, key) for r in rows], dtype=float)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print(f'[SAVED] {path}')


def step2(rows, out):
    if not rows:
        return
    rawx = col(rows, 'raw_x') if 'raw_x' in rows[0] else col(rows, 'x')
    rawy = col(rows, 'raw_y') if 'raw_y' in rows[0] else col(rows, 'y')
    fx, fy = col(rows, 'x'), col(rows, 'y')
    fig, ax = plt.subplots(figsize=(8, 6))
    if np.isfinite(rawx).any():
        ax.plot(rawx, rawy, '-', lw=1.3, color='#e3a423', alpha=.8, label='Raw fingertip')
    ax.plot(fx, fy, '-', lw=1.5, color='#cb3546', label='Corrected fingertip')
    valid = np.flatnonzero(np.isfinite(fx) & np.isfinite(fy))
    if len(valid):
        ax.scatter([fx[valid[0]]], [fy[valid[0]]], marker='o', color='green', s=65, zorder=3, label='Start')
        ax.scatter([fx[valid[-1]]], [fy[valid[-1]]], marker='x', color='black', s=75, zorder=3, label='End')
    ax.invert_yaxis()
    ax.set_aspect('equal', adjustable='datalim')
    ax.set(title='Step 2 - Fingertip trajectory (camera pixels)', xlabel='Camera X (px)', ylabel='Camera Y (px)')
    ax.grid(alpha=.2); ax.legend()
    save(fig, out, 'step2_fingertip_path.png')

    frame = col(rows, 'frame')
    displacement = np.hypot(fx - rawx, fy - rawy)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frame, displacement, color='#cb3546', lw=1.6)
    ax.set(title='Step 2 - Manual correction magnitude', xlabel='Frame', ylabel='Offset from raw (px)')
    ax.grid(alpha=.25)
    save(fig, out, 'step2_correction_offset.png')


def step3(rows, out):
    if not rows:
        return
    colors = {'TL': '#276db0', 'TR': '#e18b25', 'BR': '#39966e', 'BL': '#b35f9b'}
    frame = col(rows, 'frame')
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, color in colors.items():
        x, y = col(rows, f'{name}_x'), col(rows, f'{name}_y')
        if np.isfinite(x).any():
            ax.plot(x, y, color=color, lw=1.6, label=name)
            first = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
            if len(first):
                ax.scatter([x[first[0]]], [y[first[0]]], color=color, s=38, edgecolor='black', lw=.4)
    ax.invert_yaxis()
    ax.set_aspect('equal', adjustable='datalim')
    ax.set(title='Step 3 - Phone corner trajectories (camera pixels)', xlabel='Camera X (px)', ylabel='Camera Y (px)')
    ax.grid(alpha=.2); ax.legend()
    save(fig, out, 'step3_corner_paths.png')

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for name, color in colors.items():
        axes[0].plot(frame, col(rows, f'{name}_x'), label=name, color=color)
        axes[1].plot(frame, col(rows, f'{name}_y'), label=name, color=color)
    axes[0].set(ylabel='X (px)', title='Step 3 - Corner positions by frame')
    axes[1].set(xlabel='Frame', ylabel='Y (px)')
    for ax in axes: ax.grid(alpha=.25)
    axes[0].legend(ncol=4)
    fig.tight_layout()
    save(fig, out, 'step3_corners_over_time.png')

    if 'inlier_ratio' in rows[0]:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(frame, col(rows, 'inlier_ratio'), color='#276db0', label='RANSAC inlier ratio')
        ax.set(title='Step 3 - Tracking quality indicator (not ground-truth accuracy)', xlabel='Frame', ylabel='Inlier ratio', ylim=(-.05, 1.05))
        ax.grid(alpha=.25); ax.legend()
        save(fig, out, 'step3_tracking_quality.png')


def step4(rows, out):
    if not rows:
        return
    u, v, frame = col(rows, 'u'), col(rows, 'v'), col(rows, 'frame')
    valid = np.isfinite(u) & np.isfinite(v)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color='#777777', lw=2, label='Normalized screen boundary')
    # Use NaN gaps rather than joining across frames with missing projection.
    ax.plot(u, v, color='#286ab3', lw=1.7, label='Projected fingertip path')
    ix = np.flatnonzero(valid)
    if len(ix):
        ax.scatter([u[ix[0]]], [v[ix[0]]], color='green', s=70, zorder=3, label='Start')
        ax.scatter([u[ix[-1]]], [v[ix[-1]]], color='black', marker='x', s=75, zorder=3, label='End')
    ax.invert_yaxis()
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-.2, 1.2); ax.set_ylim(1.2, -.2)
    ax.set(title='Step 4 - Normalized screen trajectory (not 3x3 pattern)', xlabel='u (screen width)', ylabel='v (screen height)')
    ax.grid(alpha=.2); ax.legend(loc='best')
    save(fig, out, 'step4_normalized_path.png')

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(frame, u, label='u', color='#286ab3')
    ax.plot(frame, v, label='v', color='#cb3546')
    ax.axhline(0, color='gray', lw=.7, ls='--')
    ax.axhline(1, color='gray', lw=.7, ls='--')
    ax.set(title='Step 4 - Normalized coordinates over time', xlabel='Frame', ylabel='Normalized coordinate')
    ax.grid(alpha=.25); ax.legend()
    save(fig, out, 'step4_uv_over_time.png')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, required=True, help='e.g. results/v22')
    p.add_argument('--out', type=Path, default=None, help='default: RESULTS/graphs')
    a = p.parse_args()
    output = a.out or a.results / 'graphs'
    step2(rows_from(a.results / 'step2' / 'finger.csv'), output)
    step3(rows_from(a.results / 'step3' / 'phone_corners.csv'), output)
    step4(rows_from(a.results / 'step4' / 'screen_trajectory.csv'), output)
    print(f'[DONE] Graphs: {output.resolve()}')


if __name__ == '__main__':
    main()
