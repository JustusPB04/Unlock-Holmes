"""STEP 4 — 3x3 geometric grid hypotheses and trajectory matching.

Uncalibrated: preserve original 9 start-cell assumptions x 3 spacing scales.
Calibrated: use measured/saved grid geometry. No labels are consulted.
The heuristic score is NOT a calibrated probability.
"""
from __future__ import annotations
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from steps.step02_homography.homography import H_from_corners, project, select_four, read_frame

@dataclass
class Hypothesis:
    start_node: int
    center_x: float
    center_y: float
    space_x: float
    space_y: float
    pattern: list[int]
    score: float
    node_cost: float
    prior_cost: float
    shape_cost: float
    border_cost: float
    normalized_trace: np.ndarray

def grid_centers(cx, cy, sx, sy):
    return np.array([[cx + (c - 1) * sx, cy + (r - 1) * sy] for r in range(3) for c in range(3)], float)

def geometric_events(trajectory, cx, cy, sx, sy, hit_radius):
    """Simple geometric benchmark. Each cell's closest point along ONE contiguous
    trace is considered a *possible* visit; never connect across missing frames.
    """
    norm = np.column_stack([(trajectory[:, 0] - cx) / sx + 1, (trajectory[:, 1] - cy) / sy + 1])
    nodes = np.array([[i % 3, i // 3] for i in range(9)], float)
    events = []
    for i, node in enumerate(nodes):
        best_dist = math.inf
        best_time = math.inf
        for j in range(len(norm) - 1):
            a, b = (norm[j], norm[j + 1])
            vec = b - a
            denom = float(np.dot(vec, vec))
            f = float(np.clip(np.dot(node - a, vec) / denom, 0, 1)) if denom > 1e-10 else 0.0
            p = a + f * vec
            dist = float(np.linalg.norm(node - p))
            if dist < best_dist:
                best_dist, best_time = (dist, j + f)
        if len(norm) == 1:
            best_dist = float(np.linalg.norm(norm[0] - node))
            best_time = 0.0
        if best_dist <= hit_radius:
            events.append((best_time, i + 1, best_dist))
    events.sort()
    pattern = [id_ for _, id_, _ in events]
    cost = float(np.mean([ev[2] for ev in events])) if events else 2.0
    return (pattern, cost, norm)

def path_fit(norm, pattern):
    if len(norm) == 0:
        return 4.0
    if not pattern:
        return 4.0
    path = np.array([[(p - 1) % 3, (p - 1) // 3] for p in pattern], float)
    dists = []
    for q in norm:
        if len(path) == 1:
            dists.append(float(np.linalg.norm(q - path[0])))
            continue
        local = []
        for a, b in zip(path, path[1:]):
            v = b - a
            den = float(np.dot(v, v))
            t = float(np.clip(np.dot(q - a, v) / den, 0, 1)) if den > 1e-12 else 0
            local.append(float(np.linalg.norm(q - (a + t * v))))
        dists.append(min(local))
    return float(np.mean(np.clip(dists, 0, 4)))

def score_grid(traj, cx, cy, sx, sy, prior, hit_radius):
    p, node_cost, norm = geometric_events(traj, cx, cy, sx, sy, hit_radius)
    pc = ((cx - prior[0]) / 0.18) ** 2 + ((cy - prior[1]) / 0.2) ** 2 + ((sx - prior[2]) / 0.08) ** 2
    centers = grid_centers(cx, cy, sx, sy)
    excess = np.maximum(0, 0.025 - centers) + np.maximum(0, centers - 0.975)
    bc = float(excess.sum()) * 30.0
    shape = path_fit(norm, p)
    under = max(0, 4 - len(p)) * 0.8
    total = 0.5 * pc + bc + 1.4 * shape + 0.6 * node_cost + under
    return Hypothesis(p[0] if p else 0, cx, cy, sx, sy, p, total, node_cost, pc, shape, bc, norm)

def candidates(traj, prior, screen_aspect, spacing_y, hit_radius, calibrated):
    cx0, cy0, sx0 = prior
    sy0 = spacing_y if spacing_y is not None else sx0 * screen_aspect
    if calibrated:
        h = score_grid(traj, cx0, cy0, sx0, sy0, prior, hit_radius)
        h.start_node = int(np.argmin(np.linalg.norm(grid_centers(cx0, cy0, sx0, sy0) - traj[0], axis=1)) + 1)
        return [h]
    proposals = []
    for factor in (0.85, 1.0, 1.15):
        sx = sx0 * factor
        sy = sy0 * factor
        for id_ in range(1, 10):
            r = (id_ - 1) // 3
            c = (id_ - 1) % 3
            cx = traj[0, 0] - (c - 1) * sx
            cy = traj[0, 1] - (r - 1) * sy
            h = score_grid(traj, cx, cy, sx, sy, prior, hit_radius)
            h.start_node = id_
            proposals.append(h)
    return sorted(proposals, key=lambda h: h.score)

def plot_grid_overlay(out, trajectory, h, prior):
    fig, ax = plt.subplots(figsize=(6, 9))
    grid = grid_centers(h.center_x, h.center_y, h.space_x, h.space_y)
    ax.plot(trajectory[:, 0], trajectory[:, 1], '-', color='#1872b8', lw=2, alpha=0.8)
    ax.scatter(*trajectory[0], color='#1f77b4', s=75, label='First selected frame', zorder=6)
    ax.scatter(*trajectory[-1], color='#ed8936', marker='x', s=75, label='Last selected frame', zorder=6)
    for i, (x, y) in enumerate(grid, 1):
        ax.scatter(x, y, c='#009e86', s=180, alpha=0.7, zorder=4)
        ax.text(x, y, str(i), ha='center', va='center', fontsize=9, color='white', weight='bold', zorder=6)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec='#222222', lw=1.6))
    ax.set(xlim=(-0.15, 1.15), ylim=(1.15, -0.15), xlabel='normalized screen u', ylabel='normalized screen v', title=f"Candidate grid | observed dot events: {'-'.join(map(str, h.pattern)) or 'none'}")
    ax.set_aspect('auto')
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)

def plot_nine(out, trace, hypotheses):
    picked = {}
    for h in hypotheses:
        if h.start_node not in picked:
            picked[h.start_node] = h
    fig, axs = plt.subplots(3, 3, figsize=(12, 14))
    for i, ax in enumerate(axs.flat, 1):
        if i not in picked:
            ax.axis('off')
            continue
        h = picked[i]
        centers = grid_centers(h.center_x, h.center_y, h.space_x, h.space_y)
        ax.plot(trace[:, 0], trace[:, 1], lw=1.2, color='#1976d2')
        ax.scatter(centers[:, 0], centers[:, 1], s=40, color='#0d9488', alpha=0.9)
        for n, pt in enumerate(centers, 1):
            ax.text(pt[0] + 0.01, pt[1] - 0.01, str(n), fontsize=8)
        ax.scatter(*trace[0], marker='x', s=55, color='#e67e22')
        ax.set(xlim=(-0.05, 1.05), ylim=(1.05, -0.05), title=f"Start {i}: score {h.score:.2f}\n{'-'.join(map(str, h.pattern)) or 'no events'}", xlabel='u', ylabel='v')
        ax.set_aspect('auto')
        ax.grid(alpha=0.12)
    fig.suptitle('Nine start-cell HYPOTHESES — not ground truth', fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)

def read_trajectory(path:Path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Step 3 trajectory is empty')
    return np.array([[float(r['u']),float(r['v'])] for r in rows]),rows


def load_calibration(path:Path):
    with path.open(encoding='utf-8-sig') as f:raw=json.load(f)
    data={k:float(raw[k]) for k in ('center_x','center_y','spacing_x','spacing_y')}
    return data


def calibrate_from_visible_dots(video:Path, step2:Path, calibration_frame, out:Path):
    """Optional owner-operated UI calibration using four outer dot centers."""
    keyframes=json.loads((step2/'screen_motion_keyframes.json').read_text(encoding='utf-8'))['keyframes']
    t=int(calibration_frame) if calibration_frame is not None else int(sorted(map(int,keyframes))[len(keyframes)//2])
    with (step2/'screen_corners_by_frame.csv').open(newline='',encoding='utf-8-sig') as f:
        allrows={int(r['frame']):r for r in csv.DictReader(f)}
    if t not in allrows:raise ValueError('Calibration frame missing in screen-corner CSV')
    row=allrows[t]
    corners=np.array([float(row[k]) for k in ('tl_x','tl_y','tr_x','tr_y','br_x','br_y','bl_x','bl_y')]).reshape(4,2)
    with tempfile.TemporaryDirectory(prefix='cal_grid_') as tmp:
        safe=Path(tmp)/('source'+video.suffix.lower());shutil.copyfile(video,safe)
        cap=cv2.VideoCapture(str(safe))
        try:
            if not cap.isOpened():raise ValueError('Could not open video to calibrate grid')
            image=read_frame(cap,t)
            raw=select_four(image,'Select OUTER pattern dots (TL TR BR BL)')
        finally:cap.release()
    uv=project(raw,H_from_corners(corners))
    tl,tr,br,bl=uv
    cen=np.mean(uv,axis=0)
    sx=float((tr[0]+br[0]-tl[0]-bl[0])/4)
    sy=float((bl[1]+br[1]-tl[1]-tr[1])/4)
    if not .015<sx<.5 or not .008<sy<.5:raise ValueError('Invalid dot calibration: click four OUTER DOT CENTERS')
    cal={'center_x':float(cen[0]),'center_y':float(cen[1]),'spacing_x':sx,'spacing_y':sy,'calibration_frame':t}
    (out/'grid_calibration.json').write_text(json.dumps(cal,indent=2),encoding='utf-8')
    return cal


def run(step3:Path,step2:Path,out:Path,video:Path|None=None,grid_calibration:Path|None=None,
        calibrate_grid=False,calibration_frame=None,screen_aspect=.46,grid_center_x=.5,
        grid_center_y=.58,spacing_x=.27,hit_radius=.32):
    out.mkdir(parents=True,exist_ok=True)
    if screen_aspect<=0 or spacing_x<=0 or hit_radius<=0:raise ValueError('Invalid grid parameters')
    if grid_calibration and calibrate_grid:raise ValueError('Select either --calibrate-grid or --grid-calibration')
    trajectory,frames=read_trajectory(step3/'trajectory_smoothed.csv')
    st3=json.loads((step3/'trajectory_summary.json').read_text(encoding='utf-8'))
    calibration=None
    if grid_calibration:
        calibration=load_calibration(grid_calibration)
        (out/'grid_calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf-8')
    elif calibrate_grid:
        if video is None:raise ValueError('Video is required for interactive dot calibration')
        calibration=calibrate_from_visible_dots(video,step2,calibration_frame,out)
    prior=(grid_center_x,grid_center_y,spacing_x)
    if calibration:
        prior=tuple(calibration[k] for k in ('center_x','center_y','spacing_x'))
        hypotheses=candidates(trajectory,prior,screen_aspect,calibration['spacing_y'],hit_radius,True)
    else:
        hypotheses=candidates(trajectory,prior,screen_aspect,None,hit_radius,False)
    best=hypotheses[0]
    plot_grid_overlay(out/'grid_overlay.png',trajectory,best,(0,0,0,screen_aspect))
    if not calibration:
        (out/'grid_calibration.json').unlink(missing_ok=True)
        plot_nine(out/'nine_hypotheses.png',trajectory,hypotheses)
    else:
        (out/'nine_hypotheses.png').unlink(missing_ok=True)
    with (out/'grid_hypotheses.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['rank','start_node','center_x','center_y','spacing_x','spacing_y','heuristic_score','candidate_visits'])
        for k,h in enumerate(hypotheses,1):
            wr.writerow([k,h.start_node,round(h.center_x,6),round(h.center_y,6),
                         round(h.space_x,6),round(h.space_y,6),round(h.score,6),'-'.join(map(str,h.pattern))])
    warns=list(st3['warning_messages'])
    if not calibration:warns.append('Grid uncalibrated: size and center inferred using prior assumptions')
    if len(best.pattern)<4:warns.append('Tentative pattern has fewer than four distinct nodes')
    warns.append('Hovering fingertip parallax and optical-flow drift are not fixed by homography')
    summary={'selected_frames':st3['selected_frames'],'num_selected_frames':st3['num_selected_frames'],
             'grid_calibrated':bool(calibration),'grid_calibration':calibration,
             'candidate_grid':{'center':[best.center_x,best.center_y],
                               'spacing':[best.space_x,best.space_y],
                               'tentative_visit_sequence':best.pattern,'heuristic_score':best.score},
             'num_candidates':len(hypotheses),'warning_messages':warns,
             'note':'Heuristic geometric ranking on a user-controlled test video. No ground truth used for selection.'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'[STEP 4] {len(hypotheses)} grid hypotheses, leading candidate: {best.pattern}, score {best.score:.3f}')
    return summary
