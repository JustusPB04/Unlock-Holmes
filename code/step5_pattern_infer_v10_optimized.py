"""UnlockHolmes Step 5 V10 optimized: candidate-pattern enumeration + shape-invariant (Procrustes) matching.

WHY THIS REWRITE EXISTS
------------------------
v6 searched over absolute grid position/scale (cx,cy,sx,sy) first, then snapped
individual RDP turning points onto that guessed grid and scored with one-directional,
per-point distances. That made the result highly sensitive to small position/scale
errors in the guessed grid, and let a correct *overall shape* still lose to an
incorrect candidate that happened to sit closer to its (also-guessed) grid.

v7 inverts the pipeline:
    1. Enumerate every Android-skip-rule-valid dot sequence (length 4..9) directly —
       no grid position guess needed, because the canonical 3x3 layout is fixed and
       unit-scaled; only candidate *shapes* vary.
    2. Compare each candidate's ideal path shape to the observed RDP skeleton using a
       translation + uniform-scale + rotation (similarity / Procrustes) fit. This is
       exactly invariant to where on the screen the pattern was drawn and at what
       scale the camera saw it, and the residual is a single holistic, bidirectional
       (least-squares) shape-distance rather than a one-directional point/segment
       distance.
    3. Prune the ~389k candidate universe up front using a *topological* invariant
       (turn count), which similarity transforms cannot change, before doing any
       per-candidate fitting.
    4. Keep every distinct top-scoring candidate (not just the best one), each with
       its own fitted scale/rotation/center, so disagreement between close
       candidates is visible instead of hidden.

This still does NOT verify the unlock credential; `pattern_result.json` and the
plots remain explicitly hypotheses, and `evaluation.json` is only produced when a
`--ground-truth` is supplied for the person's own recorded video.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import pickle
import os
import tempfile
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Canonical grid (unit spacing, centered at origin). Node numbering: 1..9,
# row-major, matching r,c = divmod(n-1, 3) as in the original script.
# --------------------------------------------------------------------------- #
CANON = np.array([[(c - 1), (r - 1)] for r in range(3) for c in range(3)], float)


@dataclass
class Candidate:
    sequence: tuple
    turns: int
    residual: float
    scale: float
    theta_deg: float
    center: tuple
    reject_reason: str = ""


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input', type=Path, required=True, help='Step 4 screen_trajectory.csv')
    p.add_argument('--out', type=Path, default=Path('results/step5'))
    p.add_argument('--smooth', type=int, default=3, help='Odd median filter window, 1 disables')
    p.add_argument('--max-gap', type=int, default=2, help='Frames allowed missing inside a continuous run')
    p.add_argument('--bridge-gap', type=int, default=2, help='Interpolate up to this many missing samples')
    p.add_argument('--rdp-epsilon', type=float, default=0.022, help='RDP tolerance in normalized (u,v) space')
    p.add_argument('--turn-min-angle', type=float, default=23.0, help='Min direction change (deg) to count as a turn')
    p.add_argument('--turn-min-length', type=float, default=0.025, help='Min neighboring-segment length for a turn')
    p.add_argument('--aspect', type=float, default=1.0,
                   help='v is divided by this before RDP distance AND before shape fitting, to absorb a known, '
                        'fixed camera-perspective compression along one screen axis. Leave at 1.0 for a roughly '
                        'top-down camera.')
    p.add_argument('--turn-tolerance', type=int, default=2,
                   help='A candidate is only fitted if |its turn count - observed turn count| is within this; '
                        'widen if no good candidates are found')
    p.add_argument('--allow-rotation', action='store_true',
                   help='Fit rotation + scale instead of scale-only. Leave OFF (default) when Step 4 already '
                        'rectifies screen rotation — allowing a free rotation here reintroduces false matches '
                        'between genuinely different patterns that only look alike once rotated.')
    p.add_argument('--max-rotation-deg', type=float, default=40.0,
                   help='Only used with --allow-rotation: reject fits implying more rotation than this')
    p.add_argument('--k-resample', type=int, default=24,
                   help='Points used to arc-length-resample both curves before Procrustes fitting')
    p.add_argument('--top-k', type=int, default=8, help='Distinct candidates to keep/report')
    p.add_argument('--ground-truth', default=None, help='Pattern of your own video, e.g. 1-2-5-8')
    p.add_argument('--pattern-cache', type=Path, default=Path('.step5_pattern_cache.pkl'),
                   help='Cache file for the enumerated candidate universe (shared across runs)')
    p.add_argument('--batch-size', type=int, default=4096, help='Maximum candidates processed in each batch')
    p.add_argument('--legacy-ranking', action='store_true', help='Use original scalar ranking for comparison')
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Step 4 trajectory loading (unchanged logic from v6 — still needed to keep
# diagnostics about missing/invalid/interpolated frames and disconnected runs)
# --------------------------------------------------------------------------- #
def load_trajectory(path, smooth, max_gap, bridge_gap=2):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'frame', 'u', 'v', 'status'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected Step 4 CSV columns: frame,status,u,v')
        rows = []
        for r in reader:
            try:
                frame = int(r['frame'])
                status = str(r['status']).strip().lower()
                u = float(r['u']) if status == 'ok' else None
                v = float(r['v']) if status == 'ok' else None
                if u is not None and (not np.isfinite(u) or not np.isfinite(v) or not 0 <= u <= 1 or not 0 <= v <= 1):
                    u = v = None
                    reason = 'outside_screen_or_nonfinite'
                else:
                    reason = status if status != 'ok' else ''
            except (ValueError, TypeError):
                continue
            rows.append({'frame': frame, 'u': u, 'v': v, 'reason': reason})
    rows.sort(key=lambda r: r['frame'])
    if not rows:
        raise ValueError('Empty Step 4 trajectory')
    if len({r['frame'] for r in rows}) != len(rows):
        raise ValueError('Duplicate frame indices')
    diagnostics = []
    for r in rows:
        if r['u'] is None:
            diagnostics.append({'frame': r['frame'], 'reason': r['reason'] or 'invalid'})
    lookup = {r['frame']: r for r in rows}
    expanded = []
    for idx in range(rows[0]['frame'], rows[-1]['frame'] + 1):
        expanded.append(dict(lookup.get(idx, {'frame': idx, 'u': None, 'v': None, 'reason': 'missing_row'})))
    for r in expanded:
        if r['u'] is None and r['reason'] == 'missing_row':
            diagnostics.append({'frame': r['frame'], 'reason': 'missing_row'})
    i = 0
    bridges = []
    while i < len(expanded):
        if expanded[i]['u'] is not None:
            i += 1
            continue
        j = i
        while j < len(expanded) and expanded[j]['u'] is None:
            j += 1
        if i > 0 and j < len(expanded) and (j - i) <= bridge_gap:
            before = expanded[i - 1]
            after = expanded[j]
            for k in range(i, j):
                t = (expanded[k]['frame'] - before['frame']) / (after['frame'] - before['frame'])
                expanded[k]['u'] = before['u'] * (1 - t) + after['u'] * t
                expanded[k]['v'] = before['v'] * (1 - t) + after['v'] * t
                expanded[k]['interpolated'] = True
                bridges.append(expanded[k]['frame'])
        i = j
    groups, group = [], []
    for r in expanded:
        if r['u'] is None:
            if group:
                groups.append(group)
                group = []
        else:
            if group and r['frame'] - group[-1]['frame'] > max_gap + 1:
                groups.append(group)
                group = []
            group.append(r)
    if group:
        groups.append(group)
    runs = []
    for group in groups:
        xy = np.array([[r['u'], r['v']] for r in group], float)
        if smooth > 1:
            xy = np.array([np.median(xy[max(0, i - smooth // 2):min(len(xy), i + smooth // 2 + 1)], axis=0)
                            for i in range(len(xy))])
        runs.append((np.array([r['frame'] for r in group]), xy))
    if not runs:
        raise ValueError('No valid inside-screen coordinates; inspect Step 4 before running Step 5')
    return rows, runs, {
        'invalid_samples': sorted(diagnostics, key=lambda d: d['frame']),
        'interpolated_frames': bridges,
        'run_frame_ranges': [[int(t[0]), int(t[-1])] for t, _ in runs],
        'first_observed_frame': int(runs[0][0][0]),
        'last_observed_frame': int(runs[-1][0][-1]),
    }


def smooth_skeleton(runs, epsilon, aspect, min_angle, min_length):
    """RDP per contiguous run. Never connects across tracking gaps."""
    results = []
    for times, xy in runs:
        if len(xy) == 1:
            idx = [0]
        else:
            work = xy.copy()
            work[:, 1] /= aspect
            keep = {0, len(work) - 1}
            stack = [(0, len(work) - 1)]
            while stack:
                a, b = stack.pop()
                if b - a <= 1:
                    continue
                delta = work[b] - work[a]
                den = float(delta @ delta)
                mids = work[a + 1:b]
                t = np.clip((mids - work[a]) @ delta / den, 0, 1) if den > 1e-12 else np.zeros(len(mids))
                closest = work[a] + t[:, None] * delta
                distances = np.linalg.norm(mids - closest, axis=1)
                k = int(np.argmax(distances))
                if distances[k] > epsilon:
                    mid = a + 1 + k
                    keep.add(mid)
                    stack.extend([(a, mid), (mid, b)])
            idx = sorted(keep)
            changed = True
            while changed and len(idx) > 2:
                changed = False
                for j in range(1, len(idx) - 1):
                    pa, pb, pc = work[idx[j - 1]], work[idx[j]], work[idx[j + 1]]
                    aa = pb - pa
                    bb = pc - pb
                    na = float(np.linalg.norm(aa))
                    nb = float(np.linalg.norm(bb))
                    cosine = float(np.clip((aa @ bb) / (na * nb), -1, 1)) if na > 1e-10 and nb > 1e-10 else 1
                    angle = math.degrees(math.acos(cosine))
                    if angle < min_angle or min(na, nb) < min_length:
                        idx.pop(j)
                        changed = True
                        break
        results.append((times[idx], xy[idx], idx))
    return results


# --------------------------------------------------------------------------- #
# Candidate pattern universe: every Android-skip-rule-valid dot sequence.
# Enumerated directly (no post-hoc intermediate-node guessing needed — a
# generated sequence is already skip-rule complete by construction).
# --------------------------------------------------------------------------- #
def intermediates(a, b):
    ra, ca = divmod(a - 1, 3)
    rb, cb = divmod(b - 1, 3)
    dr, dc = rb - ra, cb - ca
    steps = math.gcd(abs(dr), abs(dc))
    return [(ra + k * dr // steps) * 3 + (ca + k * dc // steps) + 1 for k in range(1, steps)] if steps > 1 else []


def enumerate_patterns(min_len=4, max_len=9, cache_path: Path | None = None):
    if cache_path is not None and cache_path.is_file():
        try:
            with cache_path.open('rb') as f:
                cached = pickle.load(f)
            if cached.get('min_len') == min_len and cached.get('max_len') == max_len:
                return cached['patterns']
        except Exception:
            pass
    block = {(a, b): intermediates(a, b) for a in range(1, 10) for b in range(1, 10) if a != b}
    results = []

    def dfs(path, visited):
        if len(path) >= min_len:
            results.append(tuple(path))
        if len(path) == max_len:
            return
        last = path[-1]
        for nxt in range(1, 10):
            if nxt in visited:
                continue
            if all(m in visited for m in block[(last, nxt)]):
                visited.add(nxt)
                path.append(nxt)
                dfs(path, visited)
                path.pop()
                visited.discard(nxt)

    for start in range(1, 10):
        dfs([start], {start})
    if cache_path is not None:
        try:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=cache_path.parent, prefix=cache_path.name+'.',
                                                 delete=False) as f:
                    tmp_path = Path(f.name)
                    pickle.dump({'min_len': min_len, 'max_len': max_len, 'patterns': results}, f)
                os.replace(tmp_path, cache_path)
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
    return results


def pattern_shape_points(seq):
    """Node-chain coordinates with exactly-collinear interior points collapsed.
    Collapsing doesn't change arc length (points lie exactly on the segment),
    so it only affects turn counting, not later resampling.
    """
    pts = [CANON[n - 1] for n in seq]
    simplified = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = simplified[-1], pts[i], pts[i + 1]
        d1, d2 = b - a, c - b
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) > 1e-9:
            simplified.append(b)
    simplified.append(pts[-1])
    return np.array(simplified)


# --------------------------------------------------------------------------- #
# Shape comparison: arc-length resampling + Umeyama similarity (Procrustes) fit
# --------------------------------------------------------------------------- #
def resample_polyline(pts, k):
    pts = np.asarray(pts, float)
    if len(pts) == 1:
        return np.repeat(pts, k, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-12:
        return np.repeat(pts[:1], k, axis=0)
    targets = np.linspace(0, total, k)
    out = np.empty((k, 2))
    for i, s in enumerate(targets):
        j = int(np.searchsorted(cum, s, side='right') - 1)
        j = min(max(j, 0), len(pts) - 2)
        denom = seg[j] if seg[j] > 1e-12 else 1.0
        t = (s - cum[j]) / denom
        out[i] = pts[j] * (1 - t) + pts[j + 1] * t
    return out


def umeyama(src, dst):
    """Least-squares similarity transform (rotation + uniform scale, no reflection)
    mapping src -> dst. Only used when --allow-rotation is passed."""
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc ** 2).sum() / n
    if var_s < 1e-12:
        return None
    cov = (dc.T @ sc) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.eye(2)
    D[-1, -1] = d
    R = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / var_s)
    if scale <= 0:
        return None
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def fit_no_rotation(src, dst):
    """Least-squares translation + uniform scale only (R fixed to identity).
    Default fit: use this when screen rotation is already corrected upstream
    (e.g. Step 4), so the candidate's canonical grid orientation should already
    match the observed screen frame. This removes the rotation-ambiguity
    failure mode where two genuinely different patterns look identical once a
    free rotation is allowed to align them.
    """
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    denom = float((sc ** 2).sum())
    if denom < 1e-12:
        return None
    scale = float((sc * dc).sum() / denom)
    if scale <= 0:
        return None
    t = mu_d - scale * mu_s
    return scale, np.eye(2), t


def procrustes_residual(src, dst, allow_rotation):
    fit = umeyama(src, dst) if allow_rotation else fit_no_rotation(src, dst)
    if fit is None:
        return float('inf'), None
    scale, R, t = fit
    fitted = (scale * (R @ src.T)).T + t
    resid = np.linalg.norm(fitted - dst, axis=1)
    dst_scale = math.sqrt(((dst - dst.mean(0)) ** 2).sum() / len(dst))
    norm_resid = float(np.mean(resid)) / (dst_scale + 1e-9)
    return norm_resid, (scale, R, t)


def rank_candidates(obs_simplified, patterns, k_resample, turn_tolerance, max_rotation_deg, allow_rotation):
    obs_turns = max(0, len(obs_simplified) - 2)
    obs_resampled = resample_polyline(obs_simplified, k_resample)
    out = []
    for seq in patterns:
        poly = pattern_shape_points(seq)
        turns = max(0, len(poly) - 2)
        if abs(turns - obs_turns) > turn_tolerance:
            continue
        cand_resampled = resample_polyline(poly, k_resample)
        resid, fit = procrustes_residual(cand_resampled, obs_resampled, allow_rotation)
        if fit is None:
            continue
        scale, R, t = fit
        theta = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if allow_rotation and abs(theta) > max_rotation_deg:
            continue
        out.append(Candidate(sequence=seq, turns=turns, residual=resid, scale=scale,
                              theta_deg=theta, center=tuple(t.tolist())))
    out.sort(key=lambda c: c.residual)
    return out, obs_turns


# Fast path: retain the original score and exact scalar fitting for finalists.
# Candidate geometry is computed with integer coordinates, then many candidates
# are resampled and scored together in bounded NumPy batches.
_GRID_INT = tuple((int(x), int(y)) for x, y in CANON)

def _shape_int(seq):
    pts = [_GRID_INT[n - 1] for n in seq]
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        ax, ay = keep[-1]
        bx, by = pts[i]
        cx, cy = pts[i + 1]
        if (bx - ax) * (cy - by) != (by - ay) * (cx - bx):
            keep.append(pts[i])
    keep.append(pts[-1])
    return keep

def _resample_batch(shapes, k):
    pts = np.asarray(shapes, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=1), axis=2)
    cum = np.concatenate((np.zeros((len(pts), 1)), np.cumsum(seg, axis=1)), axis=1)
    targets = cum[:, -1, None] * np.linspace(0.0, 1.0, k)[None, :]
    idx = np.sum(cum[:, None, :] <= targets[:, :, None], axis=2) - 1
    idx = np.clip(idx, 0, pts.shape[1] - 2)
    rows = np.arange(len(pts))[:, None]
    denom = seg[rows, idx]
    denom = np.where(denom > 1e-12, denom, 1.0)
    t = ((targets - cum[rows, idx]) / denom)[:, :, None]
    return pts[rows, idx] * (1.0 - t) + pts[rows, idx + 1] * t

def rank_candidates_fast(obs_simplified, patterns, k_resample, turn_tolerance,
                         max_rotation_deg, allow_rotation, top_k=8, batch_size=4096):
    """Same candidate universe and scoring; retain only top-k (plus tie guard).
    Rotation mode falls back to the original scalar implementation.
    """
    if allow_rotation:
        full, turns = rank_candidates(obs_simplified, patterns, k_resample,
                                       turn_tolerance, max_rotation_deg, allow_rotation)
        return full[:top_k], turns, len(full)
    obs_turns = max(0, len(obs_simplified) - 2)
    dst = resample_polyline(obs_simplified, k_resample)
    dc = dst - dst.mean(0)
    dst_scale = math.sqrt(float((dc ** 2).sum()) / len(dst))
    finalists = []
    count = 0
    for base in range(0, len(patterns), batch_size):
        buckets = {}
        for offset, seq in enumerate(patterns[base:base+batch_size]):
            poly = _shape_int(seq)
            turns = len(poly) - 2
            if abs(turns - obs_turns) <= turn_tolerance:
                buckets.setdefault(len(poly), []).append((base+offset, seq, poly))
        for length, group in buckets.items():
            src = _resample_batch([x[2] for x in group], k_resample)
            sc = src - src.mean(axis=1, keepdims=True)
            denom = (sc ** 2).sum(axis=(1, 2))
            scale = np.divide((sc * dc).sum(axis=(1, 2)), denom,
                              out=np.zeros_like(denom), where=denom >= 1e-12)
            valid = np.flatnonzero(scale > 0)
            count += len(valid)
            if not len(valid):
                continue
            fit_centered = sc[valid] * scale[valid, None, None]
            scores = np.linalg.norm(fit_centered - dc, axis=2).mean(axis=1) / (dst_scale + 1e-9)
            # Keep every near-tie at the top-k boundary, then recompute with the
            # original scalar routines to preserve the legacy ranking of ties.
            cutoff = np.partition(scores, min(top_k, len(scores))-1)[min(top_k, len(scores))-1]
            near = valid[np.flatnonzero(scores <= cutoff + 1e-9)]
            for i in near:
                order, seq, _ = group[int(i)]
                poly = pattern_shape_points(seq)
                cand_src = resample_polyline(poly, k_resample)
                resid, fit = procrustes_residual(cand_src, dst, False)
                if fit is not None:
                    s, _, t = fit
                    finalists.append((resid, order, Candidate(seq, length-2, resid, s, 0.0,
                                                              tuple(t.tolist()))))
        finalists.sort(key=lambda x: (x[0], x[1]))
        del finalists[top_k:]
    return [x[2] for x in finalists], obs_turns, count

# --------------------------------------------------------------------------- #
# Ground-truth comparison (unchanged metrics from v6)
# --------------------------------------------------------------------------- #
def seq_from(s):
    try:
        seq = [int(x) for x in s.replace('→', '-').replace(',', '-').replace(' ', '').split('-') if x]
    except ValueError as e:
        raise ValueError('Use --ground-truth 1-2-5-8') from e
    if len(seq) < 4 or len(seq) > 9 or len(set(seq)) != len(seq) or any(n < 1 or n > 9 for n in seq):
        raise ValueError('Ground truth must have 4..9 unique digits from 1 to 9')
    return seq


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            nxt[j] = min(nxt[j - 1] + 1, dp[j] + 1, dp[j - 1] + (x != y))
        dp = nxt
    return dp[-1]


def eval_pattern(pred, truth):
    a, b = set(pred), set(truth)
    pa = len(a & b) / len(a) if a else 0
    ra = len(a & b) / len(b)
    ea = set(zip(pred, pred[1:]))
    eb = set(zip(truth, truth[1:]))
    pe = len(ea & eb) / len(ea) if ea else 0
    re = len(ea & eb) / len(eb) if eb else 0
    return {'ground_truth': truth, 'prediction': pred, 'exact_match': pred == truth,
            'start_match': bool(pred) and pred[0] == truth[0], 'edit_distance': edit_distance(pred, truth),
            'point_f1': 2 * pa * ra / (pa + ra) if pa + ra else 0,
            'edge_f1': 2 * pe * re / (pe + re) if pe + re else 0}


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def implied_nodes(cand: Candidate, aspect):
    theta = math.radians(cand.theta_deg)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    nodes = (cand.scale * (R @ CANON.T)).T + np.array(cand.center)
    nodes[:, 1] *= aspect  # undo the aspect pre-scaling done before fitting
    return nodes


def plot_overlay(out, runs, cand: Candidate, aspect, title):
    fig, ax = plt.subplots(figsize=(6, 8))
    for i, (_, xy) in enumerate(runs):
        ax.plot(xy[:, 0], xy[:, 1], color='#2676b5', lw=1.8, label='Tracked path' if i == 0 else None)
    nodes = implied_nodes(cand, aspect)
    ax.scatter(nodes[:, 0], nodes[:, 1], s=180, c='#d9e9e4', edgecolors='#42665d', zorder=4)
    for i, (x, y) in enumerate(nodes, 1):
        ax.text(x, y, str(i), ha='center', va='center', fontsize=9, zorder=5)
    a, b = runs[0][1][0], runs[-1][1][-1]
    ax.scatter([a[0]], [a[1]], s=75, color='green', zorder=6, label='First')
    ax.scatter([b[0]], [b[1]], s=75, marker='x', color='red', zorder=6, label='Last')
    ax.set(xlim=(-.13, 1.13), ylim=(1.13, -.13), xlabel='Screen u', ylabel='Screen v', title=title)
    ax.set_aspect('equal')
    ax.grid(alpha=.15)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=165)
    plt.close(fig)


def plot_top_candidates(out, runs, candidates, aspect):
    fig, axs = plt.subplots(3, 3, figsize=(12, 13))
    for i, ax in enumerate(axs.flat):
        if i >= len(candidates):
            ax.axis('off')
            continue
        cand = candidates[i]
        for _, xy in runs:
            ax.plot(xy[:, 0], xy[:, 1], color='#2279be', lw=1.1)
        nodes = implied_nodes(cand, aspect)
        ax.scatter(nodes[:, 0], nodes[:, 1], s=35, color='#238f78')
        for j, (x, y) in enumerate(nodes, 1):
            ax.text(x + .01, y - .01, str(j), fontsize=8)
        ax.set(xlim=(-.15, 1.15), ylim=(1.15, -.15),
               title=f'#{i+1} resid {cand.residual:.3f} | θ={cand.theta_deg:.0f}°\n'
                     + '-'.join(map(str, cand.sequence)))
        ax.set_aspect('equal')
        ax.grid(alpha=.12)
    fig.suptitle('Top distinct shape-fit candidates (not ground truth)')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_pattern(out, seq):
    fig, ax = plt.subplots(figsize=(6, 6))
    pts = {i: ((i - 1) % 3, (i - 1) // 3) for i in range(1, 10)}
    for i, (x, y) in pts.items():
        ax.scatter(x, y, s=1100, c='#e5edf5', edgecolors='#8195aa', zorder=2)
        ax.text(x, y, str(i), ha='center', va='center', fontsize=17, zorder=4)
    if seq:
        path = [pts[i] for i in seq]
        for a, b in zip(path, path[1:]):
            ax.annotate('', xy=b, xytext=a,
                        arrowprops=dict(arrowstyle='->', lw=3, color='#1f68a6', shrinkA=24, shrinkB=24), zorder=3)
        ax.scatter(*pts[seq[0]], s=1500, facecolors='none', edgecolors='green', lw=3, zorder=5)
        ax.scatter(*pts[seq[-1]], s=1500, facecolors='none', edgecolors='red', lw=3, zorder=5)
    ax.set(xlim=(-.6, 2.6), ylim=(2.6, -.6), title='Top-ranked tentative pattern (start green / end red)')
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    a = args_parser()
    if a.rdp_epsilon <= 0 or a.aspect <= 0 or a.turn_min_angle < 0 or a.turn_min_length < 0:
        raise ValueError('Invalid RDP/aspect parameters')
    if a.smooth < 1 or a.smooth % 2 == 0 or a.max_gap < 0 or a.bridge_gap < 0 or a.top_k < 1:
        raise ValueError('Invalid smoothing/gap/top-k parameters')
    if a.turn_tolerance < 0 or a.k_resample < 4:
        raise ValueError('Invalid turn-tolerance/k-resample parameters')

    rows, runs, gaps = load_trajectory(a.input, a.smooth, a.max_gap, a.bridge_gap)
    skeleton = smooth_skeleton(runs, a.rdp_epsilon, a.aspect, a.turn_min_angle, a.turn_min_length)

    # Flatten skeleton points across runs, in time order, with v pre-scaled by
    # aspect so a single similarity fit can absorb a known fixed x/y compression.
    flat_pts = np.concatenate([pts for _, pts, _ in skeleton], axis=0)
    flat_pts = flat_pts.copy()
    flat_pts[:, 1] /= a.aspect

    patterns = enumerate_patterns(cache_path=a.pattern_cache)
    if a.batch_size < 1:
        raise ValueError('batch-size must be positive')
    if a.legacy_ranking:
        candidates, obs_turns = rank_candidates(flat_pts, patterns, a.k_resample, a.turn_tolerance,
                                                 a.max_rotation_deg, a.allow_rotation)
        candidate_count = len(candidates)
    else:
        candidates, obs_turns, candidate_count = rank_candidates_fast(
            flat_pts, patterns, a.k_resample, a.turn_tolerance, a.max_rotation_deg,
            a.allow_rotation, a.top_k, a.batch_size)

    if not candidates:
        raise ValueError(
            f'No candidates survived turn-count/rotation filtering (observed turns={obs_turns}). '
            'Try --turn-tolerance higher or check Step 4 quality.'
        )

    distinct = []
    seen = set()
    for c in candidates:
        if c.sequence in seen:
            continue
        seen.add(c.sequence)
        distinct.append(c)
        if len(distinct) >= a.top_k:
            break
    best = distinct[0]

    a.out.mkdir(parents=True, exist_ok=True)

    with (a.out / 'pattern_candidates.csv').open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['rank', 'pattern', 'turns', 'shape_residual', 'implied_scale', 'implied_rotation_deg',
                     'implied_center_x', 'implied_center_y'])
        for i, c in enumerate(distinct, 1):
            wr.writerow([i, '-'.join(map(str, c.sequence)), c.turns, round(c.residual, 6), round(c.scale, 6),
                         round(c.theta_deg, 3), round(c.center[0], 6), round(c.center[1] * a.aspect, 6)])

    with (a.out / 'turning_points.csv').open('w', newline='', encoding='utf-8-sig') as f:
        tw = csv.writer(f)
        tw.writerow(['run', 'frame', 'u', 'v', 'role'])
        for run_i, (times, points, _idx) in enumerate(skeleton, 1):
            for j, (t, pt) in enumerate(zip(times, points)):
                role = 'start' if j == 0 else 'end' if j == len(points) - 1 else 'turn'
                tw.writerow([run_i, int(t), round(float(pt[0]), 6), round(float(pt[1]), 6), role])

    fig, ax = plt.subplots(figsize=(7, 7))
    for i, ((tt, xy), (ts, pts, _)) in enumerate(zip(runs, skeleton)):
        ax.plot(xy[:, 0], xy[:, 1], lw=1.5, color='#3891bd', label='Smoothed trajectory' if i == 0 else None)
        ax.plot(pts[:, 0], pts[:, 1], '-o', lw=1.7, ms=6, color='#e57c24', label='RDP skeleton' if i == 0 else None)
        for t, pt in zip(ts, pts):
            ax.annotate(str(int(t)), pt, xytext=(4, -8), textcoords='offset points', fontsize=8)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor='gray'))
    ax.set(xlim=(-.12, 1.12), ylim=(1.12, -.12), xlabel='u', ylabel='v',
           title='RDP skeleton (turns are topological hints, not confirmed nodes)')
    ax.set_aspect('equal')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out / 'turning_points.png', dpi=170)
    plt.close(fig)

    (a.out / 'skeleton_diagnostics.json').write_text(json.dumps({
        'run_ranges': gaps['run_frame_ranges'],
        'rdp_points_per_run': [len(t) for t, _, _ in skeleton],
        'observed_turn_count': obs_turns,
        'note': 'RDP turning points are geometric features; turn count is used only as a candidate-pruning filter.',
    }, indent=2), encoding='utf-8')

    plot_overlay(a.out / 'grid_overlay.png', runs, best, a.aspect,
                 'Best shape-fit candidate | ' + '-'.join(map(str, best.sequence)))
    plot_pattern(a.out / 'pattern_graph.png', list(best.sequence))
    plot_top_candidates(a.out / 'top_candidates.png', runs, distinct, a.aspect)

    valid = len(best.sequence) >= 4 and len(best.sequence) == len(set(best.sequence))
    warnings = []
    if len(runs) > 1:
        warnings.append(f'Path contains {len(runs)} disconnected runs after short-gap bridging; '
                         'a turning point spanning a run boundary may be a tracking artifact, not a real turn.')
    if gaps['interpolated_frames']:
        warnings.append(f'{len(gaps["interpolated_frames"])} missing/invalid frames were interpolated '
                         'for inference (not ground truth).')
    if len(distinct) > 1 and distinct[1].residual - best.residual < 0.05:
        warnings.append('Another candidate has a near-identical shape residual; treat the ranking as ambiguous.')
    if a.allow_rotation and abs(best.theta_deg) > 15:
        warnings.append(f'Best fit implies {best.theta_deg:.0f}\u00b0 of screen rotation; '
                         'verify the camera was not tilted before trusting this.')
    warnings.append('Shape residual is a distance, NOT a probability of correctness; validate on separate videos '
                     'before trusting absolute thresholds.')
    warnings.append('RDP turning points can reflect hand jitter or imperfect tracking; turn-count pruning uses a '
                     'tolerance window specifically to absorb this, but a badly mistracked video can still push '
                     'the true pattern outside that window.')
    warnings.append('The fingertip position is an approximation of the actual touchscreen contact point.')
    if not valid:
        warnings.append('Top candidate has fewer than four distinct nodes or a repeat — should not happen by '
                         'construction; investigate if seen.')

    result = {
        'status': 'candidate' if valid else 'insufficient_evidence',
        'pattern': list(best.sequence),
        'pattern_text': '-'.join(map(str, best.sequence)),
        'shape_residual_not_probability': round(best.residual, 6),
        'implied_rotation_deg': round(best.theta_deg, 3),
        'implied_scale': round(best.scale, 6),
        'implied_center': {'x': round(best.center[0], 6), 'y': round(best.center[1] * a.aspect, 6)},
        'observed_turn_count': obs_turns,
        'num_candidates_after_pruning': candidate_count,
        'ranked_distinct_patterns': [
            {'pattern': list(c.sequence), 'residual': round(c.residual, 6), 'turns': c.turns,
             'rotation_deg': round(c.theta_deg, 3)} for c in distinct
        ],
        'frames_total': len(rows),
        'frames_valid_original': sum(r['u'] is not None for r in rows),
        'frames_inferred_after_bridging': sum(len(xy) for _, xy in runs),
        'valid_runs': len(runs),
        'gap_diagnostics': gaps,
        'settings': {
            'smooth': a.smooth, 'max_gap': a.max_gap, 'bridge_gap': a.bridge_gap, 'rdp_epsilon': a.rdp_epsilon,
            'turn_min_angle': a.turn_min_angle, 'turn_min_length': a.turn_min_length, 'aspect': a.aspect,
            'turn_tolerance': a.turn_tolerance, 'allow_rotation': a.allow_rotation,
            'max_rotation_deg': a.max_rotation_deg if a.allow_rotation else None, 'k_resample': a.k_resample,
        },
        'warnings': warnings,
    }
    (a.out / 'pattern_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (a.out / 'final_prediction.txt').write_text(
        'Top tentative pattern: ' + (result['pattern_text'] or '(none)') + '\nNot verified ground truth.\n',
        encoding='utf-8')

    if a.ground_truth:
        metric = eval_pattern(list(best.sequence), seq_from(a.ground_truth))
        (a.out / 'evaluation.json').write_text(json.dumps(metric, ensure_ascii=False, indent=2), encoding='utf-8')
    else:
        (a.out / 'evaluation.json').unlink(missing_ok=True)

    print('[DONE] Step 5 V10 optimized |', len(distinct), 'distinct candidates kept of', candidate_count, 'after pruning |',
          len(runs), 'valid runs')
    print('Best candidate:', result['pattern_text'] or '(none)', '| shape residual:', round(best.residual, 4),
          '|', result['status'])
    (a.out / 'gap_diagnostics.json').write_text(json.dumps(gaps, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Results:', a.out.resolve())
    for w in warnings:
        print('[NOTE]', w)


if __name__ == '__main__':
    main()
