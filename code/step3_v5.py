"""UnlockHolmes Step 3 V5: conservative, bidirectional border re-detection.

This script POSTPROCESSES Step 3 V3 tracks.  It does not overwrite V3 and it
never requires selecting the original 12 edge points again.  For V3 'lost'
intervals it independently propagates the bordering verified phone poses with
forward/backward KLT, checks agreement, and tries to snap at least two *real*
screen-border lines in the current frame.  Rejected candidates stay 'lost'.

Requires step3_v3.py in the same directory (reuses its border detection).
Produces Step 4-compatible phone_corners.csv and an annotated overlay video.

Example (Windows CMD):
 python code\\step3_v5.py --video input\\300201.MOV ^
   --v3-dir results\\300201\\step3_v3 --out results\\300201\\step3_v5 --show
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import step3_v3 as v3

NAMES = ('TL', 'TR', 'BR', 'BL')
VALID = {'anchor', 'tracked', 'recovered'}


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, required=True, help='Original MOV; use stored-pixel orientation')
    p.add_argument('--v3-dir', type=Path, required=True, help='Folder containing original V3 phone_corners.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--show', action='store_true', help='Show overlay; Q closes preview but processing continues')
    p.add_argument('--analysis-scale', type=float, default=.5)
    p.add_argument('--max-bidir-error-px', type=float, default=12.,
                   help='Maximum forward/backward corner disagreement, original pixels')
    p.add_argument('--min-flow-inliers', type=int, default=14)
    p.add_argument('--min-flow-ratio', type=float, default=.43)
    p.add_argument('--min-fallback-ratio', type=float, default=.36)
    p.add_argument('--max-weak-flow-streak', type=int, default=7)
    p.add_argument('--min-line-sides', type=int, default=2,
                   help='At least this many independently detected signed-gradient border lines')
    p.add_argument('--max-snap-px', type=float, default=11.,
                   help='Max correction from optically predicted corner, original pixels')
    p.add_argument('--max-one-sided-frames', type=int, default=20,
                   help='Allow one-sided end-range recovery only with >=3 visible lines')
    p.add_argument('--max-gap-frames', type=int, default=100,
                   help='Do not try to bridge excessively long unconfirmed gaps')
    p.add_argument('--line-gradient', type=float, default=55.)
    p.add_argument('--line-min-coverage', type=float, default=.55)
    p.add_argument('--line-min-third-coverage', type=float, default=.30)
    p.add_argument('--line-search-px', type=float, default=16.)
    return p


def read_track(path: Path, scale: float):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        source_rows = list(csv.DictReader(f))
    if not source_rows:
        raise ValueError(f'Empty V3 result: {path}')
    result = {}
    for row in source_rows:
        fi = int(row['frame'])
        if fi in result:
            raise ValueError(f'Duplicate frame {fi} in {path}')
        status = row['status'].strip()
        quad = None
        if status in VALID:
            try:
                quad = np.array([[float(row[f'{name}_x']), float(row[f'{name}_y'])]
                                 for name in NAMES], dtype=np.float32) * scale
            except (ValueError, KeyError) as e:
                raise ValueError(f'V3 valid frame {fi} has missing coordinates') from e
        result[fi] = {'quad': quad, 'status': status, 'row': row, 'original_status': status}
    frames = sorted(result)
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError('V3 CSV frame numbers must be consecutive')
    return result, frames[0], frames[-1]


def load_frames(video: Path, scale: float, end: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video}')
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    grays = []
    dims = None
    try:
        for i in range(end + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f'Video ended at frame {i}, but V3 CSV needs {end}')
            if dims is None:
                dims = (frame.shape[1], frame.shape[0])
            im = cv2.resize(frame, (max(1, round(dims[0] * scale)),
                                     max(1, round(dims[1] * scale))), interpolation=cv2.INTER_AREA)
            grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return grays, fps, dims


def step_geometry(new_q, old_q, old_index, new_index, shape, cal, scale):
    h, w = shape
    if not v3.E.valid_quad(new_q, w, h):
        return False, 'invalid_quad'
    if old_q is None:
        return True, 'ok'
    steps = max(1, abs(int(new_index) - int(old_index)))
    delta = np.asarray(new_q, np.float32) - np.asarray(old_q, np.float32)
    max_disp = float(np.max(np.linalg.norm(delta, axis=1))) / scale
    deformation = float(np.max(np.linalg.norm(delta - delta.mean(axis=0), axis=1))) / scale
    motion_limit = max(12., float(cal.get('corner_step_px', 12.))) * 1.35 * steps
    deform_limit = max(4., float(cal.get('deform_step_px', 6.))) * 1.4 * steps
    a = abs(float(cv2.contourArea(np.asarray(new_q, np.float32))))
    b = abs(float(cv2.contourArea(np.asarray(old_q, np.float32))))
    ar = float(cal.get('area_change_ratio', .08))
    ar = max(.035, min(.14, ar))
    if max_disp > motion_limit: return False, f'motion_jump_{max_disp:.1f}px'
    if deformation > deform_limit: return False, f'deformation_jump_{deformation:.1f}px'
    if b < 1. or not (1-ar)**steps <= a / b <= (1+ar)**steps:
        return False, 'area_jump'
    return True, 'ok'


def fallback_flow(prevgray, gray, pose, cfg):
    """Border-only KLT retry if V3 rejects a step near its hard RANSAC limit.

    Unlike blind extrapolation, this estimates a fresh similarity transform
    from forward/backward-checked optical flow with multiple border regions.
    It is only an internal proposal: it must later agree with reverse tracking
    and independently detected actual screen-border lines.
    """
    h, w = prevgray.shape
    best = None
    for thickness in (12, 21):
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(mask, [np.rint(pose).astype(np.int32)], True, 255, thickness)
        p = cv2.goodFeaturesToTrack(prevgray, maxCorners=180, qualityLevel=.003,
                                    minDistance=3, mask=mask, blockSize=3)
        if p is None or len(p) < 15:
            continue
        a,b,valid = v3.flow_points(prevgray,gray,p.reshape(-1,2),1.8)
        if valid.sum() < 14:
            continue
        old, new = a[valid], b[valid]
        mat, inlier = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
            ransacReprojThreshold=2., maxIters=2200, confidence=.995)
        if mat is None or inlier is None:
            continue
        inside = inlier.ravel().astype(bool)
        n = int(inside.sum())
        ratio = n / max(1, len(old))
        if n < 20 or ratio < cfg.min_fallback_ratio:
            continue
        sc=float(np.hypot(mat[0,0],mat[1,0]))
        if not .94 <= sc <= 1.06:
            continue
        # At least 2 spatially separated parts of the PHONE border must
        # contribute to the transform. Reject finger-only feature clusters.
        members = old[inside]
        side_hits = set()
        for pt in members:
            dists=[]
            for k in range(4):
                q0,q1=pose[k],pose[(k+1)%4]
                t=float(np.clip(np.dot(pt-q0,q1-q0)/max(1e-8,np.dot(q1-q0,q1-q0)),0,1))
                dists.append(float(np.linalg.norm(pt-(q0+t*(q1-q0)))))
            side_hits.add(int(np.argmin(dists)))
        if len(side_hits) < 2:
            continue
        projected = v3.apply_affine(pose, mat).astype(np.float32)
        if not v3.E.valid_quad(projected, w, h):
            continue
        # Stronger support also improves the likelihood of broad feature motion
        # instead of matching a moving finger. This does not validate the pose.
        if best is None or (n * ratio > best[1] * best[2]):
            best=(projected,n,ratio,'fallback_border_klt')
    if best is None:
        return None,0,0.,'fallback_no_consensus'
    return best


def propagate(grays, seed_frame, seed_quad, targets, cal, scale, cfg):
    """Per-frame optical-flow re-detection on phone-border features.

    Redetects feature corners in the border ROI at EACH step, so it can recover
    from disappearing original features. Stops on an untrusted step; never
    propagates a fabricated position after an LK failure.
    """
    track = {}
    pose = np.asarray(seed_quad, np.float32).copy()
    previous = seed_frame
    weak_streak = 0
    for fi in targets:
        if abs(fi - previous) != 1:
            raise AssertionError('Recovery flow must move only between adjacent frames')
        q, inliers, ratio, why = v3.feature_flow(grays[previous], grays[fi], pose)
        if q is None or ratio < cfg.min_flow_ratio:
            alt, an, ar, awhy = fallback_flow(grays[previous], grays[fi], pose, cfg)
            if alt is not None:
                q, inliers, ratio, why = alt, an, ar, awhy
        if q is None:
            track[fi] = {'quad': None, 'why': 'flow_' + why, 'inliers': inliers, 'ratio': ratio}
            break
        if inliers < cfg.min_flow_inliers or ratio < cfg.min_fallback_ratio:
            track[fi] = {'quad': None, 'why': 'weak_flow', 'inliers': inliers, 'ratio': ratio}
            break
        if why == 'fallback_border_klt' and ratio < cfg.min_flow_ratio:
            weak_streak += 1
            if weak_streak > cfg.max_weak_flow_streak:
                track[fi] = {'quad': None, 'why': 'repeated_weak_flow', 'inliers': inliers, 'ratio': ratio}
                break
        else:
            weak_streak = 0
        good, why = step_geometry(q, pose, previous, fi, grays[fi].shape, cal, scale)
        if not good:
            track[fi] = {'quad': None, 'why': why, 'inliers': inliers, 'ratio': ratio}
            break
        track[fi] = {'quad': q.copy(), 'why': 'flow_ok', 'inliers': inliers, 'ratio': ratio}
        pose = q.copy()
        previous = fi
    return track


def line_cfg(cfg, min_sides):
    """Signed-gradient checks retained from V3, with limited 2-side fallback."""
    return SimpleNamespace(
        line_search_px=cfg.line_search_px,
        line_max_correction_px=min(8.0, cfg.max_snap_px),
        line_min_coverage=cfg.line_min_coverage,
        line_gradient=cfg.line_gradient,
        line_min_third_coverage=cfg.line_min_third_coverage,
        line_required_sides=min_sides,
        line_max_area_ratio=.085,
        line_max_corner_correction_px=cfg.max_snap_px,
    )


def detect_border(gray, q, scale, cfg, required):
    """Verify image evidence and correct only modestly around an LK estimate."""
    cc = line_cfg(cfg, required)
    snap, details, why = v3.verify_and_snap_quad_v3(gray, q, cc, scale)
    confirmed = sum(d.get('reason') == 'ok' for d in details)
    if snap is None:
        return None, confirmed, why, details
    max_dev = float(np.max(np.linalg.norm(snap - q, axis=1))) / scale
    if max_dev > cfg.max_snap_px:
        return None, confirmed, f'snap_jump_{max_dev:.1f}px', details
    # Independent |gradient| evidence reduces the risk of snapping to a single
    # bright finger, app icon, or reflection, but cannot guarantee ground truth.
    _, sides = v3._edge_support(gray, snap, cc)
    supported = sum(float(s) >= .26 for s in sides)
    if supported < required:
        return None, confirmed, f'weak_contour_{supported}_of_4', details
    return snap, confirmed, 'ok', details


def find_gaps(results, start, end):
    gaps = []
    fi = start
    while fi <= end:
        if results[fi]['quad'] is not None:
            fi += 1
            continue
        begin = fi
        while fi <= end and results[fi]['quad'] is None:
            fi += 1
        finish = fi - 1
        left = begin - 1 if begin > start and results[begin-1]['quad'] is not None else None
        right = fi if fi <= end and results[fi]['quad'] is not None else None
        gaps.append((begin, finish, left, right))
    return gaps


def recover(results, grays, start, end, cal, scale, cfg):
    report = {}
    gaps = find_gaps(results, start, end)
    for begin, finish, left, right in gaps:
        gap_len = finish - begin + 1
        kind = 'two_sided' if left is not None and right is not None else 'one_sided'
        if gap_len > cfg.max_gap_frames or (left is None and right is None):
            for fi in range(begin, finish+1):
                report[fi] = dict(frame=fi, gap_start=begin, gap_end=finish, kind=kind,
                                  left_seed=left, right_seed=right, decision='left_lost',
                                  reason='gap_too_long_or_no_seed')
            continue
        forward = {}
        backward = {}
        if left is not None:
            forward = propagate(grays, left, results[left]['quad'], range(left+1, finish+1),
                                cal, scale, cfg)
        if right is not None:
            backward = propagate(grays, right, results[right]['quad'], range(right-1, begin-1, -1),
                                 cal, scale, cfg)
        for fi in range(begin, finish+1):
            a = forward.get(fi, {})
            b = backward.get(fi, {})
            qa, qb = a.get('quad'), b.get('quad')
            r = dict(frame=fi, gap_start=begin, gap_end=finish,
                     kind=kind, left_seed=left, right_seed=right,
                     klt_f_inliers=a.get('inliers', ''), klt_f_ratio=a.get('ratio', ''),
                     klt_b_inliers=b.get('inliers', ''), klt_b_ratio=b.get('ratio', ''),
                     bidir_error_px='', lines_supported=0, decision='left_lost', reason='')
            if left is not None and right is not None:
                if qa is None or qb is None:
                    r['reason'] = 'forward_or_backward_flow_failed'
                    report[fi] = r
                    continue
                disagreement = float(np.max(np.linalg.norm(qa - qb, axis=1))) / scale
                r['bidir_error_px'] = round(disagreement, 3)
                if disagreement > cfg.max_bidir_error_px:
                    r['reason'] = f'forward_backward_disagree_{disagreement:.1f}px'
                    report[fi] = r
                    continue
                alpha = (fi-left)/float(right-left)
                predicted = np.asarray((1-alpha)*qa + alpha*qb, np.float32)
                min_sides = cfg.min_line_sides
            else:
                # A one-sided hypothesis has no independently tracked future/
                # past seed. Therefore use stronger image evidence (>=3 lines).
                near = min(abs(fi-left) if left is not None else math.inf,
                           abs(right-fi) if right is not None else math.inf)
                if near > cfg.max_one_sided_frames:
                    r['reason'] = 'one_sided_distance_exceeded'
                    report[fi] = r
                    continue
                pose = qa if qa is not None else qb
                if pose is None:
                    r['reason'] = 'one_sided_flow_failed'
                    report[fi] = r
                    continue
                predicted = np.asarray(pose, np.float32)
                min_sides = max(3, cfg.min_line_sides)
            snapped, lines, reason, details = detect_border(grays[fi], predicted, scale, cfg, min_sides)
            r['lines_supported'] = lines
            if snapped is None:
                r['reason'] = 'border_' + reason
                report[fi] = r
                continue
            if left is not None:
                ok, why = step_geometry(snapped, results[left]['quad'], left, fi,
                                        grays[fi].shape, cal, scale)
                if not ok:
                    r['reason'] = 'left_seed_' + why
                    report[fi] = r
                    continue
            if right is not None:
                ok, why = step_geometry(snapped, results[right]['quad'], right, fi,
                                        grays[fi].shape, cal, scale)
                if not ok:
                    r['reason'] = 'right_seed_' + why
                    report[fi] = r
                    continue
            # Never overwrite a previously valid V3 estimate. Recovered frames
            # remain explicitly labeled, and always retain independent evidence.
            results[fi]['quad'] = snapped
            results[fi]['status'] = 'recovered'
            results[fi]['recovery'] = dict(inliers=min(int(a.get('inliers', 10**9)),
                                                       int(b.get('inliers', 10**9))),
                                           ratio=min(float(a.get('ratio', 1.)),
                                                     float(b.get('ratio', 1.))),
                                           reason=f'v5_{kind};gradient_lines_{lines};'
                                                  f'bidir_error_px_{r["bidir_error_px"]}')
            r['decision'] = 'recovered'
            r['reason'] = 'verified_candidate'
            report[fi] = r
    # Final adjacent-frame consistency check: if any newly recovered endpoint
    # jumps relative to an accepted neighbor, remove ONLY the new estimates.
    for _ in range(2):
        reject = set()
        for fi in range(start+1, end+1):
            x = results[fi-1]; y = results[fi]
            if x['quad'] is None or y['quad'] is None:
                continue
            good, why = step_geometry(y['quad'], x['quad'], fi-1, fi,
                                      grays[fi].shape, cal, scale)
            if not good:
                if 'recovery' in y:
                    reject.add((fi, why))
                elif 'recovery' in x:
                    reject.add((fi-1, why))
        if not reject:
            break
        for fi, reason in sorted(reject):
            results[fi]['quad'] = None
            results[fi]['status'] = 'lost'
            results[fi].pop('recovery', None)
            report[fi]['decision'] = 'left_lost'
            report[fi]['reason'] = 'temporal_reject_' + reason
    return report, gaps


def write_outputs(results, grays, video, fps, dimensions, out, src, report, gaps, show=False):
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'phone_corners.csv'
    # V3 output is preserved exactly for non-recovered rows, including its
    # status labels and inlier fields. New rows use V3-compatible columns.
    fields = list(next(iter(results.values()))['row'].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for fi in sorted(results):
            r = results[fi]
            row = dict(r['row'])
            q = r['quad']
            if 'recovery' in r:
                row['status'] = 'recovered'
                row['inliers'] = r['recovery']['inliers']
                row['inlier_ratio'] = f"{r['recovery']['ratio']:.4f}"
            if q is not None:
                sq = q / float(src.analysis_scale)
                for i, name in enumerate(NAMES):
                    row[name+'_x'] = f'{sq[i,0]:.3f}'
                    row[name+'_y'] = f'{sq[i,1]:.3f}'
            else:
                row['status'] = 'lost'
                for name in NAMES:
                    row[name+'_x'] = ''
                    row[name+'_y'] = ''
            w.writerow(row)
    diag_fields = ['frame','gap_start','gap_end','kind','left_seed','right_seed',
                   'klt_f_inliers','klt_f_ratio','klt_b_inliers','klt_b_ratio',
                   'bidir_error_px','lines_supported','decision','reason']
    with (out/'v5_recovery_diagnostics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=diag_fields)
        w.writeheader()
        for fi in sorted(report):
            w.writerow({k: report[fi].get(k, '') for k in diag_fields})
    orig = Counter(r['original_status'] for r in results.values())
    after = Counter(r['status'] for r in results.values())
    summary = dict(version='step3_v5_bidirectional_recovery', video=str(video),
                   original_v3_directory=str(src.v3_dir), total=len(results),
                   original_counts=dict(orig), v5_counts=dict(after),
                   recovered_from_lost=int(sum('recovery' in r for r in results.values())),
                   gap_ranges=[dict(start=a,end=b,left=c,right=d) for a,b,c,d in gaps],
                   parameters={k: v for k,v in vars(src).items() if isinstance(v,(int,float,bool))},
                   warning=('Recovered coordinates are visual hypotheses, not verified ground truth. '
                            'Inspect phone_overlay.mp4; high frame coverage alone does not establish accuracy.'))
    (out/'tracking_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False),encoding='utf-8')
    for filename in ('phone_anchor.json','phone_anchor.jpg','phone_anchor_early.json',
                     'phone_anchor_early.jpg','tracking_calibration.json'):
        old = src.v3_dir/filename
        if old.is_file():
            shutil.copy2(old, out/filename)
    # These original diagnostics still describe V3 decisions, not V5 updates.
    for filename in ('line_diagnostics.csv','hybrid_diagnostics.csv'):
        old=src.v3_dir/filename
        if old.is_file():
            shutil.copy2(old,out/('v3_'+filename))
    cap=cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    writer=cv2.VideoWriter(str(out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                           fps, dimensions)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('OpenCV VideoWriter failed; check output path and codecs')
    try:
        for fi in range(max(results)+1):
            ok, frame=cap.read()
            if not ok:
                raise RuntimeError(f'Video prematurely ended while writing frame {fi}')
            if fi not in results:
                continue
            r=results[fi]
            q=r['quad']/float(src.analysis_scale) if r['quad'] is not None else None
            im=v3.E.overlay(frame,fi,q,r['status'])
            if 'recovery' in r:
                msg='V5 RECOVERED | '+r['recovery']['reason']
            elif fi in report:
                msg='V5 REJECTED | '+report[fi]['reason']
            else:
                msg='V3 PRESERVED | '+r['status']
            cv2.putText(im,msg[:90],(12,55),cv2.FONT_HERSHEY_SIMPLEX,.56,
                        (55,220,255) if 'recovery' in r else (0,0,220),2,cv2.LINE_AA)
            writer.write(im)
            if show:
                cv2.imshow('Step3 V5 border recovery',cv2.resize(im,(960,540)))
                if cv2.waitKey(1)&0xff in (27,ord('q')):
                    show=False
                    cv2.destroyAllWindows()
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    return summary


def main(argv=None):
    cfg=args_parser().parse_args(argv)
    if not .3<=cfg.analysis_scale<=1.:
        raise ValueError('--analysis-scale must be between 0.3 and 1')
    if not 2<=cfg.min_line_sides<=4:
        raise ValueError('--min-line-sides must be 2..4')
    if cfg.out.resolve()==cfg.v3_dir.resolve():
        raise ValueError('V5 output must not overwrite original V3 results')
    v3csv=cfg.v3_dir/'phone_corners.csv'
    if not v3csv.is_file():
        raise FileNotFoundError(f'Missing original V3 result: {v3csv}')
    original, start, end = read_track(v3csv, cfg.analysis_scale)
    grays,fps,dimensions=load_frames(cfg.video,cfg.analysis_scale,end)
    cal_path=cfg.v3_dir/'tracking_calibration.json'
    cal=json.loads(cal_path.read_text(encoding='utf-8')) if cal_path.is_file() else {}
    saved_scale=cal.get('analysis_scale')
    if saved_scale is not None and abs(saved_scale-cfg.analysis_scale)>1e-6:
        raise ValueError(f'V3 was analyzed at scale {saved_scale}; rerun with --analysis-scale {saved_scale}')
    vw,vh=dimensions
    # Check at least one source quad. This also detects mistakenly rotated MOVs
    # or a CSV from another video, where dimensions differ.
    for fi, r in original.items():
        if r['quad'] is not None and not v3.E.valid_quad(r['quad'],grays[fi].shape[1],grays[fi].shape[0]):
            raise ValueError(f'Invalid V3 corner coordinates at frame {fi}; check video orientation')
    print(f'[V5] Video: {cfg.video}; frames {start}..{end}; V3 valid {sum(r["quad"] is not None for r in original.values())}/{len(original)}')
    report, gaps = recover(original,grays,start,end,cal,cfg.analysis_scale,cfg)
    summary=write_outputs(original,grays,cfg.video,fps,dimensions,cfg.out,cfg,report,gaps,cfg.show)
    print('[DONE] Step3 V5:',summary['v5_counts'],'newly recovered',summary['recovered_from_lost'],
          '/',len(original),'frames')
    for name in ('phone_corners.csv','phone_overlay.mp4','v5_recovery_diagnostics.csv','tracking_summary.json'):
        print(' ',(cfg.out/name).resolve())


if __name__=='__main__':
    main()
