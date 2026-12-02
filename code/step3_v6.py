r"""UnlockHolmes Step3 V6: motion-triggered hybrid screen-border tracker.

Compatibility: consumes existing V3 phone_corners.csv, ORIGINAL video, reuses
step3_v3.py and step3_v5.py alongside this file. Does not modify input files.

V3 is the baseline; corner/edge midpoint speed, acceleration, and a one-corner
similarity-motion residual trigger fallback. For weak/lost frames the alternative
trackers are (1) V5 bidirectional border LK; (2) fresh border KLT; (3) ORB+RANSAC
from trusted reference frames. Every new pose must pass geometric and actual
signed-gradient border checks. Not all frames can be safely recovered.

Windows CMD example:
 python code\step3_v6.py --video input\300201.MOV ^
   --v3-dir results\300201\step3_v3 --out results\300201\step3_v6 --show
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import shutil
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import step3_v3 as v3
import step3_v5 as v5

NAMES = ('TL', 'TR', 'BR', 'BL')
VALID = {'anchor', 'tracked', 'recovered'}


def parser():
    p = v5.args_parser()
    p.description = __doc__
    p.add_argument('--speed-multiplier', type=float, default=3.2,
                   help='Flag median corner speed above this times recent motion')
    p.add_argument('--min-jump-px', type=float, default=19.,
                   help='Minimum absolute motion needed to trigger speed alarm')
    p.add_argument('--max-acceleration-px', type=float, default=18.,
                   help='High acceleration alarm, original-frame pixels')
    p.add_argument('--single-corner-error-px', type=float, default=14.,
                   help='One corner inconsistent with other three under similarity motion')
    p.add_argument('--orb-min-inliers', type=int, default=10)
    p.add_argument('--orb-min-ratio', type=float, default=.48)
    p.add_argument('--orb-max-reference-gap', type=int, default=80)
    p.add_argument('--max-local-gap', type=int, default=18,
                   help='Maximum consecutive frames for recovery using accepted local track')
    p.add_argument('--disable-orb', action='store_true')
    p.add_argument('--no-overlay', action='store_true', help='Skip overlay video for quick testing')
    return p


def pixel_quad(q, scale):
    return np.asarray(q, np.float32) / scale


def corner_motion_outlier(old, new, scale):
    """Leave-one-out similarity fit; tolerates rotation and common translation.

    For each candidate bad corner, fit to the other 3 corners. A genuine rigid
    movement is well explained by the fit; a single independently drifting
    vertex creates a large held-out error and small errors on the three fitted.
    This is a *suspicion* metric, not ground truth.
    """
    old = pixel_quad(old, scale)
    new = pixel_quad(new, scale)
    best = (0., None, float('inf'))
    for suspect in range(4):
        use = [j for j in range(4) if j != suspect]
        mat, _ = cv2.estimateAffinePartial2D(old[use], new[use], method=cv2.LMEDS)
        if mat is None or not np.isfinite(mat).all():
            continue
        predicted = old @ mat[:, :2].T + mat[:, 2]
        errs = np.linalg.norm(predicted - new, axis=1)
        base = float(np.max(errs[use]))
        heldout = float(errs[suspect])
        if base <= 6.0 and heldout > best[0]:
            best = heldout, suspect, base
    return best


def speed_features(prior2, prior1, current, scale, cal, history, cfg):
    """Return per-vertex and per-edge motion diagnostics and anomaly flags."""
    out = dict(speed_median_px='', speed_max_px='', edge_speed_median_px='',
               acceleration_px='', one_corner='', one_corner_residual_px='',
               shape_residual_px='', speed_limit_px='', anomalies=[])
    if prior1 is None:
        return out
    v = (current - prior1) / scale
    speeds = np.linalg.norm(v, axis=1)
    prev_mid = (prior1 + np.roll(prior1, -1, axis=0)) * .5
    curr_mid = (current + np.roll(current, -1, axis=0)) * .5
    edge_speeds = np.linalg.norm((curr_mid-prev_mid) / scale, axis=1)
    median_speed = float(np.median(speeds))
    typical = float(np.median(history)) if history else 0.
    gate = max(cfg.min_jump_px, float(cal.get('corner_step_px',12.))*1.5,
               typical * cfg.speed_multiplier + 7.)
    out.update(speed_median_px=round(median_speed, 3),
               speed_max_px=round(float(np.max(speeds)), 3),
               edge_speed_median_px=round(float(np.median(edge_speeds)), 3),
               speed_limit_px=round(gate, 3))
    if median_speed > gate:
        out['anomalies'].append('unexpected_speed')
    max_bad, index, base = corner_motion_outlier(prior1, current, scale)
    out['one_corner_residual_px'] = round(max_bad, 3)
    out['shape_residual_px'] = round(base, 3) if np.isfinite(base) else ''
    if index is not None and max_bad > max(cfg.single_corner_error_px, .025 *
                                           float(np.mean(np.linalg.norm(np.roll(pixel_quad(prior1,scale),-1,axis=0)-pixel_quad(prior1,scale),axis=1)))):
        out['one_corner'] = NAMES[index]
        out['anomalies'].append('one_corner_jump')
    if prior2 is not None:
        a = (current-2.*prior1+prior2)/scale
        accel = float(np.median(np.linalg.norm(a,axis=1)))
        out['acceleration_px'] = round(accel, 3)
        if accel > max(cfg.max_acceleration_px, float(cal.get('corner_step_px',12.))*1.5,
                       2.8*typical+9.) and median_speed > 0.7*cfg.min_jump_px:
            out['anomalies'].append('acceleration_spike')
    return out


def geometric_candidate(q, ref, gray, scale, max_jump_px=None):
    h,w = gray.shape
    if q is None or not np.isfinite(q).all() or not v3.E.valid_quad(q,w,h):
        return False, 'invalid_quad'
    if ref is None:
        return True, 'ok'
    area = abs(float(cv2.contourArea(q)))
    prev_area = abs(float(cv2.contourArea(ref)))
    if prev_area < 1 or not .54 <= area / prev_area <= 1.85:
        return False, 'area_change'
    old_len = np.linalg.norm(np.roll(ref,-1,axis=0)-ref,axis=1)
    new_len = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
    if np.any((new_len / np.maximum(1,old_len) < .65) | (new_len / np.maximum(1,old_len) > 1.5)):
        return False, 'side_length_change'
    if max_jump_px is not None:
        shift = float(np.max(np.linalg.norm((q-ref)/scale,axis=1)))
        if shift > max_jump_px:
            return False, f'too_far_{shift:.1f}px'
    return True, 'ok'


def border_support(gray, pose, cfg, scale, min_sides):
    """Require independent gradient lines before accepting fallback pose."""
    q, n, why, details = v5.detect_border(gray, pose, scale, cfg, min_sides)
    return q, n, why


class ORBMatcher:
    def __init__(self, grays, cfg, scale):
        self.grays = grays
        self.cfg = cfg
        self.scale = scale
        self.detector = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2,
                                       nlevels=8, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.cache = {}

    def features(self, fi, quad=None, reference=False):
        if reference and fi in self.cache:
            return self.cache[fi]
        gray = self.grays[fi]
        # CLAHE reduces dark-screen contrast problems, still can return no points.
        clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8,8))
        adjusted = clahe.apply(gray)
        mask = None
        if quad is not None:
            mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
            mask = cv2.dilate(mask, np.ones((9,9),np.uint8), iterations=1)
        kp, des = self.detector.detectAndCompute(adjusted, mask)
        result = kp or [], des
        if reference:
            self.cache[fi] = result
        return result

    def estimate(self, source_frame, source_quad, target_frame):
        kp0, des0 = self.features(source_frame, source_quad, True)
        kp1, des1 = self.features(target_frame)
        if des0 is None or des1 is None or len(kp0) < 14 or len(kp1) < 14:
            return None, dict(reason='orb_not_enough_features', method='orb')
        pairs = self.matcher.knnMatch(des0, des1, k=2)
        good = [a for a,b in pairs if a.distance < .72*b.distance]
        if len(good) < max(self.cfg.orb_min_inliers, 12):
            return None, dict(reason='orb_not_enough_matches', method='orb', matches=len(good))
        source = np.float32([kp0[m.queryIdx].pt for m in good])
        dest = np.float32([kp1[m.trainIdx].pt for m in good])
        mat, mask = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC,
                            ransacReprojThreshold=3.0, maxIters=3000, confidence=.995)
        if mat is None or mask is None:
            return None, dict(reason='orb_ransac_failed', method='orb')
        inside = mask.ravel().astype(bool)
        n = int(inside.sum())
        ratio = n / max(1,len(good))
        if n < self.cfg.orb_min_inliers or ratio < self.cfg.orb_min_ratio:
            return None, dict(reason='orb_weak_consensus', method='orb', inliers=n, ratio=ratio)
        hits = source[inside]
        bounds = np.ptp(hits, axis=0)
        src_width = max(1.,float(np.ptp(source_quad[:,0])))
        src_height = max(1.,float(np.ptp(source_quad[:,1])))
        if min(bounds[0]/src_width, bounds[1]/src_height) < .18:
            return None, dict(reason='orb_clustered_features', method='orb', inliers=n, ratio=ratio)
        s = math.hypot(mat[0,0], mat[1,0])
        if not .75 <= s <= 1.28:
            return None, dict(reason='orb_unrealistic_scale', method='orb', inliers=n, ratio=ratio)
        q = v3.apply_affine(source_quad, mat).astype(np.float32)
        if not v3.E.valid_quad(q, self.grays[target_frame].shape[1],self.grays[target_frame].shape[0]):
            return None, dict(reason='orb_bad_geometry', method='orb', inliers=n, ratio=ratio)
        return q, dict(reason='orb_ransac', method='orb', inliers=n, ratio=round(ratio,3), ref=source_frame)


def trusted_references(items, target, cfg):
    preferred = []
    for i, row in items.items():
        if row['quad'] is None or i == target:
            continue
        if row.get('v6_suspect'):
            continue
        if abs(i-target) > cfg.orb_max_reference_gap:
            continue
        if row['status'] == 'anchor':
            weight = 0
        elif row.get('v6_method') == 'orb':
            weight = 3
        elif row.get('v6_method') == 'local_klt':
            weight = 2
        else:
            weight = 1
        preferred.append((weight,abs(i-target),i))
    preferred.sort()
    ordered = [i for _,_,i in preferred[:4]]
    nearest = sorted((abs(i-target),i) for i in items if
                     items[i]['quad'] is not None and i != target and not items[i].get('v6_suspect'))
    for _,i in nearest[:3]:
        if i not in ordered and abs(i-target) <= cfg.orb_max_reference_gap:
            ordered.append(i)
    return ordered[:6]


def local_klt(gray_a, gray_b, old_quad, cfg):
    pose, count, ratio, why = v3.feature_flow(gray_a, gray_b, old_quad)
    if pose is not None and count >= cfg.min_flow_inliers and ratio >= cfg.min_flow_ratio:
        return pose,dict(method='local_klt',inliers=count,ratio=ratio,reason='v3_border_flow')
    pose, count, ratio, why = v5.fallback_flow(gray_a, gray_b, old_quad, cfg)
    if pose is not None and count >= cfg.min_flow_inliers:
        return pose,dict(method='local_klt',inliers=count,ratio=ratio,reason='alternate_border_flow')
    return None,dict(method='local_klt',reason='local_flow_failed')


def candidate_score(pose, snapped, ref_pose, method, details, cfg, scale):
    correction = float(np.median(np.linalg.norm((snapped-pose)/scale, axis=1)))
    evidence = int(details.get('lines',0))
    score = 6.*evidence - 1.*correction
    if ref_pose is not None:
        err = float(np.median(np.linalg.norm((snapped-ref_pose)/scale,axis=1)))
        score -= min(err*.18, 14.)
    if method == 'orb':
        score += 5.*float(details.get('ratio',0))
    return score


def main(argv=None):
    cfg = parser().parse_args(argv)
    if cfg.out.resolve() == cfg.v3_dir.resolve():
        raise ValueError('V6 output directory cannot equal the V3 input directory')
    if not .3 <= cfg.analysis_scale <= 1.:
        raise ValueError('Expected 0.3 <= --analysis-scale <= 1')
    if cfg.speed_multiplier < 1.:
        raise ValueError('--speed-multiplier must be >= 1')
    if not (cfg.v3_dir/'phone_corners.csv').is_file():
        raise FileNotFoundError('V3 result missing: '+str(cfg.v3_dir/'phone_corners.csv'))
    results,start,end = v5.read_track(cfg.v3_dir/'phone_corners.csv',cfg.analysis_scale)
    grays,fps,dims = v5.load_frames(cfg.video,cfg.analysis_scale,end)
    calfile = cfg.v3_dir/'tracking_calibration.json'
    cal = json.loads(calfile.read_text(encoding='utf-8')) if calfile.exists() else {}
    if cal.get('analysis_scale') is not None and abs(cal['analysis_scale']-cfg.analysis_scale)>1e-6:
        raise ValueError('Analysis scale must match V3 calibration; use --analysis-scale '+str(cal['analysis_scale']))
    for fi, row in results.items():
        row['v6_method'] = 'v3' if row['quad'] is not None else 'lost'
        row['v6_streak'] = 0
        row['v6_suspect'] = False
        row['v6_reason'] = ''
        if row['quad'] is not None and not v3.E.valid_quad(row['quad'],grays[fi].shape[1],grays[fi].shape[0]):
            raise ValueError(f'Invalid V3 pose in frame {fi}; check MOV orientation')

    diagnostic = {}
    history = deque(maxlen=9)
    prior = None
    prior2 = None
    orig_suspects = 0
    # Identify anomalous motion *before* bidirectional recovery, so bad poses
    # cannot be trusted as gap-bridging seeds. Motion alone only flags a pose;
    # image-border support decides whether it should actually be removed.
    for fi in range(start,end+1):
        row = results[fi]
        q = row['quad']
        if q is None:
            # Never compare a re-acquired track to a nonadjacent old frame as if
            # those poses were one timestep apart.
            prior = None
            prior2 = None
            diagnostic[fi] = dict(frame=fi,v3_status=row['original_status'],
                                   trigger='v3_lost',action='fallback_pending')
            continue
        stat = speed_features(prior2,prior,q,cfg.analysis_scale,cal,history,cfg)
        anomalies = stat.pop('anomalies')
        d = dict(frame=fi,v3_status=row['original_status'],trigger=';'.join(anomalies),
                 action='kept_v3',**stat)
        # Anchors are manually set; never replace from a motion threshold.
        if anomalies and row['status'] != 'anchor':
            _,num,why = border_support(grays[fi],q,cfg,cfg.analysis_scale,3)
            d['original_border_lines'] = num
            if 'one_corner_jump' in anomalies or num < 3:
                row['quad'] = None
                row['status'] = 'lost'
                row['v6_suspect'] = True
                row['v6_method'] = 'lost'
                row['v6_reason'] = 'motion_trigger:'+';'.join(anomalies)
                d['action'] = 'rejected_v3_motion_anomaly'
                orig_suspects += 1
            else:
                d['action'] = 'kept_v3_border_verified_despite_fast_motion'
                row['v6_reason'] = 'border_supported_fast_motion'
        if d.get('action') != 'rejected_v3_motion_anomaly':
            if prior is not None:
                motion=float(np.median(np.linalg.norm((q-prior)/cfg.analysis_scale,axis=1)))
                if motion <= d.get('speed_limit_px',100):
                    history.append(motion)
            prior2, prior = prior, q.copy()
        diagnostic[fi] = d

    before_valid = sum(row['original_status'] in VALID for row in results.values())
    print(f'[V6] V3 valid: {before_valid}/{len(results)}; motion alarms removing {orig_suspects} suspect poses')
    v5_report, gaps = v5.recover(results,grays,start,end,cal,cfg.analysis_scale,cfg)
    for fi,row in results.items():
        if 'recovery' in row:
            row['v6_method'] = 'bidir_klt'
            row['v6_streak'] = 0
            row['v6_reason'] = row['recovery'].get('reason','v5_bidirectional')
            diagnostic[fi]['action'] = 'recovered_bidirectional'

    matcher = ORBMatcher(grays,cfg,cfg.analysis_scale) if not cfg.disable_orb else None
    fallback_success = Counter()
    # On EVERY lost/flagged frame, invoke alternative tracker immediately.
    # Never blindly carry old corners forward: new coordinates require border evidence.
    for fi in range(start,end+1):
        r = results[fi]
        if r['quad'] is not None:
            continue
        references = trusted_references(results,fi,cfg)
        alt = []
        # Adjacent accepted pose: try fresh per-frame border-LK.
        if (fi > start and results[fi-1]['quad'] is not None and
                results[fi-1].get('v6_streak',0) < cfg.max_local_gap):
            predicted, info = local_klt(grays[fi-1],grays[fi],results[fi-1]['quad'],cfg)
            if predicted is not None:
                alt.append((predicted,dict(info,ref=fi-1)))
        # Independent ORB matching against anchored/border-verified frames.
        if matcher is not None:
            for ref_frame in references:
                source=results[ref_frame]
                # Avoid unconfirmed poses for keyframe matching; V3 good frames,
                # manually selected anchors, and bidir recoveries are eligible.
                if (source['v6_method'] not in ('v3','bidir_klt','local_klt','orb') or
                        source.get('v6_streak',0) >= cfg.max_local_gap):
                    continue
                pred, info = matcher.estimate(ref_frame,source['quad'],fi)
                if pred is not None:
                    alt.append((pred,info))
        selected = None
        candidates_log = []
        for pred,info in alt:
            method = info['method']
            src_fi = info['ref']
            distance=abs(fi-src_fi)
            src_quad=results[src_fi]['quad']
            ok,why=geometric_candidate(pred,src_quad,grays[fi],cfg.analysis_scale,
                   max_jump_px=max(28., float(cal.get('corner_step_px',12.))*2.5*max(1,distance)))
            if not ok:
                candidates_log.append(f'{method}:{why}')
                continue
            need_lines = 2 if (method=='orb' and int(info.get('inliers',0))>=max(cfg.orb_min_inliers+4,14)
                                and float(info.get('ratio',0))>=.55) else 3
            snapped,n,reason=border_support(grays[fi],pred,cfg,cfg.analysis_scale,need_lines)
            if snapped is None:
                candidates_log.append(f'{method}:border_{reason}')
                continue
            ok,why=geometric_candidate(snapped,src_quad,grays[fi],cfg.analysis_scale,
                   max_jump_px=max(28., float(cal.get('corner_step_px',12.))*2.5*max(1,distance)))
            if not ok:
                candidates_log.append(f'{method}:snap_{why}')
                continue
            # Compare to next trusted known frame when very close. Large
            # disagreements indicate a drift onto moving fingers/background.
            next_ref = next((k for k in range(fi+1,min(end,fi+6)+1)
                            if results[k]['quad'] is not None and not results[k]['v6_suspect']),None)
            if next_ref is not None:
                ok,why=geometric_candidate(snapped,results[next_ref]['quad'],
                    grays[fi],cfg.analysis_scale,
                    max_jump_px=max(30.,float(cal.get('corner_step_px',12.))*2.8*(next_ref-fi)))
                if not ok:
                    candidates_log.append(f'{method}:next_{why}')
                    continue
            info['lines'] = n
            score = candidate_score(pred,snapped,src_quad,method,info,cfg,cfg.analysis_scale)
            if selected is None or score > selected[0]:
                selected = (score,snapped,info)
        if selected is None:
            diagnostic[fi]['action'] = 'still_lost'
            diagnostic[fi]['fallback_candidates'] = len(alt)
            diagnostic[fi]['reject_reasons'] = ';'.join(candidates_log[:4])
            continue
        _,pose,info=selected
        r['quad']=pose
        r['status']='recovered'
        r['v6_suspect']=False
        r['v6_method']=info['method']
        r['v6_streak']=results[info['ref']].get('v6_streak',0)+1
        r['v6_reason']=f'{info.get("reason","fallback")};lines_{info["lines"]};ref_{info["ref"]}'
        r['recovery']=dict(inliers=int(info.get('inliers',0)),
                           ratio=float(info.get('ratio',0)), reason=r['v6_reason'])
        diagnostic[fi]['action']='recovered_'+info['method']
        diagnostic[fi]['fallback_candidates']=len(alt)
        diagnostic[fi]['verified_lines']=info['lines']
        diagnostic[fi]['reference_frame']=info['ref']
        fallback_success[info['method']] += 1

    # Final spike check for newly estimated (not V3) coordinates. Never change
    # trusted originals based on an interpolated or weak new pose.
    for _ in range(2):
        removed = []
        for fi in range(start+1,end+1):
            old=results[fi-1]; cur=results[fi]
            if old['quad'] is None or cur['quad'] is None:
                continue
            if cur['v6_method']=='v3' and old['v6_method']=='v3':
                continue
            ok,why=geometric_candidate(cur['quad'],old['quad'],grays[fi],cfg.analysis_scale,
                    max_jump_px=max(28.,float(cal.get('corner_step_px',12.))*2.8))
            if not ok:
                remove_fi = fi if cur['v6_method']!='v3' else fi-1
                if results[remove_fi]['status']=='anchor' or results[remove_fi]['v6_method']=='v3':
                    continue
                removed.append((remove_fi,why))
        if not removed:
            break
        for fi,why in set(removed):
            r=results[fi]
            r['quad']=None;r['status']='lost';r['v6_method']='lost'
            r.pop('recovery',None)
            diagnostic[fi]['action']='rejected_post_validation'
            diagnostic[fi]['reject_reasons']='final_temporal_'+why

    write_outputs(results,diagnostic,cfg,cal,dims,fps,start,end,fallback_success,orig_suspects)


def write_outputs(results,diag,cfg,cal,dims,fps,start,end,fallback_success,orig_suspects):
    cfg.out.mkdir(parents=True,exist_ok=True)
    keys=list(next(iter(results.values()))['row'].keys())
    with (cfg.out/'phone_corners.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        wr.writeheader()
        for fi in range(start,end+1):
            r=results[fi]
            orig=dict(r['row']);orig['status']=r['status']
            q=r['quad']
            if q is None:
                for name in NAMES:
                    orig[name+'_x']='';orig[name+'_y']=''
            else:
                q=q/cfg.analysis_scale
                for index,name in enumerate(NAMES):
                    orig[name+'_x']=f'{q[index,0]:.3f}'
                    orig[name+'_y']=f'{q[index,1]:.3f}'
                if 'recovery' in r:
                    if 'inliers' in orig: orig['inliers']=r['recovery']['inliers']
                    if 'inlier_ratio' in orig: orig['inlier_ratio']=round(r['recovery']['ratio'],4)
            wr.writerow(orig)
    columns=['frame','v3_status','trigger','action','speed_median_px','speed_max_px',
             'edge_speed_median_px','acceleration_px','one_corner',
             'one_corner_residual_px','shape_residual_px','speed_limit_px',
             'original_border_lines','fallback_candidates','verified_lines',
             'reference_frame','reject_reasons']
    with (cfg.out/'v6_hybrid_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader()
        for fi in range(start,end+1):w.writerow(diag[fi])
    counts=Counter(r['status'] for r in results.values())
    initial=sum(r['original_status'] in VALID for r in results.values())
    summary={'version':'step3_v6_motion_triggered_hybrid','video':str(cfg.video),
        'source_v3':str(cfg.v3_dir),'frames':len(results),'baseline_v3_valid':initial,
        'final_valid':sum(r['quad'] is not None for r in results.values()),
        'status_counts':dict(counts),'motion_suspects_rejected_from_v3':orig_suspects,
        'recovery_by_method':dict(Counter(r['v6_method'] for r in results.values() if
                        r['quad'] is not None and r['v6_method'] !='v3')),
        'orb_enabled':not cfg.disable_orb,
        'note':'Recovered quads are hypotheses: inspect overlays, especially before using Step4.'}
    (cfg.out/'tracking_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    for name in ('phone_anchor.json','phone_anchor_early.json','phone_anchor.jpg',
                 'phone_anchor_early.jpg','tracking_calibration.json'):
        src=cfg.v3_dir/name
        if src.is_file():shutil.copy2(src,cfg.out/name)
    if not cfg.no_overlay:
        cap=cv2.VideoCapture(str(cfg.video));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
        writer=cv2.VideoWriter(str(cfg.out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,dims)
        if not writer.isOpened():
            cap.release();raise RuntimeError('Failed to open phone_overlay.mp4 writer')
        show=cfg.show
        try:
            for fi in range(end+1):
                ok,frame=cap.read()
                if not ok: raise RuntimeError(f'Video terminated unexpectedly at frame {fi}')
                if fi < start:continue
                r=results[fi]
                q=r['quad']/cfg.analysis_scale if r['quad'] is not None else None
                im=v3.E.overlay(frame,fi,q,r['status'])
                msg=f"V6 {r['v6_method']} | {diag[fi].get('trigger','')} | {diag[fi]['action']}"
                cv2.putText(im,msg[:105],(12,55),cv2.FONT_HERSHEY_SIMPLEX,.57,
                            (0,210,245) if r['v6_method']!='v3' else (45,235,45),2,cv2.LINE_AA)
                writer.write(im)
                if show:
                    cv2.imshow('Step3 V6 motion-triggered hybrid',cv2.resize(im,(960,540)))
                    if cv2.waitKey(1)&255 in (27,ord('q')):
                        show=False;cv2.destroyAllWindows()
        finally:
            cap.release();writer.release();cv2.destroyAllWindows()
    print('[DONE] V6',summary['final_valid'],'/',len(results),'frame(s).')
    print(' Methods:',summary['recovery_by_method'],'| suspects:',orig_suspects)
    for name in ('phone_corners.csv','v6_hybrid_diagnostics.csv','tracking_summary.json'):
        print(' ',cfg.out/name)
    if not cfg.no_overlay:print(' ',cfg.out/'phone_overlay.mp4')


if __name__ == '__main__':
    main()
