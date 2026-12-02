"""Step 3 V3 adaptive-anchor recovery V4 (occlusion-aware disagreement recovery): 12 manually selected edge points + optical flow + edge fitting.
Standalone: uses original V3 edge detection embedded in this file.
Save Step4-compatible phone_corners.csv. Each frame tries both (1) tracking manually
selected edge points with forward/back KLT, and (2) detecting four screen edges.
Require physically plausible shape; use independently checked KLT when edge detection
fails, without marking blind extrapolation as valid. Tracking failure is per-frame,
not automatically propagated to all earlier/later frames.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
# --- Embedded edge helpers. Standalone: no step3_phone_track_edges.py needed. ---
class _EdgeHelpers:
    """Small self-contained adapter used by the hybrid v4 tracking pipeline."""
    NAMES = ('TL', 'TR', 'BR', 'BL')

    @staticmethod
    def frame_at(cap, idx):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)):
            # Some codecs report a failure even when seeking is supported.
            pass
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f'Cannot read frame {idx}')
        return frame

    @staticmethod
    def fit_line(pts):
        p = np.asarray(pts, np.float32).reshape(-1, 2)
        if len(p) < 2 or not np.isfinite(p).all():
            raise ValueError('Each edge needs at least two finite points')
        v = cv2.fitLine(p, cv2.DIST_L2, 0, .01, .01).reshape(-1)
        d = np.array(v[:2], np.float64)
        if np.linalg.norm(d) < 1e-6:
            raise ValueError('Degenerate edge')
        return (np.array(v[2:4], np.float64), d / np.linalg.norm(d))

    @staticmethod
    def lines_to_quad(lines):
        """Lines in order TL->TR, TR->BR, BR->BL, BL->TL."""
        if len(lines) != 4:
            raise ValueError('Four edges are required')
        corners = []
        for i in range(4):
            p, d = lines[(i - 1) % 4]
            q, e = lines[i]
            cross = float(d[0]*e[1] - d[1]*e[0])
            if abs(cross) < .06:
                raise ValueError('Adjacent edges nearly parallel')
            diff = q-p
            t = float((diff[0]*e[1] - diff[1]*e[0])/cross)
            corners.append(p+t*d)
        out = np.asarray(corners, np.float32)
        if not np.isfinite(out).all():
            raise ValueError('Non-finite intersections')
        return out

    @staticmethod
    def valid_quad(q, width, height):
        q = np.asarray(q, np.float32)
        if q.shape != (4,2) or not np.isfinite(q).all():
            return False
        if not (np.all(q[:,0] >= -1) and np.all(q[:,0] < width + 1)
                and np.all(q[:,1] >= -1) and np.all(q[:,1] < height + 1)):
            return False
        area = abs(float(cv2.contourArea(q)))
        if area < 180. or not cv2.isContourConvex(q):
            return False
        sides = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
        return bool(np.min(sides) > 12 and np.max(sides)/np.min(sides) < 18)

    @staticmethod
    def overlay(frame, frame_no, q, status, edge_counts=None):
        im = frame.copy()
        col = (0,220,0) if status in ('tracked','anchor') else (
            (0,170,255) if status == 'recovered' else (40,70,255))
        cv2.putText(im, f'FRAME {frame_no} | {status}', (12,23),
                    cv2.FONT_HERSHEY_SIMPLEX, .64, col, 2, cv2.LINE_AA)
        if q is None:
            return im
        pts = np.asarray(q,np.float32).reshape(4,2)
        cv2.polylines(im, [np.rint(pts).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        for name, xy in zip(_EdgeHelpers.NAMES,pts):
            x,y=tuple(np.rint(xy).astype(int))
            cv2.circle(im,(x,y),4,(0,255,255),-1,cv2.LINE_AA)
            cv2.putText(im,name,(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2,cv2.LINE_AA)
        return im

    @staticmethod
    def find_edge(gray, edge, diag, cfg):
        """Original V3 edge fitting with peak-distance penalty."""
        h, w = gray.shape
        a, b = [np.asarray(x, np.float64) for x in edge]
        vec = b - a
        length = np.linalg.norm(vec)
        if length < 12:
            return None, 0, np.inf
        tangent = vec / length
        normal = np.array([-tangent[1], tangent[0]])
        radius = int(np.clip(diag * cfg.search_ratio, 3, 24))
        sample_count = max(20, min(100, int(length / 3)))
        along = np.linspace(.12, .88, sample_count)
        offsets = np.arange(-radius, radius + 1)
        rows = []
        for t in along:
            base = a * (1 - t) + b * t
            samples = base + offsets[:, None] * normal
            # cv2.getRectSubPix would be slower; bilinear interpolate through remap.
            sx = samples[:, 0].astype(np.float32).reshape(1, -1)
            sy = samples[:, 1].astype(np.float32).reshape(1, -1)
            if (sx.min() < 1 or sy.min() < 1 or sx.max() >= w-1 or sy.max() >= h-1):
                continue
            profile = cv2.remap(gray, sx, sy, cv2.INTER_LINEAR).ravel().astype(np.float32)
            # Symmetric finite difference over 2 px to resist pixel noise.
            contrast = np.abs(profile[2:] - profile[:-2]) * .5
            if len(contrast) == 0:
                continue
            # Prefer edges close to predicted line; texture far away is penalized.
            score = contrast - .55 * np.abs(offsets[1:-1])
            j = int(np.argmax(score)) + 1
            if contrast[j-1] < cfg.edge_threshold:
                continue
            rows.append((samples[j], float(contrast[j-1])))
        if len(rows) < cfg.edge_min_inliers:
            return None, len(rows), np.inf
        pts = np.array([x for x, _ in rows], np.float64)
        # Robust fit: iterative inlier trimming relative to fitted line.
        keep = np.ones(len(pts), bool)
        for _ in range(4):
            if keep.sum() < cfg.edge_min_inliers:
                return None, int(keep.sum()), np.inf
            line = _EdgeHelpers.fit_line(pts[keep])
            p, d = line
            res = np.abs(d[0]*(pts[:,1]-p[1])-d[1]*(pts[:,0]-p[0]))
            cutoff = max(2.0, min(4.5, diag * .009))
            revised = res < cutoff
            if np.array_equal(revised, keep):
                break
            keep = revised
        if keep.sum() < max(cfg.edge_min_inliers, int(len(pts) * .28)):
            return None, int(keep.sum()), np.inf
        line = _EdgeHelpers.fit_line(pts[keep])
        p, d = line
        residual = float(np.mean(np.abs(d[0]*(pts[keep,1]-p[1])-d[1]*(pts[keep,0]-p[0]))))
        if residual > diag * cfg.max_edge_residual_ratio:
            return None, int(keep.sum()), residual
        return line, int(keep.sum()), residual

    @staticmethod
    def select_edges(frame, zoom):
        """Choose center, then 12 screen-border samples in four ordered groups."""
        h,w=frame.shape[:2]
        overview_scale=min(1.,1000./w,550./h)
        overview=cv2.resize(frame,(round(w*overview_scale),round(h*overview_scale)))
        window='Step3: select phone CENTER (left click; Esc to cancel)'
        cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
        clicks=[]
        def cb_center(event,x,y,flags,param):
            if event==cv2.EVENT_LBUTTONDOWN:
                clicks[:] = [(x/overview_scale,y/overview_scale)]
        cv2.setMouseCallback(window,cb_center)
        try:
            while not clicks:
                display=overview.copy()
                cv2.putText(display,'Click phone screen CENTER | Esc: cancel',(16,28),
                            cv2.FONT_HERSHEY_SIMPLEX,.7,(50,240,50),2,cv2.LINE_AA)
                cv2.imshow(window,display)
                key=cv2.waitKey(40)&0xff
                if key in (27,ord('q')):
                    raise KeyboardInterrupt('selection cancelled')
        finally:
            cv2.destroyWindow(window)
        cx,cy=clicks[0]
        z=max(1.,float(zoom))
        rw=max(260,min(w,round(w/z)))
        rh=max(260,min(h,round(h/z)))
        left=int(round(np.clip(cx-rw/2,0,w-rw)))
        top=int(round(np.clip(cy-rh/2,0,h-rh)))
        roi=frame[top:top+rh,left:left+rw]
        scale=min(3.,1000./rw,550./rh)
        view_w=int(round(rw*scale));view_h=int(round(rh*scale))
        base=cv2.resize(roi,(view_w,view_h),interpolation=cv2.INTER_LINEAR)
        title='Step3: 12 edge points in order (z undo; Enter confirm; Esc cancel)'
        cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
        pts=[]
        def cb(event,x,y,flags,param):
            if event==cv2.EVENT_LBUTTONDOWN and len(pts)<12:
                pts.append(np.array([left+x/scale,top+y/scale],np.float32))
        cv2.setMouseCallback(title,cb)
        names=['TL->TR','TR->BR','BR->BL','BL->TL']
        try:
            while True:
                show=base.copy()
                group=min(len(pts)//3,3)
                label=f'Pick {len(pts)+1}/12: {names[group]} (3 points each)' if len(pts)<12 else 'Enter: confirm  |  Z: undo'
                cv2.setWindowTitle(title, label)
                for i,p in enumerate(pts):
                    px=int(round((p[0]-left)*scale));py=int(round((p[1]-top)*scale))
                    cv2.circle(show,(px,py),5,(0,230,255),-1,cv2.LINE_AA)
                    cv2.putText(show,str(i+1),(px+7,py-5),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                if len(pts)==12:
                    try:
                        edges=np.asarray(pts,np.float32).reshape(4,3,2)
                        quad=_EdgeHelpers.lines_to_quad([_EdgeHelpers.fit_line(e) for e in edges])
                        if _EdgeHelpers.valid_quad(quad,w,h):
                            trace=quad.copy();trace[:,0]=(trace[:,0]-left)*scale;trace[:,1]=(trace[:,1]-top)*scale
                            cv2.polylines(show,[np.rint(trace).astype(np.int32)],True,(0,220,0),2,cv2.LINE_AA)
                        else:
                            cv2.putText(show,'Invalid quad: undo points',(10,80),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                    except ValueError:
                        cv2.putText(show,'Invalid intersections: undo points',(10,80),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                cv2.imshow(title,show)
                key=cv2.waitKey(30)&0xff
                if key in (27,ord('q')):
                    raise KeyboardInterrupt('selection cancelled')
                if key in (ord('z'),8,127) and pts:
                    pts.pop()
                if key in (13,10,32) and len(pts)==12:
                    edges=np.asarray(pts,np.float32).reshape(4,3,2)
                    quad=_EdgeHelpers.lines_to_quad([_EdgeHelpers.fit_line(e) for e in edges])
                    if _EdgeHelpers.valid_quad(quad,w,h):
                        return quad,edges
        finally:
            cv2.destroyWindow(title)

E = _EdgeHelpers
# --- end embedded helpers ---

def get_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,default=None)
    p.add_argument('--meta',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/step3_v3_anchor_recovery_v4'))
    p.add_argument('--select-zoom',type=float,default=3.)
    p.add_argument('--edge-points-json',type=Path,default=None,
                   help='Reuse a saved anchor JSON at the exact 20% frame; skip GUI for this anchor')
    p.add_argument('--show',action='store_true')
    p.add_argument('--search-ratio',type=float,default=.032)
    p.add_argument('--shift-ratio',type=float,default=.050)
    p.add_argument('--deform-ratio',type=float,default=.030)
    p.add_argument('--edge-min-inliers',type=int,default=7)
    p.add_argument('--edge-threshold',type=float,default=12.)
    p.add_argument('--max-edge-residual-ratio',type=float,default=.011)
    p.add_argument('--min-klt-points',type=int,default=6)
    p.add_argument('--klt-fb-px',type=float,default=2.0)
    p.add_argument('--klt-ransac-px',type=float,default=3.0)
    p.add_argument('--max-fusion-disagreement-ratio',type=float,default=.025,
                   help='If KLT and edge corners disagree more than this fraction of screen diagonal, reject edge fit')
    p.add_argument('--max-klt-steps-without-edge',type=int,default=7,
                   help='How many consecutive frames trusted KLT alone can support')
    p.add_argument('--min-homography-inliers', type=int, default=16)
    p.add_argument('--max-homography-reproj', type=float, default=2.5)
    p.add_argument('--max-perspective-corner-gap-ratio', type=float, default=.035)
    p.add_argument('--edge-support-threshold', type=float, default=.28,
                   help='Fraction of contour samples near gradient edges for reliable KLT-only output')
    p.add_argument('--min-supported-sides', type=int, default=3)
    p.add_argument('--edge-search-px', type=int, default=2)
    p.add_argument('--max-unsupported-frames', type=int, default=1,
                   help='Maximum consecutive frames allowed without sufficient independent contour evidence')
    # Strict validation. Limits are adjustable for faster/closer phone footage.
    p.add_argument('--max-corner-step-px', type=float, default=12.0,
                   help='Maximum displacement of any single corner per adjacent frame')
    p.add_argument('--max-deform-step-px', type=float, default=8.0,
                   help='Maximum relative deformation (after subtracting common translation)')
    p.add_argument('--max-area-change-ratio', type=float, default=.12,
                   help='Maximum screen area fractional change in one frame')
    p.add_argument('--max-fusion-disagreement-px', type=float, default=12.0,
                   help='Maximum disagreement of KLT and edge corner estimates')
    p.add_argument('--max-contour-correction-px', type=float, default=4.5,
                   help='Maximum accepted contour shift from KLT pose (not per-axis)')
    p.add_argument('--max-last-edge-drift-ratio', type=float, default=.18,
                   help='Max drift since last independently edge-confirmed pose')
    p.add_argument('--min-recovery-inliers', type=int, default=12,
                   help='Minimum KLT inliers for a short KLT-only recovery')
    p.add_argument('--min-recovery-inlier-ratio', type=float, default=.5,
                   help='Minimum fraction of KLT inliers for short KLT-only recovery')
    p.add_argument('--min-strong-edge-points', type=int, default=13,
                   help='Each of the four edges needs this many fitted pixels for independent edge confirmation')
    p.add_argument('--min-strong-edge-sides', type=int, default=3,
                   help='Number of sides with independent image gradient support')
    p.add_argument('--max-prediction-drift-ratio', type=float, default=.26,
                   help='How far internal (unpublished) pose may deviate from last confirmed pose')
    p.add_argument('--analysis-scale', type=float, default=.5,
                   help='Tracking analysis image scale (coordinates are saved full resolution)')
    p.add_argument('--min-calibration-steps', type=int, default=15)
    p.add_argument('--max-anchors', type=int, choices=(2,3), default=3)
    p.add_argument('--target-valid-ratio', type=float, default=.98,
                   help='Stop requesting anchors when the valid frame ratio reaches this value')
    p.add_argument('--max-lost-run', type=int, default=3,
                   help='Longest acceptable consecutive lost interval; 0 disables this criterion')
    p.add_argument('--choose-frame', action='store_true',
                   help='Allow typing a different frame within the suggested lost interval')
    p.add_argument('--additional-anchor-json', type=Path, action='append', default=[],
                   help='First JSON: 80% anchor; second JSON: optional third anchor, repeat in order')
    p.add_argument('--overwrite', action='store_true',
                   help='Allow replacing an existing adaptive result, never a baseline v3 result')
    p.add_argument('--interanchor-max-gap-px', type=float, default=45.0,
                   help='Warn and drop conflicting poses above this difference')
    p.add_argument('--interanchor-min-gradient-sides', type=int, default=2,
                   help='Minimum number of independent supported silhouette sides')
    # Per-line thresholds calibrated for the v36 video (full-resolution pixels).
    p.add_argument('--line-search-px', type=float, default=18.0,
                   help='Maximum distance to search for the actual screen border along each line normal')
    p.add_argument('--line-max-correction-px', type=float, default=17.0,
                   help='Maximum perpendicular correction of an individual screen edge')
    p.add_argument('--line-min-coverage', type=float, default=.55,
                   help='Fraction of samples on an edge supported by signed image gradient')
    p.add_argument('--line-gradient', type=float, default=55.,
                   help='Sobel normal gradient threshold for real screen borders')
    p.add_argument('--line-max-step-px', type=float, default=14.0,
                   help='Max movement of any screen border line midpoint in one frame')
    p.add_argument('--line-max-angle-deg', type=float, default=3.2,
                   help='Max change of a screen border line angle in one frame')
    p.add_argument('--line-required-sides', type=int, default=3,
                   help='Number of four independently confirmed screen border lines')
    p.add_argument('--line-max-median-offset-px', type=float, default=4.0,
                   help='Legacy V2 option (V3 uses distributed line support instead)')
    p.add_argument('--line-max-area-ratio', type=float, default=.16,
                   help='Maximum resulting quad area change relative to original prediction')
    p.add_argument('--line-min-third-coverage', type=float, default=.30,
                   help='Minimum border gradient coverage in every third of a line')
    p.add_argument('--line-max-corner-correction-px', type=float, default=22.,
                   help='Reject independently-snapped lines whose intersections move any corner too far')
    p.add_argument('--region-weight',type=float,default=0.,
                   help='Lab side-profile contribution to gradient candidate ranking; 0 disables region mode')
    p.add_argument('--region-near-px',type=float,default=3.,
                   help='Near sampling distance from either side of the line, full-resolution pixels')
    p.add_argument('--region-far-px',type=float,default=7.,
                   help='Far sampling distance from either side of the line, full-resolution pixels')
    p.add_argument('--region-min-score',type=float,default=0.,
                   help='Optional rejection threshold in [0,1]; default soft ranking only')
    p.add_argument('--flow-mode',choices=('side','global'),default='global',
                   help='Side-balanced tracking, or original global feature extraction for ablation')
    p.add_argument('--side-max-points',type=int,default=40)
    p.add_argument('--side-min-fb-points',type=int,default=4)
    p.add_argument('--side-min-fb-ratio',type=float,default=.45)
    p.add_argument('--side-min-inlier-points',type=int,default=3)
    p.add_argument('--side-min-inlier-ratio',type=float,default=.45)
    p.add_argument('--side-min-supported',type=int,choices=(2,3,4),default=2)
    p.add_argument('--fixed-anchor-set',action='store_true',
                   help='Use exactly the supplied anchor JSONs regardless of lost intervals; select final pass')
    p.add_argument('--motion-mode',choices=('legacy','gap','coherent'),default='coherent',
                   help='Legacy 3-frame cap, actual-gap gate, or global/local coherent motion gate')
    p.add_argument('--motion-max-gap',type=int,default=30,
                   help='Maximum gap used for temporal thresholds; longer gaps require reacquisition')
    p.add_argument('--reacquire-gap',type=int,default=4,
                   help='Use an independent current-frame seed after this many frames in coherent mode')
    p.add_argument('--reacquire-min-coverage',type=float,default=.55,
                   help='Per-side minimum independent gradient coverage on reacquisition')
    p.add_argument('--coherent-motion-multiplier',type=float,default=1.5,
                   help='Additional global-motion margin only with four strongly supported sides and low residual')
    p.add_argument('--local-corner-ratio',type=float,default=.015)
    p.add_argument('--local-corner-max-ratio',type=float,default=.07)
    p.add_argument('--local-corner-floor',type=float,default=6.)
    p.add_argument('--local-angle-max-deg',type=float,default=15.)
    p.add_argument('--show-debug',action='store_true',
                   help='Display rejected candidates in the live overlay as well as the saved debug video')
    p.add_argument('--disable-region-recovery',action='store_true')
    p.add_argument('--recovery-search-px',type=float,default=20.)
    p.add_argument('--recovery-tilt-deg',type=float,default=5.)
    p.add_argument('--recovery-reference-gap',type=int,default=30)
    p.add_argument('--recovery-seed-max-px',type=float,default=60.)
    p.add_argument('--recovery-min-sides',type=int,choices=(3,4),default=3)
    p.add_argument('--recovery-min-region-score',type=float,default=.65)
    p.add_argument('--recovery-min-color-support',type=float,default=.60)
    p.add_argument('--recovery-chroma-gradient',type=float,default=20.)
    p.add_argument('--confidence-score-margin',type=float,default=.08,
                   help='Minimum evidence score advantage over distinct competing quads')
    p.add_argument('--confidence-equivalent-px',type=float,default=12.,
                   help='Maximum corner difference for treating refined hypotheses as equivalent')
    p.add_argument('--confidence-min-score',type=float,default=.55,
                   help='Minimum independent combined edge evidence for disagreement recovery')
    p.add_argument('--disable-occlusion-recovery',action='store_true')
    p.add_argument('--occlusion-min-fraction',type=float,default=.25)
    p.add_argument('--occlusion-min-visible-fraction',type=float,default=.35)
    p.add_argument('--occlusion-min-strong-coverage',type=float,default=.65)
    p.add_argument('--occlusion-max-prior-gap',type=int,default=18)
    p.add_argument('--occlusion-max-common-correction-px',type=float,default=35.)
    p.add_argument('--occlusion-max-local-residual-px',type=float,default=6.)
    return p.parse_args()
def size(q):
    return float(np.linalg.norm(np.asarray(q).max(axis=0)-np.asarray(q).min(axis=0)))
def plausible(q, ref, w, h, cfg, steps=1):
    """Conservative adjacent-frame geometry gate. Never skip this after refinement.

    Bound common motion, relative corner deformation, and area independently.
    The pixel limit and size-normalized limit are BOTH enforced.
    """
    q = np.asarray(q, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32)
    if not np.isfinite(q).all() or not E.valid_quad(q, w, h):
        return False, 'invalid_quad', float('nan'), float('nan')
    diag = max(size(ref), 1.)
    delta = q - ref
    shift = float(np.max(np.linalg.norm(delta, axis=1)))
    deform = float(np.max(np.linalg.norm(delta - delta.mean(axis=0), axis=1)))
    allow = max(1, int(steps))
    max_shift = min(cfg.max_corner_step_px, diag * cfg.shift_ratio) * allow
    max_deform = min(cfg.max_deform_step_px, diag * cfg.deform_ratio) * allow
    if shift > max_shift:
        return False, 'shift_exceeded', shift, deform
    if deform > max_deform:
        return False, 'deformation_exceeded', shift, deform
    area = abs(float(cv2.contourArea(q)))
    ref_area = abs(float(cv2.contourArea(ref)))
    if area <= 1. or ref_area <= 1.:
        return False, 'area_invalid', shift, deform
    r = float(cfg.max_area_change_ratio)
    if not (1-r)**allow <= area/ref_area <= (1+r)**allow:
        return False, 'area_change_exceeded', shift, deform
    return True, 'ok', shift, deform

def flow_points(oldgray,newgray,pts,fb_limit):
    """Independent KLT forward/back check for all surviving original edge points."""
    pts=np.asarray(pts,dtype=np.float32).reshape(-1,1,2)
    if len(pts)==0: return np.zeros((0,2),np.float32),np.zeros((0,2),np.float32),np.zeros((0,),bool)
    params=dict(winSize=(21,21),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    nxt,st,_=cv2.calcOpticalFlowPyrLK(oldgray,newgray,pts,None,**params)
    if nxt is None or st is None:
        return pts.reshape(-1,2),pts.reshape(-1,2),np.zeros(len(pts),bool)
    back,sb,_=cv2.calcOpticalFlowPyrLK(newgray,oldgray,nxt,None,**params)
    if back is None or sb is None:
        return pts.reshape(-1,2),nxt.reshape(-1,2),np.zeros(len(pts),bool)
    fb=np.linalg.norm(back.reshape(-1,2)-pts.reshape(-1,2),axis=1)
    valid=(st.ravel()>0)&(sb.ravel()>0)&np.isfinite(nxt.reshape(-1,2)).all(axis=1)&(fb<fb_limit)
    return pts.reshape(-1,2),nxt.reshape(-1,2),valid
def klt_model(prevgray,gray,points,cfg):
    old,new,mask=flow_points(prevgray,gray,points,cfg.klt_fb_px)
    if int(mask.sum())<max(3,cfg.min_klt_points):
        return None,points,int(mask.sum()),0.,'klt_few_points'
    # Affine partial2D preserves parallelism and strongly limits nonphysical shear;
    # a real perspective change is handled in the four-edge branch.
    M,inliers=cv2.estimateAffinePartial2D(old[mask],new[mask],method=cv2.RANSAC,
                        ransacReprojThreshold=cfg.klt_ransac_px,maxIters=1500,confidence=.995)
    if M is None or inliers is None:
        return None,points,int(mask.sum()),0.,'klt_ransac_failed'
    inmask=np.zeros(len(points),bool)
    inmask[np.flatnonzero(mask)[inliers.ravel().astype(bool)]]=True
    n=int(inmask.sum())
    if n<cfg.min_klt_points:
        return None,points,n,float(n/max(1,len(points))),'klt_low_inliers'
    scale=float(np.hypot(M[0,0],M[1,0]))
    if not .94<=scale<=1.06:
        return None,points,n,float(n/len(points)),'klt_implausible_scale'
    # Keep only points consistent with estimated movement; drop drifting patches.
    predicted=cv2.transform(old.reshape(-1,1,2),M).reshape(-1,2)
    updated=new.copy()
    updated[~inmask]=predicted[~inmask]
    return M,updated,n,float(n/len(points)),'ok'
def apply_affine(q,M):
    return cv2.transform(np.asarray(q,dtype=np.float32).reshape(-1,1,2),M).reshape(4,2)
def edge_candidate(gray,pred,cfg):
    diag=size(pred)
    found=[E.find_edge(gray,(pred[i],pred[(i+1)%4]),diag,cfg) for i in range(4)]
    cnt=[int(x[1]) for x in found]
    residual=[float(x[2]) for x in found]
    if any(line is None for line,_,_ in found):return None,cnt,residual,'edge_not_found'
    try: q=E.lines_to_quad([x[0] for x in found])
    except ValueError:return None,cnt,residual,'edge_parallel'
    if not E.valid_quad(q,gray.shape[1],gray.shape[0]):return None,cnt,residual,'edge_invalid_quad'
    return q,cnt,residual,'ok'
def project_edge_points(q):
    return np.array([[q[i]*(1-t)+q[(i+1)%4]*t for t in (.25,.5,.75)] for i in range(4)],dtype=np.float32).reshape(-1,2)
def safe_restart_points(gray,quad,existing):
    """Add textured keypoints near screen edges to support hand-picked 12 points.
    Avoid screen interior to suppress finger motion; no extra manual clicks.
    """
    h,w=gray.shape
    mask=np.zeros((h,w),np.uint8)
    for i in range(4):
        a=tuple(np.rint(quad[i]).astype(int));b=tuple(np.rint(quad[(i+1)%4]).astype(int))
        cv2.line(mask,a,b,255,13)
    if len(existing):
        for p in existing:
            cv2.circle(mask,tuple(np.rint(p).astype(int)),8,0,-1)
    fresh=cv2.goodFeaturesToTrack(gray,maxCorners=50,qualityLevel=.014,minDistance=8,mask=mask,blockSize=5)
    if fresh is None:return existing
    return np.concatenate([np.asarray(existing,dtype=np.float32).reshape(-1,2),fresh.reshape(-1,2)],axis=0)[:80]
def _klt_motion(prevgray, gray, pts, quad, cfg):
    """Estimate affine and planar projective motion from identical tracked features.
    A homography is considered only if correspondences cover several regions of
    the phone, not merely one highly textured patch.  Returns one step motion.
    """
    old, new, ok = flow_points(prevgray, gray, pts, cfg.klt_fb_px)
    ids = np.flatnonzero(ok)
    if len(ids) < cfg.min_klt_points:
        return None, pts, 0, 0., 'few_klt_points', 'none', np.nan
    a, b = old[ids], new[ids]
    # Every point is associated with the actual previous frame.
    affine, ai = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
        ransacReprojThreshold=cfg.klt_ransac_px, maxIters=2000, confidence=.995)
    if affine is None or ai is None:
        return None, pts, 0, 0., 'affine_failed', 'none', np.nan
    amask = ai.ravel().astype(bool)
    na = int(amask.sum())
    if na < cfg.min_klt_points:
        return None, pts, na, na/max(1,len(pts)), 'affine_low_inliers','none',np.nan
    ascale = float(np.hypot(affine[0,0], affine[1,0]))
    if not .94 <= ascale <= 1.06:
        return None, pts, na, na/max(1,len(pts)), 'affine_bad_scale','none',np.nan
    aq = apply_affine(quad, affine)
    best_q, chosen, msk = aq, 'affine', amask
    quality = np.nan
    if len(ids) >= max(cfg.min_homography_inliers, 8):
        H, hi = cv2.findHomography(a, b, cv2.RANSAC, cfg.klt_ransac_px,
                                  maxIters=2000, confidence=.995)
        if H is not None and hi is not None and np.isfinite(H).all():
            hm = hi.ravel().astype(bool)
            nh = int(hm.sum())
            if nh >= cfg.min_homography_inliers:
                # Reject homographies inferred from a tiny cluster of pixels.
                xy = a[hm]
                minxy, maxxy = np.min(quad,axis=0), np.max(quad,axis=0)
                half = (minxy + maxxy)/2
                quadrants = set((int(p[0]>=half[0]),int(p[1]>=half[1])) for p in xy)
                dx = float(np.ptp(xy[:,0])); dy = float(np.ptp(xy[:,1]))
                qspan = np.ptp(quad, axis=0)
                coverage = len(quadrants)>=3 and dx >= qspan[0]*.35 and dy >= qspan[1]*.35
                projected = cv2.perspectiveTransform(xy.reshape(-1,1,2),H).reshape(-1,2)
                err = float(np.median(np.linalg.norm(projected-b[hm],axis=1)))
                hq = cv2.perspectiveTransform(np.asarray(quad,np.float32).reshape(1,4,2),H).reshape(4,2)
                gap = float(np.max(np.linalg.norm(hq-aq,axis=1)))
                # Small genuine perspective may be accepted; wild changes are
                # likely overfitting to moving fingers or background patches.
                if (coverage and err <= cfg.max_homography_reproj and
                    gap <= size(quad)*cfg.max_perspective_corner_gap_ratio and
                    E.valid_quad(np.asarray(hq,np.float32),gray.shape[1],gray.shape[0])):
                    best_q, chosen, msk, quality = hq, 'homography', hm, err
    # Never reintroduce outliers as apparently trusted features.
    # Untrusted points are advanced by the conservative affine movement.
    predicted = cv2.transform(old.reshape(-1,1,2),affine).reshape(-1,2)
    updated = predicted.astype(np.float32)
    updated[ids[msk]] = new[ids[msk]]
    count = int(msk.sum())
    return best_q.astype(np.float32),updated,count,count/max(1,len(pts)),'ok',chosen,quality
def _contour_evidence(gradients, q, radius=3):
    """Independent image-gradient support for each of the four screen sides.
    Uses gradients perpendicular to the predicted border; no known background
    color or screen content required.  A side must have repeated gradient peaks.
    This is a sanity check, not proof that a tracked contour is the phone.
    """
    gx,gy,threshold=gradients
    sides=[]
    for i in range(4):
        p0=np.asarray(q[i],np.float32);p1=np.asarray(q[(i+1)%4],np.float32)
        dv=p1-p0
        length=float(np.linalg.norm(dv))
        if length<15:
            sides.append(0.); continue
        normal=np.array([-dv[1],dv[0]],np.float32)/length
        ts=np.linspace(.12,.88,18,dtype=np.float32)
        loc=p0[None,:]+ts[:,None]*dv[None,:]
        # Look within a narrow band to accommodate several pixel border width.
        vals=[]
        for off in range(-radius,radius+1):
            xyz=loc+off*normal
            mx=xyz[:,0].reshape(1,-1);my=xyz[:,1].reshape(1,-1)
            sx=cv2.remap(gx,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).reshape(-1)
            sy=cv2.remap(gy,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).reshape(-1)
            vals.append(np.abs(sx*normal[0]+sy*normal[1]))
        best=np.max(np.asarray(vals),axis=0)
        sides.append(float(np.mean(best>threshold)))
    return sides
def _refine_translation(gradients, q, limit):
    """Bounded local silhouette correction; never used without side support."""
    best_q=np.asarray(q,np.float32)
    best_s=-1.; best_sides=[0.]*4
    shifts=[-limit,-limit//2,0,limit//2,limit]
    for dx in sorted(set(shifts)):
        for dy in sorted(set(shifts)):
            qq=np.asarray(q,np.float32)+np.array([dx,dy],np.float32)
            sides=_contour_evidence(gradients,qq,radius=2)
            ranked=sorted(sides,reverse=True)
            # robust to a single occluded edge; do not optimize just one edge
            score=float(np.mean(ranked[:3]))
            if score>best_s:
                best_s,best_q,best_sides=score,qq,sides
    return best_q,best_sides
def _edge_support(gray, quad, cfg):
    # Gradient perpendicular to each proposed side is independent from KLT.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    threshold = max(30., float(np.percentile(mag[::8, ::8], 80)))
    gradients=(gx, gy, threshold)
    sides=_contour_evidence(gradients, quad, radius=3)
    return gradients, sides


def _edge_quality(gray, q, counts, residuals, cfg, *, gradients=None):
    if q is None:
        return False,0,'no_edge'
    if min(counts) < cfg.min_strong_edge_points:
        return False,0,'few_edge_points'
    if sum(counts) < cfg.min_strong_edge_points*6:
        return False,0,'weak_edge_coverage'
    if not np.isfinite(residuals).all():
        return False,0,'bad_residual'
    if float(max(residuals)) > min(3.4,size(q)*cfg.max_edge_residual_ratio):
        return False,0,'high_residual'
    if gradients is None:
        gradients,_=_edge_support(gray,q,cfg)
    sides=_contour_evidence(gradients,q,radius=3)
    supported=sum(v >= cfg.edge_support_threshold for v in sides)
    return supported >= cfg.min_strong_edge_sides, supported, 'ok' if supported >= cfg.min_strong_edge_sides else 'weak_contour'




def load_frames_landscape(video, scale):
    """Use original stored video coordinates, not device orientation metadata.
    This is essential for v36: the source has 90-degree rotation metadata.
    """
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise FileNotFoundError(video)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    frames=[]; sizes=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        h,w=frame.shape[:2]
        if not sizes: sizes=[w,h]
        if (w,h)!=tuple(sizes): raise ValueError('Frame dimensions changed')
        resized=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames or fps<=0: raise ValueError('Cannot decode video')
    return frames,fps,sizes


def feature_flow_global(oldgray,gray,q):
    """Constrain optical flow seeds to PHONE BORDER, not the moving fingertip.
    Estimate one rigid/similarity transform from RANSAC inliers.
    """
    mask=np.zeros(oldgray.shape, np.uint8)
    poly=np.rint(q).astype(np.int32)
    cv2.polylines(mask,[poly],True,255,15)
    p=cv2.goodFeaturesToTrack(oldgray,maxCorners=160,qualityLevel=.004,
                              minDistance=3,mask=mask,blockSize=3)
    if p is None or len(p)<12:
        return None,0,0.,'few_keypoints'
    nxt,st,_=cv2.calcOpticalFlowPyrLK(oldgray,gray,p,None,winSize=(19,19),maxLevel=3)
    if nxt is None: return None,0,0.,'optical_flow_failed'
    back,sb,_=cv2.calcOpticalFlowPyrLK(gray,oldgray,nxt,None,winSize=(19,19),maxLevel=3)
    if back is None:return None,0,0.,'backward_flow_failed'
    fb=np.linalg.norm(back-p,axis=2).ravel()
    maskfb=(st.ravel()>0)&(sb.ravel()>0)&np.isfinite(fb)&(fb<1.5)
    a=p.reshape(-1,2)[maskfb];b=nxt.reshape(-1,2)[maskfb]
    if len(a)<10: return None,len(a),0.,'few_fb_points'
    M,ids=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,
                  ransacReprojThreshold=1.5,maxIters=1800,confidence=.995)
    if M is None or ids is None:return None,len(a),0.,'ransac_failed'
    n=int(ids.sum()); ratio=float(n/max(1,len(a)))
    if n<12 or ratio<.48: return None,n,ratio,'weak_ransac'
    sc=float(np.hypot(M[0,0],M[1,0]))
    if not .93<sc<1.07:return None,n,ratio,'bad_scale'
    qp=cv2.transform(q.reshape(1,4,2).astype(np.float32),M).reshape(4,2)
    return qp,n,ratio,'ok'


SIDE_NAMES=('TOP','RIGHT','BOTTOM','LEFT')


def fit_weighted_similarity(a,b,w):
    """Least-squares similarity, with each side contributing comparable total weight."""
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);w=np.asarray(w,np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or len(w)!=len(a):
        return None
    if np.any(w<=0) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(w).all():
        return None
    wa=w/w.sum()
    ca=np.sum(a*wa[:,None],axis=0);cb=np.sum(b*wa[:,None],axis=0)
    x=a-ca;y=b-cb
    den=float(np.sum(wa*np.sum(x*x,axis=1)))
    if den<1e-8:return None
    alpha=float(np.sum(wa*np.sum(x*y,axis=1))/den)
    beta=float(np.sum(wa*(x[:,0]*y[:,1]-x[:,1]*y[:,0]))/den)
    R=np.array([[alpha,-beta],[beta,alpha]])
    t=cb-R@ca
    return np.column_stack([R,t])


def side_point_masks(shape,q):
    """Independent side bands, with overlapping corners excluded from later masks."""
    occupied=np.zeros(shape,np.uint8)
    for j in range(4):
        a=np.asarray(q[j],np.float32);b=np.asarray(q[(j+1)%4],np.float32)
        # Avoid assigning the same corner feature to two distinct sides.
        p=a+.06*(b-a);r=b-.06*(b-a)
        mask=np.zeros(shape,np.uint8)
        cv2.line(mask,tuple(np.rint(p).astype(int)),tuple(np.rint(r).astype(int)),255,15)
        mask[occupied!=0]=0
        occupied|=mask
        yield mask


def feature_flow_side(oldgray,gray,q,cfg,diagnostics=None):
    """Independent detection and FB reliability, global RANSAC and side-balanced refit."""
    detected=np.zeros(4,dtype=int);fb_counts=np.zeros(4,dtype=int)
    inliers=np.zeros(4,dtype=int);usable=np.zeros(4,dtype=bool)
    def finish(pose,n,ratio,reason):
        if diagnostics is not None:
            diagnostics.update(reason=reason,global_inliers=int(n),global_ratio=float(ratio))
            for j,name in enumerate(SIDE_NAMES):
                name=name.lower()
                diagnostics.update({f'{name}_detected':int(detected[j]),
                    f'{name}_fb':int(fb_counts[j]),f'{name}_inliers':int(inliers[j]),
                    f'{name}_fb_ratio':float(fb_counts[j]/max(1,detected[j])),
                    f'{name}_inlier_ratio':float(inliers[j]/max(1,fb_counts[j])),
                    f'{name}_used':int(usable[j])})
        return pose,n,ratio,reason
    points=[];labels=[]
    for j,mask in enumerate(side_point_masks(oldgray.shape,q)):
        p=cv2.goodFeaturesToTrack(oldgray,maxCorners=cfg.side_max_points,qualityLevel=.004,
                                  minDistance=3,mask=mask,blockSize=3)
        if p is None:continue
        p=np.asarray(p,np.float32).reshape(-1,2)
        detected[j]=len(p)
        points.append(p);labels.extend([j]*len(p))
    if sum(detected)<12:return finish(None,0,0.,'few_side_keypoints')
    p=np.concatenate(points,axis=0).reshape(-1,1,2)
    labels=np.asarray(labels,dtype=np.int32)
    nxt,st,_=cv2.calcOpticalFlowPyrLK(oldgray,gray,p,None,winSize=(19,19),maxLevel=3)
    if nxt is None or st is None:return finish(None,0,0.,'optical_flow_failed')
    back,sb,_=cv2.calcOpticalFlowPyrLK(gray,oldgray,nxt,None,winSize=(19,19),maxLevel=3)
    if back is None or sb is None:return finish(None,0,0.,'backward_flow_failed')
    fb=np.linalg.norm(back-p,axis=2).ravel()
    good=(st.ravel()>0)&(sb.ravel()>0)&np.isfinite(fb)&(fb<1.5)&np.isfinite(nxt.reshape(-1,2)).all(axis=1)
    fb_counts[:]=np.bincount(labels[good],minlength=4)
    eligible=(fb_counts>=cfg.side_min_fb_points)&(fb_counts/np.maximum(1,detected)>=cfg.side_min_fb_ratio)
    if int(eligible.sum())<cfg.side_min_supported:
        return finish(None,int(good.sum()),0.,'few_fb_supported_sides')
    good &= eligible[labels]
    a=p.reshape(-1,2)[good];b=nxt.reshape(-1,2)[good];ids_side=labels[good]
    if len(a)<12:return finish(None,len(a),0.,'few_fb_points')
    M,ids=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,
                  ransacReprojThreshold=1.5,maxIters=1800,confidence=.995)
    if M is None or ids is None:return finish(None,0,0.,'ransac_failed')
    consensus=ids.ravel().astype(bool)
    inliers[:]=np.bincount(ids_side[consensus],minlength=4)
    usable[:]=eligible&(inliers>=cfg.side_min_inlier_points)&(inliers/np.maximum(1,fb_counts)>=cfg.side_min_inlier_ratio)
    if int(usable.sum())<cfg.side_min_supported:
        return finish(None,int(consensus.sum()),float(consensus.mean()),'few_ransac_supported_sides')
    keep=consensus&usable[ids_side]
    if int(keep.sum())<12:return finish(None,int(keep.sum()),float(keep.mean()),'few_reliable_inliers')
    # Side-level quality determines total influence; point count does not.
    quality=(fb_counts/np.maximum(1,detected))*(inliers/np.maximum(1,fb_counts))
    weights=quality[ids_side[keep]]/np.maximum(1,inliers[ids_side[keep]])
    refined=fit_weighted_similarity(a[keep],b[keep],weights)
    if refined is None:return finish(None,int(keep.sum()),float(keep.mean()),'side_refit_failed')
    residual=np.linalg.norm(a@refined[:,:2].T+refined[:,2]-b,axis=1)
    consensus=(residual<=1.5)&usable[ids_side]
    inliers[:]=np.bincount(ids_side[consensus],minlength=4)
    usable[:]&=(inliers>=cfg.side_min_inlier_points)&(inliers/np.maximum(1,fb_counts)>=cfg.side_min_inlier_ratio)
    consensus&=usable[ids_side]
    inliers[:]=np.bincount(ids_side[consensus],minlength=4)
    n=int(consensus.sum());ratio=float(n/max(1,len(a)))
    if n<12 or ratio<.48 or int(usable.sum())<cfg.side_min_supported:
        return finish(None,n,ratio,'weak_side_refit')
    scale=float(np.hypot(refined[0,0],refined[1,0]))
    if not .93<scale<1.07:return finish(None,n,ratio,'bad_scale')
    qp=(np.asarray(q,np.float64)@refined[:,:2].T+refined[:,2]).astype(np.float32)
    return finish(qp,n,ratio,'ok_side_balanced')


def feature_flow(oldgray,gray,q,cfg,diagnostics=None):
    if cfg.flow_mode=='global':
        return feature_flow_global(oldgray,gray,q)
    return feature_flow_side(oldgray,gray,q,cfg,diagnostics)


def save_side_diagnostics(path,rows):
    fields=['pass','anchor_frame','frame','direction','reason','global_inliers','global_ratio']
    for name in SIDE_NAMES:
        fields.extend(f'{name.lower()}_{suffix}' for suffix in ('detected','fb','inliers','fb_ratio','inlier_ratio','used'))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def stats_motion(grays,anchor,q0,start,end,scale,cfg):
    """Video-specific calibration from *high-consensus* LK steps only.
    This estimates apparent border movement, not ground-truth corner motion.
    """
    metrics=[]
    for direction in (-1,1):
        pose=q0.copy()
        prev=grays[anchor]
        stop=(start-1 if direction==-1 else end+1)
        for k in range(anchor+direction,stop,direction):
            kp,n,ratio,reason=feature_flow(prev,grays[k],pose,cfg)
            if kp is None:
                prev=grays[k]
                continue
            diff=kp-pose
            mm=float(np.max(np.linalg.norm(diff,axis=1))/scale)
            df=float(np.max(np.linalg.norm(diff-diff.mean(axis=0),axis=1))/scale)
            a0=abs(cv2.contourArea(pose));a1=abs(cv2.contourArea(kp))
            ar=abs(a1/a0-1) if a0>0 else float('inf')
            if n>=20 and ratio>=.6 and mm<25 and df<15 and ar<.2:
                metrics.append((mm,df,ar,n,ratio))
            pose=kp
            prev=grays[k]
    if len(metrics)<15:
        return dict(samples=len(metrics),corner_step_px=12.,deform_step_px=8.,area_change_ratio=.10,
                    median_motion_px=None,p95_motion_px=None,method='insufficient_reliable_steps_fallback')
    motion=np.array(metrics)
    # Safety margin keeps real faster movements; upper bounds prevent learning outlier jumps.
    p95=float(np.percentile(motion[:,0],95));p99=float(np.percentile(motion[:,0],99))
    corner=float(np.clip(max(p95*2.0,p99*1.6),12.,17.))
    df95=float(np.percentile(motion[:,1],95)); deform=float(np.clip(df95*1.9+1.2,4.,12.))
    a95=float(np.percentile(motion[:,2],95)); area=float(np.clip(a95*2.+.02,.035,.14))
    return dict(samples=len(metrics),corner_step_px=round(corner,2),
        deform_step_px=round(deform,2),area_change_ratio=round(area,3),
        median_motion_px=round(float(np.median(motion[:,0])),2),
        p95_motion_px=round(p95,2),p99_motion_px=round(p99,2),
        method='KLT-RANSAC high-consensus border-motion, not ground truth')


def check_geom(q,ref,w,h,cal,scale):
    q=np.asarray(q,dtype=np.float32)
    ref=np.asarray(ref,dtype=np.float32)
    if not E.valid_quad(q,w,h): return False,'invalid_quad',np.nan,np.nan
    delta=(q-ref)/scale
    move=float(np.linalg.norm(delta,axis=1).max())
    deform=float(np.linalg.norm(delta-delta.mean(axis=0),axis=1).max())
    if move>cal['corner_step_px']:return False,'motion_jump',move,deform
    if deform>cal['deform_step_px']:return False,'shape_jump',move,deform
    a0=abs(cv2.contourArea(ref));a1=abs(cv2.contourArea(q))
    if a0<1 or abs(a1/a0-1)>cal['area_change_ratio']:
        return False,'area_jump',move,deform
    return True,'ok',move,deform


def fit_edge(gray,pred,cfg):
    e,c,r,reason=edge_candidate(gray,pred,cfg)
    if e is None: return None,c,r,reason
    if min(c)<cfg.edge_min_inliers or not np.isfinite(r).all() or max(r)>2.:
        return None,c,r,'weak_edges'
    return e,c,r,'ok'


def run_direction(grays,anchor,indices,q0,cfg,cal,scale):
    results={}
    pose=q0.copy()
    prevgray=grays[anchor]
    last_confirmed=pose.copy()
    last_confirmed_idx=anchor
    klt_streak=0
    for fi in indices:
        gray=grays[fi]
        h,w=gray.shape
        diagnostics=dict(pass_=getattr(cfg,'_flow_pass',0),anchor_frame=anchor,frame=fi,
                         direction='forward' if fi>anchor else 'backward')
        diagnostics['pass']=diagnostics.pop('pass_')
        kp,n,ratio,reason_k=feature_flow(prevgray,gray,pose,cfg,diagnostics)
        if cfg.flow_mode=='side' and hasattr(cfg,'_side_flow_rows'):
            cfg._side_flow_rows.append(diagnostics)
        kvalid=False
        if kp is not None:
            kvalid,kwhy,km,kd=check_geom(kp,pose,w,h,cal,scale)
            if not kvalid: reason_k=kwhy
        preds=[kp] if kvalid else []
        preds.append(pose)
        cand=[]
        for i,pred in enumerate(preds):
            eq,counts,res,reason_e=fit_edge(gray,pred,cfg)
            if eq is None: continue
            good,why,motion,deform=check_geom(eq,pose,w,h,cal,scale)
            if not good: continue
            # A detected boundary must also be reasonably near LK and/or the
            # previously verified outline. This avoids a jump onto skin/shadows.
            qd=float(np.max(np.linalg.norm(eq-(kp if kvalid else pose),axis=1))/scale)
            if qd>max(16.,cal['corner_step_px']*2.2):continue
            # Prefer four-sided, low-residual fits near motion estimate.
            score=float(min(counts)*.05+sum(counts)*.01-max(res)*1.2-qd*.06)
            cand.append((score,eq,counts,res,qd,motion,deform))
        cand.sort(reverse=True,key=lambda x:x[0])
        q=None; status='lost'; why='no_verified_edges'; ec=[0]*4;er=[float('nan')]*4
        move=deform=float('nan');gap=float('nan')
        if cand:
            _,q,ec,er,gap,move,deform=cand[0]
            status='tracked';why='edge_verified'
            pose=q.copy();last_confirmed=pose.copy();last_confirmed_idx=fi
            klt_streak=0
        elif kvalid:
            # During partial finger occlusion, LK may be used for short periods
            # only when contour gradient still supports at least two sides.
            _,strength=_edge_support(gray,kp,cfg)
            supported=int(sum(s>=.26 for s in strength))
            drift=float(np.max(np.linalg.norm(kp-last_confirmed,axis=1))/scale)
            if (n>=18 and ratio>=.6 and supported>=2 and drift <max(45.,cal['corner_step_px']*5.)
                and (klt_streak<8 or (supported==4 and n>=35 and ratio>=.8 and klt_streak<50))):
                pose=kp.copy();q=pose.copy();status='recovered';why='KLT_contour_supported'
                klt_streak+=1
                move=float(np.max(np.linalg.norm(q-last_confirmed,axis=1))/scale)
            else:
                why=f'no_edges;KLT_{reason_k};support_{supported}'
                klt_streak+=1
        else:
            klt_streak+=1;why='edge_failed;'+reason_k
        results[fi]=dict(quad=(q.copy() if q is not None else None),status=status,reason=why,
             klt_inliers=n,inlier_ratio=ratio,edge_counts=ec,edge_residuals=er,
             motion_px=move,deform_px=deform,klt_edge_difference_px=gap,
             klt_streak=klt_streak,debug_raw_quad=(kp.copy() if kp is not None else None))
        prevgray=gray
    return results


def _load_anchor_from_file(path, frame_no):
    obj=json.loads(path.read_text(encoding='utf-8'))
    if isinstance(obj, dict) and int(obj.get('anchor_frame',frame_no)) != frame_no:
        raise ValueError(f'Anchor file {path} has a different frame number')
    samples=np.asarray(obj['edge_points'] if isinstance(obj,dict) else obj,dtype=np.float32).reshape(4,3,2)
    q=E.lines_to_quad([E.fit_line(p) for p in samples])
    return q,samples

def _save_anchor(path,fi,quad,samples,frame):
    path.write_text(json.dumps(dict(anchor_frame=fi,
        corners={n:[float(v) for v in q] for n,q in zip(E.NAMES,quad)},
        edge_points=samples.tolist()),indent=2),encoding='utf-8')
    cv2.imwrite(str(path.with_suffix('.jpg')),E.overlay(frame,fi,quad,'anchor'))

def _quad_result(quad,status,reason):
    return dict(quad=quad, status=status, reason=reason,
        klt_inliers=0, inlier_ratio=1.0,edge_counts=[0]*4,edge_residuals=[0.]*4,
        motion_px=0.,deform_px=0.,klt_edge_difference_px=0.,klt_streak=0)

def _supported_count(gray,q,cfg):
    try:
        _,strength=_edge_support(gray,q,cfg)
        return sum(s >= .26 for s in strength)
    except (cv2.error, ValueError, TypeError):
        return 0

def _combine_anchors(grays, early, mid, q_early, q_mid, left, right, cfg, cal, scale):
    """Fuse independently propagated two-anchored tracks, with explicit trust checks.

    The early frame and the original mid anchor are manually verified. Any
    time-weighted fusion is labeled recovered, never falsely edge-confirmed.
    """
    merged={early:_quad_result(q_early.copy(),'anchor','early_anchor'),
            mid:_quad_result(q_mid.copy(),'anchor','mid_anchor')}
    gap_warnings=[]
    # Error of the reverse-only estimate *at the early anchor* is a measurable
    # accumulated bias. Correct it toward zero at the mid anchor, if needed.
    q_backward_early=left.get(early,{}).get('quad')
    bias=(q_early-q_backward_early) if q_backward_early is not None else None
    previous=q_early.copy()
    for fi in range(early+1,mid):
        t=(fi-early)/float(mid-early)
        a=right.get(fi,{}).get('quad')
        b=left.get(fi,{}).get('quad')
        reason=''
        if a is not None and b is not None:
            disagreement=float(np.max(np.linalg.norm(a-b,axis=1))/scale)
            if disagreement > cfg.interanchor_max_gap_px:
                gap_warnings.append((fi,round(disagreement,2)))
                # Neither conflicting estimate is trusted. Preserve BOTH for image-based
                # verification after the ordinary line gate, without propagating either.
                near=a if t<=.5 else b
                r=_quad_result(None,'lost',f'low_confidence_anchor_gap_{disagreement:.1f}px')
                r.update(confidence_gap_px=disagreement,confidence_candidates={
                    'early_anchor':a.copy(),'late_anchor':b.copy()},
                    confidence_anchor_frames=[early,mid],debug_raw_quad=near.copy())
                r['klt_edge_difference_px']=disagreement
                merged[fi]=r
                previous=None
                continue
            else:
                # Blend two independently tracked poses: a is exact near the
                # early anchor; b is exact near the mid anchor.
                q=np.asarray((1-t)*a+t*b,dtype=np.float32)
                reason=f'two_anchor_fusion_gap_{disagreement:.1f}px'
        elif a is not None:
            q=a.copy();reason='early_anchor_track_only'
        elif b is not None:
            q=b.copy()+(1-t)*bias if bias is not None else b.copy()
            reason='mid_anchor_bias_corrected' if bias is not None else 'mid_anchor_track_only'
        else:
            merged[fi]=_quad_result(None,'lost','neither_anchor_reliable')
            closest=right.get(fi,{}) if t<=.5 else left.get(fi,{})
            other=left.get(fi,{}) if t<=.5 else right.get(fi,{})
            candidate=closest.get('debug_raw_quad')
            if candidate is None:candidate=other.get('debug_raw_quad')
            merged[fi]['debug_raw_quad']=candidate
            continue
        q=np.asarray(q,np.float32)
        h,w=grays[fi].shape
        supported=_supported_count(grays[fi],q,cfg)
        shape_valid=E.valid_quad(q,w,h)
        if not shape_valid or supported<cfg.interanchor_min_gradient_sides:
            merged[fi]=_quad_result(None,'lost',f'anchor_fusion_unverified:sides_{supported}')
            merged[fi]['debug_raw_quad']=q.copy()
            continue
        if previous is not None:
            valid,why,m,d=check_geom(q,previous,w,h,cal,scale)
            if not valid:
                # Do not publish a frame that violated motion/shape constraint.
                merged[fi]=_quad_result(None,'lost',f'anchor_fusion_{why}')
                merged[fi]['debug_raw_quad']=q.copy()
                previous=None
                continue
        r=_quad_result(q,'recovered',reason+f';contour_sides_{supported}')
        r['klt_edge_difference_px']=float(np.max(np.linalg.norm(a-b,axis=1))/scale) if a is not None and b is not None else float('nan')
        merged[fi]=r
        previous=q.copy()
    return merged,gap_warnings

# --- V3: spatially distributed, temporally anchored line refinement ---
# --- Region profile: signed Lab contrast on both sides of the candidate line ---
REGION_CHANNEL_WEIGHTS=np.array([.55,1.,1.],dtype=np.float32)


def frame_to_lab(frame,scale):
    resized=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized,cv2.COLOR_BGR2LAB)


def iter_lab_frames(src,start,end,scale):
    """Stream color frames instead of retaining a full second video in RAM."""
    cap=cv2.VideoCapture(str(src))
    if not cap.isOpened(): raise FileNotFoundError(src)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    try:
        for fi in range(end+1):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Cannot decode Lab frame {fi}')
            if fi>=start:yield frame_to_lab(frame,scale)
    finally:
        cap.release()


def region_side_samples(lab,pos,normal,cfg,scale):
    """Sample two narrow bands along each side. +normal points inside TL/TR/BR/BL."""
    h,w=lab.shape[:2]
    inner=[];outer=[]
    valid=np.ones(pos.shape[:-1],dtype=bool)
    for distance in (cfg.region_near_px,cfg.region_far_px):
        d=max(1.,float(distance)*scale)
        for sign,collection in ((1,inner),(-1,outer)):
            xy=pos+sign*d*normal
            x=xy[...,0].astype(np.float32);y=xy[...,1].astype(np.float32)
            valid &= (x>=0)&(x<w-1)&(y>=0)&(y<h-1)
            p=cv2.remap(lab,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            collection.append(p.astype(np.float32))
    return np.mean(inner,axis=0),np.mean(outer,axis=0),valid


def make_region_profile(inner,outer,valid):
    """Reference uses median samples; ambiguous or low contrast sides are disabled."""
    if int(valid.sum())<18:
        return dict(reliable=False,reason='insufficient_samples')
    i=inner[valid];o=outer[valid]
    delta=(i-o)*REGION_CHANNEL_WEIGHTS
    ref=np.median(delta,axis=0)
    magnitude=float(np.linalg.norm(ref))
    scatter=float(np.median(np.linalg.norm(delta-ref,axis=1)))
    agreement=float(np.mean((delta@ref)>0))
    return dict(reliable=bool(magnitude>=8 and agreement>=.6),
                inner=np.median(i,axis=0).tolist(),outer=np.median(o,axis=0).tolist(),
                delta=ref.tolist(),contrast=magnitude,scatter=scatter,agreement=agreement)


def learn_region_profiles(frame,quad,cfg,scale):
    lab=frame_to_lab(frame,scale);q=np.asarray(quad,np.float32)*scale
    profiles=[]
    for j in range(4):
        a,b=q[j],q[(j+1)%4];edge=b-a
        length=float(np.linalg.norm(edge))
        if length<10:
            profiles.append(dict(reliable=False,reason='short_edge'));continue
        normal=np.array([-edge[1],edge[0]],np.float32)/length
        ts=np.linspace(.12,.88,36,dtype=np.float32)
        pos=(a+ts[:,None]*edge)[:,None,:]
        i,o,v=region_side_samples(lab,pos,normal,cfg,scale)
        profiles.append(make_region_profile(i,o,v))
    return profiles


def region_candidate_scores(inner,outer,valid,profile):
    """Return signed inside/outside match, support, and in-bounds coverage per candidate."""
    ref=np.asarray(profile['delta'],np.float32)
    delta=(inner-outer)*REGION_CHANNEL_WEIGHTS
    tolerance=max(12.,.6*profile['contrast'],profile['scatter']+8.)
    similarity=np.exp(-np.linalg.norm(delta-ref,axis=-1)/tolerance)
    # Separate side appearance catches a contrast of the right size but wrong colors.
    a=np.asarray(profile['inner'],np.float32)[1:]
    b=np.asarray(profile['outer'],np.float32)[1:]
    chroma=(np.linalg.norm(inner[...,1:]-a,axis=-1)+
            np.linalg.norm(outer[...,1:]-b,axis=-1))/2
    appearance=np.exp(-chroma/30.)
    strength=np.minimum(1.,np.linalg.norm(delta,axis=-1)/max(8.,.5*profile['contrast']))
    match=(.75*similarity+.25*appearance)*strength
    n=valid.sum(axis=0)
    denominator=np.maximum(n,1)
    score=np.where(valid,match,0.).sum(axis=0)/denominator
    support=(valid&(match>=.5)).sum(axis=0)/denominator
    coverage=valid.mean(axis=0)
    return score,support,coverage


def closest_region_profiles(fi,profiles):
    selected=[]
    for j in range(4):
        usable=[a for a in profiles if profiles[a][j].get('reliable')]
        if not usable:
            selected.append(None);continue
        anchor=min(usable,key=lambda a:(abs(a-fi),a))
        selected.append(dict(profiles[anchor][j],anchor_frame=anchor))
    return selected


def _line_measure_v3(grad, q0, q1, cfg, scale, max_correction=None, lab=None, profile=None):
    """Fit each entire border from signed image gradients, with small line tilt.

    Requires that *several separated portions* of the predicted line have
    consistent image evidence. A single fingerprint, finger, or reflection
    should not be able to pull the full line away from the real screen edge.
    Coordinates are in analysis pixels; reported offsets are original pixels.
    """
    gx,gy=grad
    a=np.asarray(q0,np.float32);b=np.asarray(q1,np.float32)
    edge=b-a
    length=float(np.linalg.norm(edge))
    if length<10: return None,dict(coverage=0.,offset_px=None,tilt_px=None,reason='short_line')
    n=np.array([-edge[1],edge[0]],np.float32)/length
    ts=np.linspace(.12,.88,36,dtype=np.float32)
    base=a[None,:]+ts[:,None]*edge[None,:]
    maxoff=float(cfg.line_search_px if max_correction is None else min(cfg.line_search_px,max_correction))*scale
    offsets=np.arange(-maxoff,maxoff+.001,.5,dtype=np.float32)
    # Limit tilt variation (relative difference across endpoints) to avoid
    # snapping one corner to a different straight edge.
    tilts=np.array([-2.,-1.,0.,1.,2.],dtype=np.float32)*scale
    best=None;best_score=-1e20
    threshold=float(cfg.line_gradient)
    use_region=lab is not None and profile is not None and profile.get('reliable',False) and cfg.region_weight>0
    for tilt in tilts:
        # normal offset at time t: off + (t-.5)*tilt
        displacements=offsets[None,:]+(ts[:,None]-.5)*tilt
        pos=base[:,None,:]+displacements[:,:,None]*n[None,None,:]
        xx=pos[:,:,0].astype(np.float32); yy=pos[:,:,1].astype(np.float32)
        sx=cv2.remap(gx,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        sy=cv2.remap(gy,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        signed=-(sx*n[0]+sy*n[1])
        active=signed>threshold
        coverage=np.mean(active,axis=0)
        # A valid border must be observed in distinct stretches of the line.
        thirds=np.stack([np.mean(active[i*12:(i+1)*12],axis=0) for i in range(3)])
        distributed=np.min(thirds,axis=0)
        magnitude=np.minimum(np.maximum(signed,0),240).mean(axis=0)
        score=90*coverage+0.5*magnitude-7*np.abs(offsets)-3*np.abs(tilt)
        region_scores=region_support=region_coverage=None
        if use_region:
            inner,outer,in_bounds=region_side_samples(lab,pos,n,cfg,scale)
            region_scores,region_support,region_coverage=region_candidate_scores(inner,outer,in_bounds,profile)
            reliable=region_coverage>=.5
            # Soft ranking: region evidence never bypasses the original gradient gate.
            score+=cfg.region_weight*np.where(reliable,region_scores-.5,0.)
            if cfg.region_min_score>0:
                score[reliable&(region_scores<cfg.region_min_score)]=-1e9
        score[(coverage<cfg.line_min_coverage)|(distributed<cfg.line_min_third_coverage)]=-1e9
        i=int(np.argmax(score))
        if score[i]>best_score:
            best_score=float(score[i])
            region_info=dict(region_used=False)
            if use_region and region_coverage[i]>=.5:
                region_info=dict(region_used=True,region_score=round(float(region_scores[i]),4),
                                 region_support=round(float(region_support[i]),4),
                                 region_coverage=round(float(region_coverage[i]),4),
                                 region_anchor=profile['anchor_frame'])
            best=(float(offsets[i]),float(tilt),float(coverage[i]),float(distributed[i]),float(magnitude[i]),region_info)
    if best is None or best_score < -1e8:
        return None,dict(coverage=0.,offset_px=None,tilt_px=None,reason='no_distributed_border')
    off,tilt,cov,distribution,strength,region_info=best
    if abs(off)/scale>cfg.line_max_correction_px:
        return None,dict(coverage=round(cov,3),offset_px=round(off/scale,2),tilt_px=round(tilt/scale,2),reason='correction_too_large')
    a1=a+(off-.5*tilt)*n; b1=b+(off+.5*tilt)*n
    return (a1,b1),dict(coverage=round(cov,3),third_min_coverage=round(distribution,3),
                        offset_px=round(off/scale,2),tilt_px=round(tilt/scale,2),
                        mean_strength=round(strength,1),reason='ok',**region_info)


def verify_and_snap_quad_v3(gray,q,cfg,scale,precomputed_grad=None,lab=None,profiles=None):
    """Confirm >=3 of 4 lines against image, allow only bounded corrections."""
    if q is None:return None,[],'no_pose'
    q=np.asarray(q,np.float32)
    h,w=gray.shape
    if not E.valid_quad(q,w,h): return None,[],'invalid_predicted_quad'
    if precomputed_grad is None:
        blur=cv2.GaussianBlur(gray,(3,3),0)
        grad=(cv2.Sobel(blur,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(blur,cv2.CV_32F,0,1,ksize=3))
    else:grad=precomputed_grad
    lines=[];diagnostics=[];passed=0
    for j in range(4):
        a,b=q[j],q[(j+1)%4]
        snap,info=_line_measure_v3(grad,a,b,cfg,scale,lab=lab,profile=profiles[j] if profiles is not None else None)
        if snap is not None: a,b=snap;passed+=1
        diagnostics.append(info)
        lines.append(E.fit_line(np.asarray([a,b],np.float32)))
    if passed<cfg.line_required_sides:
        return None,diagnostics,f'only_{passed}_of_4_supported'
    try:new=E.lines_to_quad(lines)
    except ValueError:return None,diagnostics,'parallel_lines'
    if not E.valid_quad(new,w,h):return None,diagnostics,'invalid_corrected_quad'
    before=abs(float(cv2.contourArea(q)))
    diff=abs(float(cv2.contourArea(new))/max(before,1.)-1.)
    if diff>cfg.line_max_area_ratio:return None,diagnostics,'correction_area_change'
    max_shift=float(np.max(np.linalg.norm(new-q,axis=1)))/scale
    if max_shift>cfg.line_max_corner_correction_px:
        return None,diagnostics,'corner_correction_exceeded'
    return new.astype(np.float32),diagnostics,'line_verified_v3'


def verify_line_motion(previous,current,cfg,steps=1):
    """Enforce small change in the individual edge's midpoint and direction."""
    previous=np.asarray(previous,np.float32);current=np.asarray(current,np.float32)
    for k in range(4):
        pa,pb=previous[k],previous[(k+1)%4]
        ca,cb=current[k],current[(k+1)%4]
        va=pb-pa;vb=cb-ca
        shift=float(np.linalg.norm((ca+cb-pa-pb)/2))
        angle=abs(float(np.degrees(np.arctan2(va[0]*vb[1]-va[1]*vb[0],np.dot(va,vb)))))
        if shift>cfg.line_max_step_px*steps:return False,f'line_{k+1}_motion_{shift:.1f}px'
        if angle>cfg.line_max_angle_deg*steps:return False,f'line_{k+1}_angle_{angle:.1f}deg'
    return True,'ok'


def signed_angle_deg(a,b):
    return float(np.degrees(np.arctan2(a[0]*b[1]-a[1]*b[0],np.dot(a,b))))


def coherent_motion_metrics(previous,current):
    """Separate rigid/common similarity motion from nonuniform residuals.
    Uses a restrictive global model, not a 4-point homography that fits any quad exactly.
    """
    p=np.asarray(previous,np.float64);q=np.asarray(current,np.float64)
    M=fit_weighted_similarity(p,q,np.ones(4))
    if M is None:return None
    fitted=p@M[:,:2].T+M[:,2]
    corner_residual=np.linalg.norm(q-fitted,axis=1)
    local_angles=[abs(signed_angle_deg(fitted[(i+1)%4]-fitted[i],
                  q[(i+1)%4]-q[i])) for i in range(4)]
    return dict(common_rotation_deg=abs(float(np.degrees(np.arctan2(M[1,0],M[0,0])))),
                centroid_shift_px=float(np.linalg.norm(q.mean(axis=0)-p.mean(axis=0))),
                similarity_scale=float(np.hypot(M[0,0],M[1,0])),
                max_corner_residual_px=float(corner_residual.max()),
                max_local_angle_deg=max(local_angles),
                corner_residuals_px=corner_residual.tolist(),local_angles_deg=local_angles,
                previous_diagonal_px=size(p))


def validate_motion(previous,current,cfg,gap,details):
    """Accept coherent motion over the real time interval, never blind extrapolation."""
    gap=max(1,int(gap));steps=min(gap,cfg.motion_max_gap)
    strong=sum(d.get('reason')=='ok' and d.get('coverage',0)>=cfg.reacquire_min_coverage
               for d in details)
    info=dict(frame_gap=gap,steps_used=steps,strong_sides=int(strong),
              mode=cfg.motion_mode,decision='motion_check',angle_limit_deg=None,
              shift_limit_px=None)
    if cfg.motion_mode=='legacy':
        steps=min(gap,3);info.update(steps_used=steps,angle_limit_deg=cfg.line_max_angle_deg*steps,
                                      shift_limit_px=cfg.line_max_step_px*steps)
        ok,why=verify_line_motion(previous,current,cfg,steps)
        return ok,why,info
    if cfg.motion_mode=='gap':
        info.update(angle_limit_deg=cfg.line_max_angle_deg*steps,shift_limit_px=cfg.line_max_step_px*steps)
        ok,why=verify_line_motion(previous,current,cfg,steps)
        return ok,why,info
    metrics=coherent_motion_metrics(previous,current)
    if metrics is None:return False,'degenerate_common_motion',info
    info.update(metrics)
    # After a long gap, require strong full independent evidence rather than
    # expand temporal limits without bound. Geometry/snap bounds already passed.
    if gap>cfg.motion_max_gap:
        info['decision']='long_gap_reacquire'
        if strong<4:return False,'long_gap_needs_four_strong_sides',info
        return True,'reacquired_after_long_gap',info
    if gap>=cfg.reacquire_gap and strong<cfg.line_required_sides:
        return False,'reacquire_insufficient_edge_support',info
    diagonal=max(1.,metrics['previous_diagonal_px'])
    local_limit=min(max(cfg.local_corner_floor,diagonal*cfg.local_corner_max_ratio),
                    max(cfg.local_corner_floor,diagonal*cfg.local_corner_ratio)*np.sqrt(steps))
    local_angle_limit=min(cfg.local_angle_max_deg,cfg.line_max_angle_deg*np.sqrt(steps))
    info.update(local_corner_limit_px=float(local_limit),local_angle_limit_deg=float(local_angle_limit))
    if metrics['max_corner_residual_px']>local_limit:
        return False,'inconsistent_corner_motion',info
    if metrics['max_local_angle_deg']>local_angle_limit:
        return False,'inconsistent_edge_rotation',info
    # Coherence margin is earned by four independent image-supported sides
    # and small local residuals, not merely by a large raw displacement.
    tight=(strong==4 and metrics['max_corner_residual_px']<=local_limit*.5
           and metrics['max_local_angle_deg']<=local_angle_limit*.5)
    margin=cfg.coherent_motion_multiplier if tight else 1.
    angle_limit=cfg.line_max_angle_deg*steps*margin
    shift_limit=cfg.line_max_step_px*steps*margin
    info.update(coherent_margin=margin,angle_limit_deg=angle_limit,shift_limit_px=shift_limit)
    if metrics['common_rotation_deg']>angle_limit:return False,'excessive_common_rotation',info
    if metrics['centroid_shift_px']>shift_limit:return False,'excessive_common_translation',info
    if abs(np.log(max(metrics['similarity_scale'],1e-8)))>min(.45,.08*np.sqrt(steps)*margin):
        return False,'excessive_common_scale',info
    if gap>=cfg.reacquire_gap:
        info['decision']='gap_reacquire'
        return True,'reacquired_coherent_motion',info
    return True,'coherent_motion',info


def apply_line_verification(outcomes,grays,start,end,cfg,scale,region_frames=None,profiles=None):
    rows=[];previous_quad=None;previous_raw=None;previous_frame=None
    for fi in range(start,end+1):
        lab=next(region_frames) if region_frames is not None else None
        side_profiles=closest_region_profiles(fi,profiles) if lab is not None and profiles else None
        r=outcomes.get(fi)
        if r is None or r.get('quad') is None:
            if r is not None:
                r['motion_debug']=dict(previous_valid_frame=previous_frame,decision='no_prediction')
            rows.append(dict(frame=fi,status='lost',reason='no_prediction',line_info=[]))
            continue
        raw=np.asarray(r['quad'],np.float32).copy()
        gap=max(1,fi-previous_frame) if previous_frame is not None else None
        reacquire=(cfg.motion_mode=='coherent' and gap is not None and gap>=cfg.reacquire_gap)
        if r['status']=='anchor' or previous_quad is None or previous_raw is None or reacquire:
            seed=raw
        else:
            delta=raw-previous_raw
            if float(np.max(np.linalg.norm(delta,axis=1)))/scale > cfg.line_max_step_px*gap*1.5:
                seed=raw
            else:
                seed=previous_quad+delta
                if not E.valid_quad(seed,grays[fi].shape[1],grays[fi].shape[0]):seed=raw
        # Save pre-verification geometry even when it is rejected.
        r['debug_seed']=seed.copy()
        snapped,details,why=verify_and_snap_quad_v3(grays[fi],seed,cfg,scale,lab=lab,profiles=side_profiles)
        motion=dict(previous_valid_frame=previous_frame,frame_gap=gap,decision='image_gate')
        if snapped is not None:
            r['debug_candidate']=snapped.copy()
            if previous_quad is not None and r['status']!='anchor':
                ok,reason,info=validate_motion(previous_quad/scale,snapped/scale,cfg,gap,details)
                motion.update(info)
                if not ok:snapped=None;why=reason
                else:why=reason
            else:
                motion['decision']='manual_anchor' if r['status']=='anchor' else 'first_valid'
        if snapped is None:
            r['quad']=None;r['status']='lost';r['reason']='line_v3_gate:'+why
            motion['accepted']=False
        else:
            r['quad']=snapped
            previous_quad=snapped.copy();previous_raw=raw.copy();previous_frame=fi
            r['reason']+=';line_verified_v3'
            if cfg.motion_mode!='legacy' and why!='line_verified_v3':r['reason']+=';'+why
            motion['accepted']=True
        motion['motion_reason']=why
        r['motion_debug']=motion
        rows.append(dict(frame=fi,status=r['status'],reason=r['reason'],line_info=details))
    return rows


def save_motion_diagnostics(path,outcomes,start,end,scale):
    fields=['frame','status','reason','previous_valid_frame','frame_gap','steps_used','decision',
            'mode','accepted','motion_reason','strong_sides','common_rotation_deg','centroid_shift_px',
            'similarity_scale','max_corner_residual_px','max_local_angle_deg','local_corner_limit_px',
            'local_angle_limit_deg','coherent_margin','angle_limit_deg','shift_limit_px',
            'seed_quad','rejected_candidate_quad','raw_klt_quad']
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i in range(start,end+1):
            r=outcomes[i];info=r.get('motion_debug',{})
            row={k:info.get(k) for k in fields}
            row.update(frame=i,status=r['status'],reason=r['reason'])
            for k,source in [('seed_quad','debug_seed'),('rejected_candidate_quad','debug_candidate'),('raw_klt_quad','debug_raw_quad')]:
                q=r.get(source)
                if k=='rejected_candidate_quad' and r['status']!='lost':q=None
                row[k]=json.dumps((np.asarray(q)/scale).round(3).tolist()) if q is not None else ''
            writer.writerow(row)


def dashed_quad(image,q,color=(0,0,255)):
    if q is None:return
    q=np.asarray(q,float)
    if q.shape!=(4,2) or not np.isfinite(q).all():return
    for i in range(4):
        a,b=q[i],q[(i+1)%4];length=float(np.linalg.norm(b-a))
        if length<1:continue
        for k in np.arange(0,min(length,10000),14):
            p=a+(k/length)*(b-a);r=a+(min(k+8,length)/length)*(b-a)
            pp=tuple(np.clip(np.rint(p),-100000,100000).astype(int))
            rr=tuple(np.clip(np.rint(r),-100000,100000).astype(int))
            cv2.line(image,pp,rr,color,2,cv2.LINE_AA)


def debug_overlay(vis,r,scale):
    image=vis.copy()
    if r['status']=='lost':
        seed=r.get('debug_seed')
        candidate=r.get('debug_candidate')
        if seed is not None:
            dashed_quad(image,seed/scale,(255,120,0))
        if candidate is not None:
            dashed_quad(image,candidate/scale,(0,0,255))
            label='RED: rejected snapped quad | BLUE: seed'
        elif seed is not None:
            label='BLUE: rejected seed (no verified snapped quad)'
        elif r.get('debug_raw_quad') is not None:
            dashed_quad(image,r['debug_raw_quad']/scale,(0,0,255))
            label='RED: rejected raw candidate'
        else:label='No candidate available'
        cv2.putText(image,label,(12,80),cv2.FONT_HERSHEY_SIMPLEX,.62,(0,0,240),2,cv2.LINE_AA)
    info=r.get('motion_debug',{})
    if info.get('frame_gap') is not None:
        label=f"gap={info['frame_gap']} | {info.get('decision','')} | {info.get('motion_reason','')}"
        cv2.putText(image,label,(12,106),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,0,200),2,cv2.LINE_AA)
    return image


def save_line_diagnostics(path,line_rows):
    keys=['frame','status','reason']
    for i in range(4):
        keys+= [f'line_{i+1}_coverage',f'line_{i+1}_offset_px',f'line_{i+1}_third_min_coverage',f'line_{i+1}_tilt_px',f'line_{i+1}_mean_strength',f'line_{i+1}_reason']+[f'line_{i+1}_{k}' for k in ('region_used','region_score','region_support','region_coverage','region_anchor')]
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in line_rows:
            obj={k:r[k] for k in ('frame','status','reason')}
            for i,part in enumerate(r['line_info']):
                for src,dst in [('coverage','coverage'),('offset_px','offset_px'),
                                ('third_min_coverage','third_min_coverage'),('tilt_px','tilt_px'),
                                ('mean_strength','mean_strength'),('reason','reason')]+[(k,k) for k in ('region_used','region_score','region_support','region_coverage','region_anchor')]:
                    obj[f'line_{i+1}_{dst}']=part.get(src)
            w.writerow(obj)

def lost_intervals(outcomes, start, end):
    """Inclusive contiguous lost intervals, sorted by frame number."""
    runs=[]; first=None
    for fi in range(start,end+1):
        r=outcomes.get(fi)
        lost=r is None or r.get('quad') is None or r.get('status')=='lost'
        if lost and first is None:
            first=fi
        if not lost and first is not None:
            runs.append((first,fi-1));first=None
    if first is not None:
        runs.append((first,end))
    return runs


def pass_metrics(outcomes,start,end,anchors,cfg):
    runs=lost_intervals(outcomes,start,end)
    total=end-start+1
    lost=sum(b-a+1 for a,b in runs)
    longest=max((b-a+1 for a,b in runs),default=0)
    ratio=(total-lost)/total
    counts=Counter(outcomes.get(i,{}).get('status','lost') for i in range(start,end+1))
    return dict(anchor_frames=sorted(anchors),anchor_count=len(anchors),
                total=total,valid=total-lost,lost=lost,valid_ratio=ratio,
                longest_lost_run=longest,lost_intervals=[list(x) for x in runs],
                counts=dict(counts),
                region_recovered=sum(r.get('recovery_method')=='region_recovered' for r in outcomes.values()),
                occlusion_inferred=sum(bool(r.get('occlusion_inferred')) for r in outcomes.values()),
                occlusion_mask_used=sum(bool(r.get('occlusion_mask_used')) for r in outcomes.values()),
                low_confidence_detected=sum('confidence_candidates' in r for r in outcomes.values()),
                low_confidence_resolved=sum(bool(r.get('confidence_resolved')) for r in outcomes.values()),
                low_confidence_unresolved=sum('confidence_candidates' in r and not r.get('confidence_resolved') for r in outcomes.values()),
                target_met=(ratio>=cfg.target_valid_ratio and
                            (cfg.max_lost_run==0 or longest<=cfg.max_lost_run)))


def select_lost_frame(runs, anchors):
    """Choose the midpoint of the longest lost interval, excluding used anchors."""
    used=set(anchors)
    for a,b in sorted(runs,key=lambda x:(-(x[1]-x[0]+1),x[0])):
        center=(a+b)/2
        options=[i for i in range(a,b+1) if i not in used]
        if options:
            return min(options,key=lambda i:(abs(i-center),i)),(a,b)
    return None,None


# --- LOST-only independent local recovery; original valid quads are frozen. ---
def recovery_segment_profile(inner,outer,valid):
    if int(valid.sum())<6:return dict(reliable=False)
    i=inner[valid];o=outer[valid]
    delta=(i-o)*REGION_CHANNEL_WEIGHTS;ref=np.median(delta,axis=0)
    magnitude=float(np.linalg.norm(ref))
    scatter=float(np.median(np.linalg.norm(delta-ref,axis=1)))
    agreement=float(np.mean(delta@ref>0))
    return dict(reliable=bool(magnitude>=8 and agreement>=.6),inner=np.median(i,axis=0).tolist(),
                outer=np.median(o,axis=0).tolist(),delta=ref.tolist(),
                contrast=magnitude,scatter=scatter,agreement=agreement)


def learn_recovery_profiles(lab,q,cfg,scale):
    """q is in analysis pixels; independent 3-segment profiles for each side."""
    q=np.asarray(q,np.float32);out=[]
    for j in range(4):
        a,b=q[j],q[(j+1)%4];v=b-a;length=float(np.linalg.norm(v))
        if length<10:
            out.append([{'reliable':False} for _ in range(3)]);continue
        n=np.array([-v[1],v[0]],np.float32)/length
        t=np.linspace(.12,.88,36,dtype=np.float32)
        p=(a+t[:,None]*v)[:,None,:]
        inner,outer,valid=region_side_samples(lab,p,n,cfg,scale)
        out.append([recovery_segment_profile(inner[k*12:(k+1)*12],outer[k*12:(k+1)*12],
                                             valid[k*12:(k+1)*12]) for k in range(3)])
    return out


def recovery_profiles_for_frame(fi,refs,profiles):
    result=[]
    for j in range(4):
        row=[]
        for k in range(3):
            usable=[r for r in refs if r in profiles and profiles[r][j][k].get('reliable')]
            ref=min(usable,key=lambda r:(abs(r-fi),r)) if usable else None
            row.append(profiles[ref][j][k] if ref is not None else None)
        result.append(row)
    return result


def recovery_gradients(gray,lab):
    def sobel(im):
        im=cv2.GaussianBlur(im,(3,3),0)
        return (cv2.Sobel(im,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(im,cv2.CV_32F,0,1,ksize=3))
    return sobel(gray),sobel(lab[:,:,1]),sobel(lab[:,:,2])


def skin_like_lab(inner):
    """Conservative warm chroma heuristic, not a general skin classifier."""
    x=np.asarray(inner,dtype=np.float32)
    return ((x[...,0]>=45)&(x[...,0]<=250)&(x[...,1]>=130)&(x[...,1]<=175)&
            (x[...,2]>=135)&(x[...,2]<=190))


def possible_occlusion(inner,valid,profiles):
    """A skin-like sample is occlusion evidence only when it differs from a
    reliable, normally non-skin-like screen-interior reference at that segment."""
    mask=np.zeros(valid.shape,dtype=bool)
    for k,profile in enumerate(profiles):
        if profile is None:continue
        reference=np.asarray(profile['inner'],np.float32)
        if skin_like_lab(reference):continue
        sl=slice(k*12,(k+1)*12)
        sample=inner[sl]
        difference=np.linalg.norm(sample[...,1:]-reference[1:],axis=-1)
        mask[sl]=valid[sl]&skin_like_lab(sample)&(difference>=16.)
    return mask


def line_visibility(lab,a,b,profiles,cfg,scale):
    a,b=np.asarray(a,np.float32),np.asarray(b,np.float32)
    v=b-a;length=float(np.linalg.norm(v))
    if length<1:return np.zeros(36,bool),np.zeros(36,bool)
    n=np.array([-v[1],v[0]],np.float32)/length
    ts=np.linspace(.12,.88,36,dtype=np.float32)
    pos=(a+ts[:,None]*v)[:,None,:]
    inner,outer,valid=region_side_samples(lab,pos,n,cfg,scale)
    hidden=possible_occlusion(inner,valid,profiles)
    return valid[:,0],hidden[:,0]


def recover_local_line(grad,lab,a,b,profiles,cfg,scale,occlusion=False):
    """Search line offsets and tilts with independent luminance OR chroma support."""
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32);v=b-a
    length=float(np.linalg.norm(v))
    if length<10:return None,dict(reason='short_line')
    normal=np.array([-v[1],v[0]],np.float32)/length
    ts=np.linspace(.12,.88,36,dtype=np.float32)
    base=a+ts[:,None]*v
    radius=cfg.recovery_search_px*scale
    offsets=np.arange(-radius,radius+.001,max(.5,scale),dtype=np.float32)
    # Ensure zero remains a candidate even with fractional analysis scale.
    offsets=np.unique(np.append(offsets,np.float32(0.)))
    tilts=np.tan(np.radians(np.linspace(-cfg.recovery_tilt_deg,cfg.recovery_tilt_deg,5)))*length
    best=None;best_score=-1e20
    for tilt in tilts:
        pos=base[:,None,:]+(offsets[None,:]+(ts[:,None]-.5)*tilt)[:,:,None]*normal
        x=pos[...,0].astype(np.float32);y=pos[...,1].astype(np.float32)
        def projected(pair):
            gx,gy=pair
            sx=cv2.remap(gx,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            sy=cv2.remap(gy,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            return sx*normal[0]+sy*normal[1]
        l=-projected(grad[0]);chroma=np.hypot(projected(grad[1]),projected(grad[2]))
        gray_active=l>cfg.line_gradient
        gray_cov=gray_active.mean(axis=0)
        gray_third=np.stack([gray_active[k*12:(k+1)*12].mean(axis=0) for k in range(3)]).min(axis=0)
        gray_ok=(gray_cov>=cfg.line_min_coverage)&(gray_third>=cfg.line_min_third_coverage)
        lab_scores=[];lab_support=[];segment_ok=[]
        hidden=np.zeros(gray_active.shape,dtype=bool)
        visible_fraction=np.ones_like(gray_cov)
        if occlusion or any(p is not None for p in profiles):
            inner,outer,valid=region_side_samples(lab,pos,normal,cfg,scale)
            if occlusion:
                hidden=possible_occlusion(inner,valid,profiles)
                visible=valid&~hidden
                vcount=visible.sum(axis=0)
                visible_fraction=vcount/36.
                active=gray_active&visible
                gray_cov=active.sum(axis=0)/np.maximum(vcount,1)
                # At least two spatially separated thirds must contain real image support.
                good_thirds=np.zeros_like(vcount)
                for k in range(3):
                    sl=slice(k*12,(k+1)*12)
                    vn=visible[sl].sum(axis=0);an=active[sl].sum(axis=0)
                    good_thirds+=(vn>=4)&(an/np.maximum(vn,1)>=cfg.line_min_third_coverage)
                gray_ok=(visible_fraction>=cfg.occlusion_min_visible_fraction)&(gray_cov>=cfg.line_min_coverage)&(good_thirds>=2)
                valid=visible
            for k,profile in enumerate(profiles):
                if profile is None:continue
                sl=slice(k*12,(k+1)*12)
                score,support,cov=region_candidate_scores(inner[sl],outer[sl],valid[sl],profile)
                if occlusion:
                    count=valid[sl].sum(axis=0)
                    chroma_cov=((chroma[sl]>=cfg.recovery_chroma_gradient)&valid[sl]).sum(axis=0)/np.maximum(count,1)
                    coverage_ok=count>=4
                else:
                    chroma_cov=(chroma[sl]>=cfg.recovery_chroma_gradient).mean(axis=0)
                    coverage_ok=cov>=.75
                passed=(score>=cfg.recovery_min_region_score)&(support>=cfg.recovery_min_color_support)&coverage_ok&(chroma_cov>=.5)
                lab_scores.append(score);lab_support.append(support);segment_ok.append(passed)
        if lab_scores:
            region_score=np.mean(lab_scores,axis=0);region_support=np.mean(lab_support,axis=0)
            color_count=np.sum(segment_ok,axis=0)
            color_ok=(color_count>=2)&(region_score>=cfg.recovery_min_region_score)
        else:
            region_score=np.zeros_like(gray_cov);region_support=np.zeros_like(gray_cov)
            color_count=np.zeros_like(gray_cov);color_ok=np.zeros_like(gray_ok)
        # Color may create a new candidate even when the luminance gate fails.
        eligible=gray_ok|color_ok
        if occlusion:eligible &= visible_fraction>=cfg.occlusion_min_visible_fraction
        evidence=np.maximum(gray_cov,np.where(color_ok,region_support,0))
        score=90*evidence+30*region_score+10*color_count/3-1.8*np.abs(offsets)/scale-.35*abs(tilt)/scale
        if occlusion:score-=25*hidden.mean(axis=0)
        score=np.where(eligible,score,-1e10)
        idx=int(np.argmax(score))
        if score[idx]>best_score:
            best_score=float(score[idx])
            off=float(offsets[idx])
            p=a+(off-.5*tilt)*normal;q=b+(off+.5*tilt)*normal
            kind='gray+color' if gray_ok[idx] and color_ok[idx] else ('gray' if gray_ok[idx] else 'color')
            best=(p,q,dict(reason='ok',kind=kind,coverage=float(evidence[idx]),
                 gray_coverage=float(gray_cov[idx]),region_score=float(region_score[idx]),
                 color_segments=int(color_count[idx]),offset_px=off/scale,
                 tilt_px=float(tilt)/scale,score=best_score,
                 visible_fraction=float(visible_fraction[idx]),occlusion_fraction=float(hidden[:,idx].mean())))
    if best is None or best_score<-1e8:return None,dict(reason='no_independent_edge')
    return best[:2],best[2]


def recover_local_quad(gray,lab,seed,profiles,cfg,scale,grad=None):
    """Refit independently supported sides; at most one side remains geometric inference."""
    h,w=gray.shape
    if not E.valid_quad(seed,w,h):return None,[], 'invalid_seed'
    if grad is None:grad=recovery_gradients(gray,lab)
    lines=[];details=[]
    for j in range(4):
        a,b=seed[j],seed[(j+1)%4]
        edge,info=recover_local_line(grad,lab,a,b,profiles[j],cfg,scale)
        if edge is None:
            info=dict(info,kind='seed_inferred',coverage=0.)
        else:a,b=edge
        details.append(info)
        lines.append(E.fit_line(np.asarray([a,b],np.float32)))
    supported=sum(d.get('reason')=='ok' for d in details)
    if supported<cfg.recovery_min_sides:return None,details,'insufficient_independent_sides'
    try:q=E.lines_to_quad(lines)
    except ValueError:return None,details,'parallel_lines'
    if not E.valid_quad(q,w,h):return None,details,'invalid_recovered_quad'
    a0=abs(float(cv2.contourArea(seed)));a1=abs(float(cv2.contourArea(q)))
    if abs(a1/max(a0,1.)-1)>cfg.line_max_area_ratio:return None,details,'recovery_area_change'
    if float(np.max(np.linalg.norm(q-seed,axis=1)))/scale>cfg.line_max_corner_correction_px:
        return None,details,'recovery_corner_correction'
    return q.astype(np.float32),details,'ok'


def line_from_points(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    v=b-a
    norm=float(np.linalg.norm(v))
    if norm<1e-6:raise ValueError('degenerate line')
    return (a,v/norm)


def infer_missing_line(prior,lines,missing,cfg,scale):
    """Fit a bounded common similarity transform to three observed side lines.
    A three-line observation cannot determine arbitrary projective geometry.
    Preserve the prior perspective and infer only the unobserved line."""
    p=np.asarray(prior,float)
    center=p.mean(axis=0)
    angles=[]
    for j,line in enumerate(lines):
        if j==missing:continue
        v=p[(j+1)%4]-p[j]
        d=line[1].copy()
        if np.dot(v,d)<0:d=-d
        angles.append(signed_angle_deg(v,d))
    angle=float(np.median(angles))
    if abs(angle)>10 or max(abs(x-angle) for x in angles)>5:
        return None,'prior_line_orientation_inconsistent'
    c,sn=np.cos(np.radians(angle)),np.sin(np.radians(angle))
    R=np.array([[c,-sn],[sn,c]])
    x=(p-center)@R.T
    A=[];y=[]
    for j,line in enumerate(lines):
        if j==missing:continue
        pt,d=line
        n=np.array([-d[1],d[0]])
        m=(x[j]+x[(j+1)%4])/2
        A.append([n[0],n[1],float(n@m)])
        y.append(float(n@(pt-center)))
    A=np.asarray(A);y=np.asarray(y)
    # Normalize the scale column, so the condition check is dimensionless.
    diag=max(size(p),1.)
    A[:,2]/=diag
    if np.linalg.cond(A)>35:return None,'prior_fit_ill_conditioned'
    try:u=np.linalg.solve(A,y)
    except np.linalg.LinAlgError:return None,'prior_fit_singular'
    zoom=float(u[2]/diag)
    if not .85<=zoom<=1.15:return None,'prior_scale_out_of_range'
    transformed=center+u[:2]+zoom*x
    if float(np.max(np.linalg.norm(transformed-p,axis=1)))/scale>cfg.recovery_seed_max_px:
        return None,'prior_shift_out_of_range'
    return line_from_points(transformed[missing],transformed[(missing+1)%4]),'ok'


def occlusion_recover_quad(gray,lab,seed,prior,profiles,cfg,scale,grad,refs,fi):
    h,w=gray.shape
    if not E.valid_quad(seed,w,h):return None,[],'invalid_seed'
    lines=[];details=[]
    for j in range(4):
        a,b=seed[j],seed[(j+1)%4]
        edge,info=recover_local_line(grad,lab,a,b,profiles[j],cfg,scale,occlusion=True)
        if edge is None:
            valid,hidden=line_visibility(lab,a,b,profiles[j],cfg,scale)
            info=dict(info,kind='not_detected',coverage=0.,occlusion_fraction=float(hidden.mean()))
            lines.append(None)
        else:lines.append(line_from_points(*edge))
        details.append(info)
    missing=[j for j,line in enumerate(lines) if line is None]
    if len(missing)>1:return None,details,'occlusion_insufficient_three_sides'
    if any(d['coverage']<cfg.occlusion_min_strong_coverage for d in details if d['reason']=='ok'):
        return None,details,'occlusion_weak_visible_edges'
    if missing:
        j=missing[0]
        # Inferred side requires close independent reference in BOTH directions.
        if len(refs)!=2 or max(abs(fi-ref) for ref in refs)>cfg.occlusion_max_prior_gap:
            return None,details,'occlusion_missing_close_bilateral_prior'
        if not E.valid_quad(prior,w,h):return None,details,'invalid_prior'
        new,why=infer_missing_line(prior,lines,j,cfg,scale)
        if new is None:return None,details,why
        lines[j]=new
    try:q=E.lines_to_quad(lines)
    except ValueError:return None,details,'occlusion_parallel_lines'
    if not E.valid_quad(q,w,h):return None,details,'occlusion_invalid_quad'
    if missing:
        # Verify skin-like material at the inferred boundary, not just at the seed.
        j=missing[0];a,b=q[j],q[(j+1)%4]
        valid,hidden=line_visibility(lab,a,b,profiles[j],cfg,scale)
        if hidden.mean()<cfg.occlusion_min_fraction or valid.mean()<.8:
            return None,details,'occlusion_not_confirmed_at_inferred_line'
        # Check remaining visible samples at the predicted line without snapping.
        v=b-a;n=np.array([-v[1],v[0]],np.float32)/np.linalg.norm(v)
        ts=np.linspace(.12,.88,36,dtype=np.float32);pos=a+ts[:,None]*v
        x=pos[:,0,None].astype(np.float32);y=pos[:,1,None].astype(np.float32)
        gx,gy=grad[0]
        signed=-(cv2.remap(gx,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)[:,0]*n[0]+
                 cv2.remap(gy,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)[:,0]*n[1])
        visible=valid&~hidden
        visible_cov=float((signed[visible]>=cfg.line_gradient).mean()) if visible.any() else 0.
        if visible.sum()>=8 and visible_cov<.35:
            return None,details,'inferred_line_visible_evidence_contradicts'
        # Three sides verified, this side explicitly inferred; no fake independent support.
        details[j].update(kind='occlusion_inferred',reason='inferred',coverage=0.,
                          occlusion_fraction=float(hidden.mean()),visible_fraction=float(visible.mean()),
                          visible_gradient_coverage=visible_cov)
    before=abs(float(cv2.contourArea(seed)));after=abs(float(cv2.contourArea(q)))
    if abs(after/max(before,1.)-1)>cfg.line_max_area_ratio:
        return None,details,'occlusion_area_change'
    if missing:
        # Bound predicted shape as well as candidate shape; no unrestricted homography.
        pm=coherent_motion_metrics(prior/scale,q/scale)
        if pm is None or pm['max_corner_residual_px']>cfg.occlusion_max_local_residual_px or pm['max_local_angle_deg']>5:
            return None,details,'occlusion_prior_shape_inconsistent'
    shift=float(np.max(np.linalg.norm(q-seed,axis=1)))/scale
    if shift>cfg.line_max_corner_correction_px:
        metrics=coherent_motion_metrics(seed/scale,q/scale)
        if (metrics is None or shift>cfg.occlusion_max_common_correction_px or
            metrics['max_corner_residual_px']>cfg.occlusion_max_local_residual_px or
            metrics['max_local_angle_deg']>5 or metrics['common_rotation_deg']>8):
            return None,details,'occlusion_noncoherent_corner_correction'
        for d in details:d['coherent_correction_px']=shift
    return q.astype(np.float32),details,'ok'


def recovery_reference_plan(outcomes,start,end,cfg):
    """Only original verified frames can be references, never newly recovered ones."""
    trusted={i:r['quad'].copy() for i,r in outcomes.items() if r.get('quad') is not None and r['status']!='lost'}
    plan={}
    before=None;after=None;nexts={}
    for i in range(end,start-1,-1):
        if i in trusted:after=i
        else:nexts[i]=after
    for i in range(start,end+1):
        if i in trusted:before=i;continue
        refs=[j for j in (before,nexts.get(i)) if j is not None and abs(i-j)<=cfg.recovery_reference_gap]
        plan[i]=refs
    return trusted,plan


def recovery_seed(trusted,refs,fi):
    if len(refs)==2:
        a,b=refs;t=(fi-a)/float(b-a)
        return ((1-t)*trusted[a]+t*trusted[b]).astype(np.float32)
    return trusted[refs[0]].copy()


def confidence_evidence(details):
    """Comparable absolute image evidence in [0,1], independent of seed displacement."""
    values=[]
    for side in details:
        if side.get('reason')!='ok':
            values.append(0.);continue
        coverage=float(side.get('coverage',0.))
        # Color evidence is optional but contributes when a reference profile exists.
        region=float(side.get('region_score',0.))
        values.append(.65*coverage+.35*region)
    return float(sum(values)/4.)


def choose_confidence_candidate(candidates,cfg,scale):
    """Reject a winner if a materially different hypothesis has similar evidence."""
    if not candidates:return None,'no_verified_candidate'
    ordered=sorted(candidates,key=lambda x:x[0],reverse=True)
    best=ordered[0]
    if best[0]<cfg.confidence_min_score:return None,'weak_absolute_evidence'
    for other in ordered[1:]:
        distance=float(np.max(np.linalg.norm(best[1]-other[1],axis=1)))/scale
        if distance>cfg.confidence_equivalent_px and best[0]-other[0]<cfg.confidence_score_margin:
            return None,'ambiguous_competing_candidates'
    return best,'verified'


def recover_lost_frames(outcomes,grays,start,end,cfg,scale,src):
    trusted,plan=recovery_reference_plan(outcomes,start,end,cfg)
    refs_needed={j for refs in plan.values() for j in refs}
    if not plan:return
    if not refs_needed:
        for fi in plan:outcomes[fi]['recovery_debug']=dict(result='no_nearby_reference',references=[],original_reason=outcomes[fi]['reason'])
        return
    profiles={}
    # Build a compact cache only for trusted frames adjacent to lost intervals.
    frames=iter_lab_frames(src,start,end,scale)
    try:
        for fi,lab in zip(range(start,end+1),frames):
            if fi in refs_needed:profiles[fi]=learn_recovery_profiles(lab,trusted[fi],cfg,scale)
    finally:frames.close()
    frames=iter_lab_frames(src,start,end,scale)
    try:
        for fi,lab in zip(range(start,end+1),frames):
            if fi not in plan:continue
            r=outcomes[fi];refs=plan[fi]
            diag=dict(result='no_nearby_reference',references=refs,original_reason=r['reason'])
            r['recovery_debug']=diag
            if not refs:continue
            temporal=recovery_seed(trusted,refs,fi)
            contested='confidence_candidates' in r
            seeds=[('temporal_reference',temporal)]
            # A disagreement must evaluate both original estimates, not just the nearer one.
            seed_sources=(r['confidence_candidates'].items() if contested else
                          ((key,r.get(key)) for key in ('debug_candidate','debug_seed','debug_raw_quad')))
            for key,raw in seed_sources:
                if raw is None:continue
                raw=np.asarray(raw,np.float32)
                if raw.shape!=(4,2) or not np.isfinite(raw).all():continue
                d=float(np.max(np.linalg.norm(raw-temporal,axis=1)))/scale
                if (contested or d<=cfg.recovery_seed_max_px) and not any(np.allclose(raw,s,atol=1.) for _,s in seeds):
                    seeds.append((key,raw))
                if not contested and len(seeds)>=2:break
            local_profiles=recovery_profiles_for_frame(fi,refs,profiles)
            grad=recovery_gradients(grays[fi],lab)
            best=None;attempts=[];confidence_candidates=[]
            for name,seed in seeds:
                q,details,reason=recover_local_quad(grays[fi],lab,seed,local_profiles,cfg,scale,grad)
                info=dict(seed=name,reason=reason,sides=details)
                attempts.append(info)
                if contested and not cfg.disable_occlusion_recovery and (q is None or sum(d.get('reason')=='ok' for d in details)<4):
                    info['fallback_attempted']=True
                    if q is not None:info['reason']='confidence_requires_four_sides'
                    q,details,reason=occlusion_recover_quad(grays[fi],lab,seed,temporal,local_profiles,cfg,scale,grad,refs,fi)
                    info=dict(seed=name,reason=reason,sides=details,method='occlusion_fallback')
                    attempts.append(info)
                if q is None:continue
                if contested:
                    info['candidate_quad']=(q/scale).round(3).tolist()
                    info['evidence_score']=confidence_evidence(details)
                    observed=sum(d.get('reason')=='ok' for d in details)
                    inferred=sum(d.get('kind')=='occlusion_inferred' for d in details)
                    if observed<4 and not (observed==3 and inferred==1):
                        info['reason']='confidence_requires_four_sides';continue
                dist=float(np.max(np.linalg.norm(q-temporal,axis=1)))/scale
                if dist>cfg.recovery_seed_max_px:
                    info['reason']='too_far_from_trusted_reference';continue
                # Reuse real-gap coherent motion in both temporal directions.
                ok=True;checks=[]
                for ref in refs:
                    prev,cur=(trusted[ref],q) if ref<fi else (q,trusted[ref])
                    accepted,why,motion=validate_motion(prev/scale,cur/scale,cfg,abs(fi-ref),details)
                    checks.append(dict(reference=ref,accepted=accepted,reason=why))
                    if not accepted:ok=False
                info['motion_checks']=checks
                if not ok:
                    info['reason']='temporal_motion_rejected';continue
                supported=sum(d.get('reason')=='ok' for d in details)
                score=sum(d.get('score',0) for d in details)-.25*dist
                rank=(supported,score)
                if contested:
                    confidence_candidates.append((info['evidence_score'],q,details,name,dist))
                elif best is None or rank>best[0]:
                    best=(rank,q,details,name,dist)
            diag['attempts']=attempts
            if contested:
                best,decision=choose_confidence_candidate(confidence_candidates,cfg,scale)
                diag['confidence_decision']=decision
            if best is None:
                diag['result']='recovery_rejected';continue
            _,q,details,name,dist=best
            supported=sum(d.get('reason')=='ok' for d in details)
            # Preserve the existing Step4 status vocabulary while distinctly labeling the recovery.
            r['quad']=q;r['status']='recovered'
            r['reason']='region_recovered:'+name+f';supported_sides_{supported}'
            r['recovery_method']='region_recovered'
            if contested:
                r['reason']='confidence_recovered:'+name+f';supported_sides_{supported}'
                r['confidence_resolved']=True
                if any(d.get('kind')=='occlusion_inferred' for d in details):
                    r['occlusion_inferred']=True
                    r['reason']='occlusion_inferred:'+name+';supported_sides_3'
                elif any(d.get('occlusion_fraction',0)>0 for d in details):
                    r['occlusion_mask_used']=True
            diag.update(result='region_recovered',seed=name,supported_sides=supported,
                        color_sides=sum(d.get('kind') in ('color','gray+color') for d in details),
                        distance_from_reference_px=dist,sides=details)
    finally:frames.close()


def save_recovery_diagnostics(path,outcomes,start,end,scale):
    fields=['frame','result','original_reason','references','seed','supported_sides',
            'color_sides','distance_from_reference_px','side_details','attempts','recovered_quad']
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i in range(start,end+1):
            r=outcomes[i];d=r.get('recovery_debug')
            if d is None:continue
            row={k:d.get(k) for k in fields};row['frame']=i
            row['references']=json.dumps(d.get('references',[]))
            row['side_details']=json.dumps(d.get('sides',[]))
            row['attempts']=json.dumps(d.get('attempts',[]))
            q=r.get('quad')
            row['recovered_quad']=json.dumps((q/scale).round(3).tolist()) if d.get('result')=='region_recovered' and q is not None else ''
            writer.writerow(row)


def save_confidence_diagnostics(path,outcomes,start,end,scale):
    fields=['frame','status','anchor_gap_px','anchor_frames','decision','selected_seed',
            'early_quad','late_quad','final_quad','attempts']
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i in range(start,end+1):
            r=outcomes[i]
            if 'confidence_candidates' not in r:continue
            d=r.get('recovery_debug',{})
            def coords(q):
                return json.dumps((np.asarray(q)/scale).round(3).tolist()) if q is not None else ''
            writer.writerow(dict(frame=i,status=r['status'],anchor_gap_px=round(r['confidence_gap_px'],3),
                anchor_frames=json.dumps(r['confidence_anchor_frames']),
                decision=d.get('confidence_decision',d.get('result','not_evaluated')),
                selected_seed=d.get('seed',''),
                early_quad=coords(r['confidence_candidates']['early_anchor']),
                late_quad=coords(r['confidence_candidates']['late_anchor']),
                final_quad=coords(r.get('quad')),attempts=json.dumps(d.get('attempts',[]))))


def run_anchor_pass(grays,start,end,anchors,cfg,calibration,scale,src=None,profiles=None):
    """Reuse V3 propagation, pair fusion and line verification on adjacent anchors."""
    ordered=sorted(anchors)
    first,last=ordered[0],ordered[-1]
    scaled={i:anchors[i]*scale for i in ordered}
    outcomes={i:_quad_result(scaled[i].copy(),'anchor','manual_anchor') for i in ordered}
    warnings=[]
    if first>start:
        outcomes.update(run_direction(grays,first,range(first-1,start-1,-1),
                                      scaled[first],cfg,calibration,scale))
    for left,right in zip(ordered,ordered[1:]):
        backward=run_direction(grays,right,range(right-1,left-1,-1),
                               scaled[right],cfg,calibration,scale)
        forward=run_direction(grays,left,range(left+1,right),
                              scaled[left],cfg,calibration,scale)
        merged,gaps=_combine_anchors(grays,left,right,scaled[left],scaled[right],
                                     backward,forward,cfg,calibration,scale)
        outcomes.update(merged)
        warnings.extend(gaps)
    if last<end:
        outcomes.update(run_direction(grays,last,range(last+1,end+1),
                                      scaled[last],cfg,calibration,scale))
    # Preserve the original V3 final image/line gate, even on manual anchors.
    for i in ordered:
        outcomes[i]=_quad_result(scaled[i].copy(),'anchor','manual_anchor')
    for fi in range(start,end+1):
        outcomes.setdefault(fi,_quad_result(None,'lost','no_prediction'))
    region_frames=iter_lab_frames(src,start,end,scale) if cfg.region_weight>0 and profiles else None
    try:
        line_rows=apply_line_verification(outcomes,grays,start,end,cfg,scale,region_frames,profiles)
    finally:
        if region_frames is not None:region_frames.close()
    if not cfg.disable_region_recovery:
        recover_lost_frames(outcomes,grays,start,end,cfg,scale,src)
        for row in line_rows:
            r=outcomes[row['frame']]
            if r.get('recovery_method')=='region_recovered':
                row.update(status=r['status'],reason=r['reason'],line_info=r['recovery_debug']['sides'])
    return outcomes,line_rows,warnings


def choose_frame_in_interval(suggested,interval,anchors):
    a,b=interval
    while True:
        try:
            raw=input(f'Additional anchor frame [{a}..{b}] (Enter={suggested}, q=finish): ').strip()
        except (EOFError,KeyboardInterrupt):
            return None
        if raw.lower()=='q':
            return None
        if not raw:
            return suggested
        try:
            fi=int(raw)
        except ValueError:
            print('Enter a frame number.');continue
        if a<=fi<=b and fi not in anchors:
            return fi
        print('Choose an unused frame within the suggested lost interval.')


def read_anchor(src,fi,anchor_json,cfg,w,h):
    cap=cv2.VideoCapture(str(src));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    try:
        frame=E.frame_at(cap,fi)
    finally:
        cap.release()
    if anchor_json is not None:
        q,samples=_load_anchor_from_file(anchor_json,fi)
    else:
        print(f'[ANCHOR] FRAME {fi}: click center, then 12 phone-screen EDGE points')
        q,samples=E.select_edges(frame,cfg.select_zoom)
    if not E.valid_quad(q,w,h):
        raise ValueError('Anchor quad invalid / check orientation and click order')
    return q,samples,frame


def initial_anchor_frames(start,end):
    """Choose the nearest integer frames to 1/5 and 4/5 of the Step1 interval."""
    if end<=start:
        raise ValueError('At least two frames are required for two distinct anchors')
    span=end-start
    # Integer arithmetic gives deterministic nearest-frame rounding.
    early=start+(span+2)//5
    late=start+(4*span+2)//5
    if early==late:
        early,late=start,end
    return early,late


def main():
    cfg=get_args()
    scale=float(cfg.analysis_scale)
    if not (.3<=scale<=1.):raise ValueError('--analysis-scale must be between 0.3 and 1')
    if not (0 < cfg.target_valid_ratio <= 1):
        raise ValueError('--target-valid-ratio must be > 0 and <= 1')
    if cfg.max_lost_run<0:
        raise ValueError('--max-lost-run cannot be negative')
    if len(cfg.additional_anchor_json)>cfg.max_anchors-1:
        raise ValueError('Too many additional anchor JSON files for --max-anchors')
    if cfg.region_weight<0 or not 0<=cfg.region_min_score<=1 or not 0<cfg.region_near_px<cfg.region_far_px:
        raise ValueError('Invalid region settings: nonnegative weight, score 0..1, 0 < near < far')
    if cfg.side_max_points<1 or cfg.side_min_fb_points<1 or cfg.side_min_inlier_points<1:
        raise ValueError('Side point counts must be positive')
    if not 0<=cfg.side_min_fb_ratio<=1 or not 0<=cfg.side_min_inlier_ratio<=1:
        raise ValueError('Side ratios must be within 0..1')
    if cfg.fixed_anchor_set and (cfg.edge_points_json is None or len(cfg.additional_anchor_json)!=cfg.max_anchors-1):
        raise ValueError('--fixed-anchor-set requires initial and all additional anchor JSONs')
    if cfg.motion_max_gap<1 or not 1<=cfg.reacquire_gap<=cfg.motion_max_gap:
        raise ValueError('Use 1 <= reacquire-gap <= motion-max-gap')
    if not 0<=cfg.reacquire_min_coverage<=1 or not 1<=cfg.coherent_motion_multiplier<=2:
        raise ValueError('Invalid motion coverage or coherence multiplier')
    if not 0<cfg.local_corner_ratio<=cfg.local_corner_max_ratio or cfg.local_corner_floor<=0 or cfg.local_angle_max_deg<=0:
        raise ValueError('Invalid local residual bounds')
    if not (0<cfg.occlusion_min_fraction<=1 and 0<cfg.occlusion_min_visible_fraction<=1 and
            0<cfg.occlusion_min_strong_coverage<=1 and cfg.occlusion_max_prior_gap>=1 and
            cfg.occlusion_max_common_correction_px>=cfg.line_max_corner_correction_px and cfg.occlusion_max_local_residual_px>0):
        raise ValueError('Invalid occlusion thresholds')
    if not 0<=cfg.confidence_score_margin<=1 or not 0<=cfg.confidence_min_score<=1 or cfg.confidence_equivalent_px<=0:
        raise ValueError('Invalid confidence score/margin/equivalence thresholds')
    if not 0<cfg.recovery_search_px<=60 or not 0<cfg.recovery_tilt_deg<=15 or cfg.recovery_reference_gap<1 or cfg.recovery_seed_max_px<=0:
        raise ValueError('Invalid recovery radius, tilt, reference gap or seed distance')
    if not 0<=cfg.recovery_min_region_score<=1 or not 0<=cfg.recovery_min_color_support<=1 or cfg.recovery_chroma_gradient<=0:
        raise ValueError('Invalid recovery evidence settings')
    if cfg.out.name.lower() in ('step3_v3','step3_v3_anchor','step3_v3_anchor_region','step3_v3_anchor_region_compare','step3_v3_anchor_side','step3_v3_anchor_motion','step3_v3_anchor_motion_global','step3_v3_anchor_recovery','step3_v3_anchor_recovery_v2','step3_v3_anchor_recovery_v3'):
        raise ValueError('Use a separate output directory such as step3_v3_anchor')
    if (cfg.out/'tracking_summary.json').exists() and not cfg.overwrite:
        raise FileExistsError('Adaptive output already exists; choose a new --out or pass --overwrite')
    info=json.loads(cfg.meta.read_text(encoding='utf-8'))
    src=cfg.video or Path(info['source_video'])
    grays,fps,(w,h)=load_frames_landscape(src,scale)
    total=len(grays)
    start=int(info['start_frame']);end=int(info['end_frame'])
    if not (0<=start<end<total):
        raise ValueError('Requires start < end within video. Check Step1 meta')
    anchor,late_anchor=initial_anchor_frames(start,end)
    if end-start+1<cfg.max_anchors:
        raise ValueError('Fewer video frames than requested --max-anchors')
    late_json=cfg.additional_anchor_json[0] if cfg.additional_anchor_json else None
    # Validate the saved anchors before opening annotation windows.
    for fi,path in ((anchor,cfg.edge_points_json),(late_anchor,late_json)):
        if path is not None:
            saved=json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(saved,dict) or int(saved.get('anchor_frame',-1))!=fi:
                raise ValueError(f'Saved anchor {path} must belong to frame {fi}; annotate that frame again')
    cfg.out.mkdir(parents=True,exist_ok=True)
    print(f'[INITIAL ANCHORS] Step1 range {start}..{end}: 20% frame {anchor}, 80% frame {late_anchor}')
    anchors={};profiles={}
    for index,fi,path in ((1,anchor,cfg.edge_points_json),(2,late_anchor,late_json)):
        print(f'[INITIAL ANCHOR {index}/2] FRAME {fi} ({20 if index==1 else 80}%)')
        try:
            q,samples,frame=read_anchor(src,fi,path,cfg,w,h)
        except KeyboardInterrupt:
            print('[CANCELLED] Two initial anchors are required; saved annotations can be reused.')
            return
        anchors[fi]=q
        if cfg.region_weight>0:profiles[fi]=learn_region_profiles(frame,q,cfg,scale)
        _save_anchor(cfg.out/('phone_anchor.json' if index==1 else 'phone_anchor_2.json'),fi,q,samples,frame)
    quad=anchors[anchor]
    cfg.search_ratio=max(cfg.search_ratio,.045)
    cfg.edge_threshold=min(cfg.edge_threshold,9.)
    calibration=stats_motion(grays,anchor,quad*scale,start,end,scale,cfg)
    calibration.update(video=str(src),frame_range=[start,end],anchor_frame=anchor,initial_anchor_frames=[anchor,late_anchor],
        frame_dimensions=[w,h],analysis_scale=scale,
        source_orientation='stored pixels (not rotation metadata)')
    (cfg.out/'tracking_calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf-8')
    print('[CALIBRATED]',{k:calibration[k] for k in ('samples','median_motion_px','p95_motion_px','corner_step_px','deform_step_px')})
    history=[];best=None;stop_reason='max_anchors_reached'
    cfg._side_flow_rows=[]
    while True:
        cfg._flow_pass=len(history)+1
        outcomes,line_rows,warnings=run_anchor_pass(grays,start,end,anchors,cfg,calibration,scale,src,profiles)
        (cfg.out/'region_profiles.json').write_text(json.dumps(profiles,indent=2),encoding='utf-8')
        metrics=pass_metrics(outcomes,start,end,anchors,cfg)
        history.append(metrics)
        print(f"[PASS {len(history)}] anchor_count={metrics['anchor_count']} anchors={metrics['anchor_frames']} "
              f"valid={metrics['valid']}/{metrics['total']} ({metrics['valid_ratio']:.1%}) "
              f"longest_lost={metrics['longest_lost_run']} region_recovered={metrics['region_recovered']} low_confidence={metrics['low_confidence_detected']} resolved={metrics['low_confidence_resolved']} occlusion_inferred={metrics['occlusion_inferred']}")
        # Keep the best completed pass, not necessarily the last pass.
        score=(metrics['target_met'],metrics['valid'],-metrics['longest_lost_run'],-len(anchors))
        if cfg.fixed_anchor_set or best is None or score>best[0]:
            best=(score,outcomes,line_rows,warnings,metrics)
        (cfg.out/'adaptive_passes.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        if metrics['target_met'] and not cfg.fixed_anchor_set:
            stop_reason='quality_target_met';break
        if len(anchors)>=cfg.max_anchors:
            if cfg.fixed_anchor_set:stop_reason='fixed_anchor_set_completed'
            break
        suggested,interval=select_lost_frame(metrics['lost_intervals'],anchors)
        if suggested is None and not cfg.fixed_anchor_set:
            stop_reason='no_unused_lost_frame';break
        idx=len(anchors)-1
        anchor_json=cfg.additional_anchor_json[idx] if idx<len(cfg.additional_anchor_json) else None
        if anchor_json is not None:
            saved=json.loads(anchor_json.read_text(encoding='utf-8'))
            fi=int(saved['anchor_frame'])
            if not (start<=fi<=end and fi not in anchors):
                raise ValueError('Additional anchor JSON frame is out of range or already used')
            if not cfg.fixed_anchor_set and not any(a<=fi<=b for a,b in metrics['lost_intervals']):
                raise ValueError('Additional anchor JSON frame must be in a lost interval')
        else:
            fi=choose_frame_in_interval(suggested,interval,anchors) if cfg.choose_frame else suggested
        if cfg.fixed_anchor_set:
            print(f'[FIXED ANCHOR] frame {fi} from saved JSON')
        else:
            print(f'[REVIEW] lost interval {interval[0]}..{interval[1]}, recommended frame {suggested}')
        if fi is None:
            stop_reason='additional_anchor_cancelled';break
        try:
            q,samples,frame=read_anchor(src,fi,anchor_json,cfg,w,h)
        except KeyboardInterrupt:
            stop_reason='additional_anchor_cancelled'
            print('[CANCELLED] Keeping best completed tracking pass.');break
        anchors[fi]=q
        if cfg.region_weight>0:profiles[fi]=learn_region_profiles(frame,q,cfg,scale)
        _save_anchor(cfg.out/f'phone_anchor_{len(anchors)}.json',fi,q,samples,frame)
    _,outcomes,line_rows,warnings,selected=best
    save_line_diagnostics(cfg.out/'line_diagnostics.csv',line_rows)
    save_side_diagnostics(cfg.out/'side_flow_diagnostics.csv',cfg._side_flow_rows)
    save_motion_diagnostics(cfg.out/'motion_diagnostics.csv',outcomes,start,end,scale)
    save_recovery_diagnostics(cfg.out/'recovery_diagnostics.csv',outcomes,start,end,scale)
    save_confidence_diagnostics(cfg.out/'confidence_diagnostics.csv',outcomes,start,end,scale)
    fnames=['frame','time_sec','status','inliers','inlier_ratio']+[f'{n}_{p}' for n in E.NAMES for p in ('x','y')]
    dnames=['frame','status','reason','klt_inliers','klt_inlier_ratio','motion_px','deform_px',
            'edge_klt_disagreement_px','klt_only_streak']+[f'edge_{i+1}_points' for i in range(4)]+[f'edge_{i+1}_residual_px' for i in range(4)]
    f=cfg.out/'phone_corners.csv';d=cfg.out/'hybrid_diagnostics.csv'
    counts=Counter()
    with f.open('w',newline='',encoding='utf-8') as fo, d.open('w',newline='',encoding='utf-8') as fd:
        wr=csv.DictWriter(fo,fieldnames=fnames);dw=csv.DictWriter(fd,fieldnames=dnames)
        wr.writeheader();dw.writeheader()
        for idx in range(start,end+1):
            r=outcomes.get(idx,_quad_result(None,'lost','no_result'));status=r['status'];counts[status]+=1
            q=r['quad']/scale if r['quad'] is not None else None
            row=dict(frame=idx,time_sec=round(idx/fps,5),status=status,
                     inliers=sum(r['edge_counts']) if status=='tracked' else r['klt_inliers'],
                     inlier_ratio=round(float(r['inlier_ratio']),4))
            for j,n in enumerate(E.NAMES):
                for dim,k in [('x',0),('y',1)]:row[f'{n}_{dim}']=round(float(q[j,k]),3) if q is not None else ''
            wr.writerow(row)
            dg=dict(frame=idx,status=status,reason=r['reason'],klt_inliers=r['klt_inliers'],
                    klt_inlier_ratio=round(float(r['inlier_ratio']),4),motion_px=r['motion_px'],
                    deform_px=r['deform_px'],edge_klt_disagreement_px=r['klt_edge_difference_px'],
                    klt_only_streak=r['klt_streak'])
            for j in range(4):dg[f'edge_{j+1}_points']=r['edge_counts'][j];dg[f'edge_{j+1}_residual_px']=r['edge_residuals'][j]
            dw.writerow(dg)
    cap=cv2.VideoCapture(str(src));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    writer=cv2.VideoWriter(str(cfg.out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    debug_writer=cv2.VideoWriter(str(cfg.out/'phone_overlay_debug.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened() or not debug_writer.isOpened():
        writer.release();debug_writer.release();cap.release()
        raise RuntimeError('VideoWriter failed')
    try:
        for i in range(total):
            ok,frame=cap.read()
            if not ok:break
            if i<start or i>end:continue
            r=outcomes[i]
            q=r['quad']/scale if r['quad'] is not None else None
            vis=E.overlay(frame,i,q,r['status'],r['edge_counts'])
            if r.get('occlusion_inferred') and q is not None:
                cv2.polylines(vis,[np.rint(q).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
                for j,d in enumerate(r['recovery_debug']['sides']):
                    if d.get('kind')=='occlusion_inferred':
                        a,b=q[j],q[(j+1)%4]
                        # White dots distinguish estimated rather than independently observed border.
                        for t in np.linspace(0,1,15):
                            cv2.circle(vis,tuple(np.rint(a+t*(b-a)).astype(int)),3,(255,255,255),-1)
                cv2.putText(vis,'OCCLUSION INFERRED: white dots',(12,80),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,0,255),2,cv2.LINE_AA)
            elif r.get('confidence_resolved') and q is not None:
                cv2.polylines(vis,[np.rint(q).astype(np.int32)],True,(255,0,255),3,cv2.LINE_AA)
                cv2.putText(vis,'CONFIDENCE_RECOVERED (magenta)',(12,80),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,0,255),2,cv2.LINE_AA)
            elif r.get('recovery_method')=='region_recovered' and q is not None:
                cv2.polylines(vis,[np.rint(q).astype(np.int32)],True,(255,255,0),3,cv2.LINE_AA)
                cv2.putText(vis,'REGION_RECOVERED (cyan)',(12,80),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,0),2,cv2.LINE_AA)
            cv2.putText(vis,r['reason'][:70],(12,52),cv2.FONT_HERSHEY_SIMPLEX,.56,(0,0,220),2)
            writer.write(vis)
            dbg=debug_overlay(vis,r,scale)
            if 'confidence_candidates' in r:
                dashed_quad(dbg,r['confidence_candidates']['early_anchor']/scale,(255,120,0))
                dashed_quad(dbg,r['confidence_candidates']['late_anchor']/scale,(0,0,255))
                cv2.putText(dbg,'BLUE: early anchor | RED: late anchor',(12,135),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,200),2)
            debug_writer.write(dbg)
            if cfg.show:
                cv2.imshow('Step3 V3 adaptive recovery',cv2.resize(dbg if cfg.show_debug else vis,(960,540)))
                if cv2.waitKey(1)&255 in (27,ord('q')):
                    cfg.show=False;cv2.destroyAllWindows()
    finally:
        writer.release();debug_writer.release();cap.release()
        if cfg.show:cv2.destroyAllWindows()
    summary=dict(counts=dict(counts),total=end-start+1,calibration=calibration,
       method='v3_adaptive_anchor_recovery_v4',occlusion_inferred_frames=selected['occlusion_inferred'],occlusion_mask_used_frames=selected['occlusion_mask_used'],occlusion_recovery_enabled=not cfg.disable_occlusion_recovery,low_confidence_detected=selected['low_confidence_detected'],low_confidence_resolved=selected['low_confidence_resolved'],low_confidence_unresolved=selected['low_confidence_unresolved'],confidence_gap_threshold_px=cfg.interanchor_max_gap_px,confidence_min_score=cfg.confidence_min_score,confidence_score_margin=cfg.confidence_score_margin,confidence_equivalent_px=cfg.confidence_equivalent_px,anchor_strategy='20_80_then_longest_lost',initial_anchor_frames=[anchor,late_anchor],region_recovery_enabled=not cfg.disable_region_recovery,region_recovered_frames=selected['region_recovered'],recovery_min_sides=cfg.recovery_min_sides,recovery_reference_gap=cfg.recovery_reference_gap,motion_mode=cfg.motion_mode,motion_max_gap=cfg.motion_max_gap,reacquire_gap=cfg.reacquire_gap,flow_mode=cfg.flow_mode,side_max_points=cfg.side_max_points,side_min_supported=cfg.side_min_supported,fixed_anchor_set=cfg.fixed_anchor_set,region_weight=cfg.region_weight,region_min_score=cfg.region_min_score,region_near_px=cfg.region_near_px,region_far_px=cfg.region_far_px,valid_frames=selected['valid'],
       valid_ratio=selected['valid_ratio'],longest_lost_run=selected['longest_lost_run'],
       lost_intervals=selected['lost_intervals'],selected_anchor_frames=selected['anchor_frames'],
       selected_anchor_count=selected['anchor_count'],annotated_anchor_frames=sorted(anchors),
       annotated_anchor_count=len(anchors),target_met=selected['target_met'],
       target_valid_ratio=cfg.target_valid_ratio,max_lost_run=cfg.max_lost_run,
       stop_reason=stop_reason,passes=history,
       interanchor_gap_warnings=warnings,
       warning='recovered points are not ground-truth validated; inspect overlay and ensure screen border alignment')
    (cfg.out/'tracking_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('[DONE] Step 3 V3 ADAPTIVE RECOVERY V4',dict(counts),'valid',end-start+1-counts['lost'],'/',end-start+1)
    print(' ',(cfg.out/'phone_corners.csv').resolve())
    print(' ',(cfg.out/'phone_overlay.mp4').resolve())
    print(' ',(cfg.out/'tracking_summary.json').resolve())
    print(' ',(cfg.out/'line_diagnostics.csv').resolve())
    print(' ',(cfg.out/'motion_diagnostics.csv').resolve())
    print(' ',(cfg.out/'phone_overlay_debug.mp4').resolve())
    print(' ',(cfg.out/'recovery_diagnostics.csv').resolve())
    print(' ',(cfg.out/'confidence_diagnostics.csv').resolve())

if __name__=='__main__':
    main()
