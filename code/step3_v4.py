"""UnlockHolmes Step 3 LINE V4, two-anchor video-calibrated border tracking: 12 manually selected edge points + optical flow + edge fitting.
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
        overview_scale=min(1.,1400./w,820./h)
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
        scale=min(3.,1200./rw,850./rh)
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
                cv2.rectangle(show,(0,0),(view_w,48),(0,0,0),-1)
                cv2.putText(show,label,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.62,(70,255,70),2,cv2.LINE_AA)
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
    p.add_argument('--out',type=Path,default=Path('results/step3_hybrid'))
    p.add_argument('--select-zoom',type=float,default=3.)
    p.add_argument('--edge-points-json',type=Path,default=None,
                   help='Reuse phone_anchor.json from an earlier Step3 edges run; skip GUI')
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
    p.add_argument('--early-anchor-frame', type=int, default=None,
                   help='Early independent phone edge selection; default Step1 start_frame')
    p.add_argument('--early-anchor-json', type=Path, default=None,
                   help='Optional EARLY anchor JSON, only if manually verified for this video')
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
    # V4: temporal gates follow the measured movement of the CURRENT video.
    p.add_argument('--v4-motion-multiplier',type=float,default=2.15,
                   help='Multiply high-confidence p95 motion to get a per-frame line limit')
    p.add_argument('--v4-min-line-step-px',type=float,default=5.5,
                   help='Smallest allowed per-frame edge-midpoint displacement (full-res px)')
    p.add_argument('--v4-max-line-step-px',type=float,default=10.0,
                   help='Upper cap on permitted per-frame edge-midpoint displacement (full-res px)')
    p.add_argument('--v4-max-angle-deg',type=float,default=2.5,
                   help='Maximum edge-direction change per adjacent frame')
    p.add_argument('--v4-max-corner-step-px',type=float,default=12.0,
                   help='Additional independent max corner displacement per adjacent frame')
    p.add_argument('--v4-fast-motion-fraction',type=float,default=.73,
                   help='4 sides of image evidence needed for motion exceeding this fraction of the limit')
    p.add_argument('--v4-spike-ratio',type=float,default=1.45,
                   help='Outlier ratio vs nearby two-frame interpolation')
    p.add_argument('--v4-corridor-px',type=float,default=4.0,
                   help='Tolerance (full-resolution pixels) from two-frame line/corner midpoint for a one-frame bridge')
    p.add_argument('--v4-disable-short-bridge',action='store_true',
                   help='Leave isolated lost or outlier frames empty instead of bridging from two reliable neighbors')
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


def feature_flow(oldgray,gray,q):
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


def stats_motion(grays,anchor,q0,start,end,scale):
    """Video-specific calibration from *high-consensus* LK steps only.
    This estimates apparent border movement, not ground-truth corner motion.
    """
    metrics=[]
    for direction in (-1,1):
        pose=q0.copy()
        prev=grays[anchor]
        stop=(start-1 if direction==-1 else end+1)
        for k in range(anchor+direction,stop,direction):
            kp,n,ratio,reason=feature_flow(prev,grays[k],pose)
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
        kp,n,ratio,reason_k=feature_flow(prevgray,gray,pose)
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
             klt_streak=klt_streak)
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
                # Prefer the estimate originating from the closer human anchor.
                near=a if t<=.5 else b
                q=near.copy()
                reason=f'anchor_gap_{disagreement:.1f}px'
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
            merged[fi]=_quad_result(None,'lost','neither_anchor_reliable');continue
        q=np.asarray(q,np.float32)
        h,w=grays[fi].shape
        supported=_supported_count(grays[fi],q,cfg)
        shape_valid=E.valid_quad(q,w,h)
        if not shape_valid or supported<cfg.interanchor_min_gradient_sides:
            merged[fi]=_quad_result(None,'lost',f'anchor_fusion_unverified:sides_{supported}')
            continue
        if previous is not None:
            valid,why,m,d=check_geom(q,previous,w,h,cal,scale)
            if not valid:
                # Do not publish a frame that violated motion/shape constraint.
                merged[fi]=_quad_result(None,'lost',f'anchor_fusion_{why}')
                previous=None
                continue
        r=_quad_result(q,'recovered',reason+f';contour_sides_{supported}')
        r['klt_edge_difference_px']=float(np.max(np.linalg.norm(a-b,axis=1))/scale) if a is not None and b is not None else float('nan')
        merged[fi]=r
        previous=q.copy()
    return merged,gap_warnings

# --- V3: spatially distributed, temporally anchored line refinement ---
def _line_measure_v3(grad, q0, q1, cfg, scale, max_correction=None):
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
        score[(coverage<cfg.line_min_coverage)|(distributed<cfg.line_min_third_coverage)]=-1e9
        i=int(np.argmax(score))
        if score[i]>best_score:
            best_score=float(score[i])
            best=(float(offsets[i]),float(tilt),float(coverage[i]),float(distributed[i]),float(magnitude[i]))
    if best is None or best_score < -1e8:
        return None,dict(coverage=0.,offset_px=None,tilt_px=None,reason='no_distributed_border')
    off,tilt,cov,distribution,strength=best
    if abs(off)/scale>cfg.line_max_correction_px:
        return None,dict(coverage=round(cov,3),offset_px=round(off/scale,2),tilt_px=round(tilt/scale,2),reason='correction_too_large')
    a1=a+(off-.5*tilt)*n; b1=b+(off+.5*tilt)*n
    return (a1,b1),dict(coverage=round(cov,3),third_min_coverage=round(distribution,3),
                        offset_px=round(off/scale,2),tilt_px=round(tilt/scale,2),
                        mean_strength=round(strength,1),reason='ok')


def verify_and_snap_quad_v3(gray,q,cfg,scale,precomputed_grad=None):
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
        snap,info=_line_measure_v3(grad,a,b,cfg,scale)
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


def _v4_limits(cfg, cal):
    """Conservative scene-specific line limit; never learn from tracker output spikes.

    Calibration uses the upstream high-consensus optical flow on phone border.
    It is NOT a ground-truth motion reference. The hard cap is intentional.
    """
    p95 = cal.get('p95_motion_px')
    if p95 is None or not np.isfinite(float(p95)):
        p95 = 4.0
    cap = float(np.clip(float(p95)*cfg.v4_motion_multiplier + 1.,
                        cfg.v4_min_line_step_px,cfg.v4_max_line_step_px))
    return dict(line_step_px=round(cap,2),
                fast_motion_fraction=float(cfg.v4_fast_motion_fraction),
                line_angle_deg=float(min(cfg.line_max_angle_deg,cfg.v4_max_angle_deg)),
                max_corner_step_px=float(cfg.v4_max_corner_step_px),
                p95_motion_px=float(p95))


def _v4_motion_metrics(previous,current,scale):
    """Measurements in full-res pixels. Lines are screen-aligned, not x/y-aligned."""
    a=np.asarray(previous,np.float64)/scale
    b=np.asarray(current,np.float64)/scale
    delta=b-a
    max_corner=float(np.linalg.norm(delta,axis=1).max())
    mids_a=(a+np.roll(a,-1,axis=0))/2
    mids_b=(b+np.roll(b,-1,axis=0))/2
    mid_displacements=mids_b-mids_a
    max_mid=float(np.linalg.norm(mid_displacements,axis=1).max())
    # Rotation is measured on the individual border, not axis aligned.
    angle=[]
    for j in range(4):
        v0=a[(j+1)%4]-a[j];v1=b[(j+1)%4]-b[j]
        c=float(np.dot(v0,v1));ss=float(v0[0]*v1[1]-v0[1]*v1[0])
        angle.append(abs(float(np.degrees(np.arctan2(ss,c)))))
    common=mid_displacements.mean(axis=0)
    nonrigid=float(np.linalg.norm(mid_displacements-common,axis=1).max())
    ar0=abs(float(cv2.contourArea(a.astype(np.float32))))
    ar1=abs(float(cv2.contourArea(b.astype(np.float32))))
    area=abs(ar1/ar0-1.) if ar0>1e-8 else np.inf
    return dict(max_corner_px=max_corner,max_line_midpoint_px=max_mid,
                max_angle_deg=max(angle),max_nonrigid_px=nonrigid,area_change_ratio=area)


def _v4_gate(prev,curr,limits,scale,steps=1,quality_sides=3,quality_fast=4):
    m=_v4_motion_metrics(prev,curr,scale)
    # When a frame is missing, real travel has elapsed, but the full limit
    # cannot grow indefinitely (which would allow arbitrary relocalization).
    n=min(2,max(1,int(steps)))
    fast=m['max_line_midpoint_px']>limits['fast_motion_fraction']*limits['line_step_px']*n
    if m['max_line_midpoint_px']>limits['line_step_px']*n:
        return False,'line_midpoint_jump',m
    if m['max_angle_deg']>limits['line_angle_deg']*n:
        return False,'line_angle_jump',m
    if m['max_corner_px']>limits['max_corner_step_px']*n:
        return False,'corner_jump',m
    if m['max_nonrigid_px']>max(5.,limits['line_step_px']*.85)*n:
        return False,'line_inconsistent_motion',m
    if m['area_change_ratio']>.085*n:
        return False,'area_jump',m
    if quality_sides<3:
        return False,'insufficient_edge_sides',m
    if fast and quality_sides<quality_fast:
        return False,'fast_motion_needs_four_edges',m
    return True,'ok',m


def _v4_three_frame_spike_filter(outcomes,line_rows,start,end,cfg,cal,scale):
    """Offline rejection of isolated 1-frame spikes; no hallucinated interpolation.

    If the neighboring verified poses are mutually consistent over 2 frames,
    but the middle pose is far away from their interpolated location, drop it.
    Anchors are user-selected hard constraints and must never be dropped.
    """
    limits=_v4_limits(cfg,cal)
    threshold=max(5.,limits['line_step_px']*cfg.v4_spike_ratio)
    for fi in range(start+1,end):
        prev=outcomes.get(fi-1);mid=outcomes.get(fi);nxt=outcomes.get(fi+1)
        if not prev or not mid or not nxt:continue
        if mid['status'] in ('lost','anchor'):continue
        if any(x.get('quad') is None for x in (prev,mid,nxt)):continue
        # Neighboring snapshots must already agree on plausible motion.
        two=_v4_motion_metrics(prev['quad'],nxt['quad'],scale)
        if two['max_line_midpoint_px']>limits['line_step_px']*2:continue
        expected=.5*(prev['quad']+nxt['quad'])
        dev=_v4_motion_metrics(expected,mid['quad'],scale)
        if dev['max_line_midpoint_px']>threshold:
            mid['quad']=None;mid['status']='lost';mid['reason']='line_v4_isolated_spike'
            r=line_rows[fi-start];r['status']='lost';r['reason']=mid['reason']
            r['v4_reason']='isolated_spike'
            r['v4_midpoint_px']=dev['max_line_midpoint_px']
    return line_rows



def _v4_short_gap_bridge(outcomes, rows, grays, start, end, cfg, cal, scale):
    """Correct only a single unreliable frame bracketed by reliable frames.

    From frames t-1 and t+1 predict the intervening quadrilateral at t.
    This is a *short-time prior*, not a physical guarantee: a phone may move
    and return within two frames.  Never rewrite manually selected anchors,
    cross a longer gap, or use already-imputed frames as new bridge endpoints.

    The midpoint is adopted only when the adjacent verified poses are
    mutually geometrically consistent, and (a) image edges independently
    support it, or (b) the two endpoints have exceptionally high confidence
    and their measured displacement is very small.  Imputation remains
    explicitly tagged as 'recovered', never 'tracked'.
    """
    if getattr(cfg,'v4_disable_short_bridge',False):
        return rows
    limits=_v4_limits(cfg,cal)
    corridor=max(1.,float(getattr(cfg,'v4_corridor_px',4.0)))
    # Freeze eligibility. Inferred frames cannot support further inference.
    eligible={}
    for fi in range(start,end+1):
        r=outcomes.get(fi)
        row=rows[fi-start]
        if r and r.get('quad') is not None and r.get('status') in ('anchor','tracked','recovered'):
            sides=4 if r['status']=='anchor' else int(row.get('v4_side_count',0))
            if sides>=3:
                eligible[fi]=(np.asarray(r['quad'],np.float32).copy(),sides,r['status'])
    for fi in range(start+1,end):
        if fi-1 not in eligible or fi+1 not in eligible:continue
        mid=outcomes.get(fi)
        if mid is None or mid.get('status')=='anchor':continue
        a,aside,_=eligible[fi-1];b,bside,_=eligible[fi+1]
        # Both real endpoints must be plausible under a two-frame motion bound.
        ok,_,metric=_v4_gate(a,b,limits,scale,steps=2,quality_sides=4)
        if not ok:continue
        if not E.valid_quad((a+b)*.5,grays[fi].shape[1],grays[fi].shape[0]):continue
        expected=(a+b)*.5
        observed=mid.get('quad')
        error=np.nan
        if observed is not None:
            error=float(np.max(np.linalg.norm((np.asarray(observed)-expected)/scale,axis=1)))
            if error<=corridor:continue  # Not a spike; keep original measurement.
        # A true rapid out-and-back move is possible. Preserve an independently
        # confirmed four-side middle frame (even if an earlier spike filter
        # dropped its coordinate), rather than inventing a straight path.
        midrow=rows[fi-start]
        if (int(midrow.get('v4_side_count',0))==4 and
            (observed is not None or mid.get('reason')=='line_v4_isolated_spike')):
            midrow['v4_reason']='nonlinear_motion_check_raw_video'
            midrow['v4_interp_error_px']=round(error,2)
            continue
        # Visual evidence at the interpolation midpoint is preferred.
        test,details,why=verify_and_snap_quad_v3(grays[fi],expected,cfg,scale)
        evidence=sum(x.get('reason')=='ok' for x in details)
        snap_error=np.inf
        if test is not None:
            snap_error=float(np.max(np.linalg.norm((test-expected)/scale,axis=1)))
        supported=(evidence>=3 and snap_error<=corridor)
        # A one-frame occlusion may have no usable edges. Such a bridge is
        # allowed only for practically static endpoints, each independently
        # supported by all 4 edges; NEVER label as directly tracked.
        extremely_stable=(aside==4 and bside==4 and
                          metric['max_line_midpoint_px']<=min(3.,corridor))
        if not supported and not extremely_stable:
            midrow['v4_bridge_note']='skipped_no_middle_edge_support'
            continue
        if observed is not None and supported:
            # If original edges were independently supported near the old
            # position AND new position, trajectory is ambiguous. Leave it
            # for manual review instead of fabricating a smooth movement.
            if int(midrow.get('v4_side_count',0))>=3 and error<=2*corridor:
                midrow['v4_bridge_note']='ambiguous_both_locations_supported'
                continue
        # Choose the bounded interpolation, not the unconstrained edge snap.
        mid['quad']=expected.astype(np.float32)
        mid['status']='recovered'
        mid['reason']='v4_temporal_one_frame_interpolation:' + (
            'image_supported' if supported else 'stable_endpoints_only')
        midrow['status']='recovered';midrow['reason']=mid['reason']
        midrow['v4_reason']='one_frame_interpolated'
        midrow['v4_interp_error_px']=None if np.isnan(error) else round(error,2)
        midrow['v4_bridge_note']='image_supported' if supported else 'low_confidence_stable_endpoints'
        midrow['v4_side_count']=evidence
    return rows

def apply_line_verification(outcomes,grays,start,end,cfg,scale,cal=None):
    """V4 line validation with image-supported, motion-calibrated temporal tracking.

    A large raw prediction NEVER teleports the verified line to a new region.
    A manual anchor is kept fixed, but the incoming transition is diagnosed
    and the last uncertain result is withheld if it cannot meet the gate.
    """
    cal={} if cal is None else cal
    limits=_v4_limits(cfg,cal)
    rows=[]
    previous_quad=None;previous_raw=None;previous_frame=None
    last_velocity=None
    for fi in range(start,end+1):
        r=outcomes.get(fi)
        if r is None or r.get('quad') is None:
            rows.append(dict(frame=fi,status='lost',reason='no_prediction',line_info=[],
                             v4_reason='no_prediction',v4_midpoint_px=None,
                             v4_corner_px=None,v4_angle_deg=None,v4_side_count=0))
            continue
        raw=np.asarray(r['quad'],np.float32).copy()
        status=r['status']
        if status=='anchor':
            # The anchor is human-verified. V3 moved it during snapping and
            # suppressed continuity checks. V4 never silently shifts it.
            snapped=raw.copy()
            details=[]
            why='manual_anchor_exact'
            if previous_quad is not None:
                ok,gate_reason,measure=_v4_gate(previous_quad,snapped,limits,scale,
                                                max(1,fi-previous_frame),4)
                if not ok:
                    # No way to smoothly connect previous reconstruction with
                    # this manually selected ground-control position. Do not
                    # suppress the anchor; invalidate the last unconfirmed pose.
                    if previous_frame is not None and previous_frame>=start:
                        old=outcomes[previous_frame]
                        if old['status']!='anchor' and old['quad'] is not None:
                            old['quad']=None;old['status']='lost'
                            old['reason']='line_v4_anchor_discontinuity:'+gate_reason
                            prev_row=rows[previous_frame-start]
                            prev_row['status']='lost';prev_row['reason']=old['reason']
                            prev_row['v4_reason']='anchor_discontinuity'
                    why='manual_anchor_reset:'+gate_reason
            previous_quad=snapped.copy();previous_raw=raw.copy()
            previous_frame=fi;last_velocity=None
            r['quad']=snapped;r['reason']+=';'+why
            rows.append(dict(frame=fi,status='anchor',reason=r['reason'],line_info=details,
                             v4_reason=why,v4_midpoint_px=0.,v4_corner_px=0.,
                             v4_angle_deg=0.,v4_side_count=4))
            continue
        seed=raw
        raw_motion=None
        if previous_quad is not None and previous_raw is not None:
            steps=max(1,fi-previous_frame)
            # We can use the original motion cue only if it is within a bounded
            # distance of a verified image edge. Never jump to raw on disagreement.
            delta=raw-previous_raw
            raw_motion=float(np.linalg.norm(delta,axis=1).max())/scale
            if raw_motion<=limits['max_corner_step_px']*min(2,steps)*1.25:
                proposal=previous_quad+delta
            else:
                # A suspicious jump is NOT evidence of phone movement.
                # Prefer a limited velocity from the last checked step.
                proposal=previous_quad.copy()
                if last_velocity is not None and steps<=2:
                    proposal=proposal+last_velocity*min(2,steps)
            if E.valid_quad(proposal,grays[fi].shape[1],grays[fi].shape[0]):
                seed=proposal
            else:
                # Require independent image evidence to initialize a new pose.
                seed=previous_quad.copy()
        snapped,details,why=verify_and_snap_quad_v3(grays[fi],seed,cfg,scale)
        side_count=sum(1 for x in details if x.get('reason')=='ok')
        v4reason='ok';metrics=None
        if snapped is not None and previous_quad is not None:
            steps=max(1,fi-previous_frame)
            ok,gate_reason,metrics=_v4_gate(previous_quad,snapped,limits,scale,steps,
                                            quality_sides=side_count)
            if not ok:
                v4reason=gate_reason;snapped=None;why='temporal_'+gate_reason
        if snapped is None:
            r['quad']=None;r['status']='lost';r['reason']='line_v4_gate:'+why
            # Do NOT move previous_quad/raw/velocity after a rejected sample.
        else:
            velocity=None
            if previous_quad is not None:
                velocity=(snapped-previous_quad)/max(1,fi-previous_frame)
                # Never store a motion prior capable of a large future jump.
                maxv=float(np.linalg.norm(velocity,axis=1).max())/scale
                if maxv>limits['line_step_px'] and maxv>1e-6:
                    velocity=velocity*limits['line_step_px']/maxv
            last_velocity=velocity
            r['quad']=snapped
            previous_quad=snapped.copy();previous_raw=raw.copy();previous_frame=fi
            r['reason']+=';line_verified_v4'
            if metrics is None:
                metrics=dict(max_corner_px=0.,max_line_midpoint_px=0.,max_angle_deg=0.)
        rows.append(dict(frame=fi,status=r['status'],reason=r['reason'],line_info=details,
                         v4_reason=v4reason if snapped is None else 'ok',
                         v4_midpoint_px=None if metrics is None else metrics['max_line_midpoint_px'],
                         v4_corner_px=None if metrics is None else metrics['max_corner_px'],
                         v4_angle_deg=None if metrics is None else metrics['max_angle_deg'],
                         v4_side_count=side_count, v4_raw_delta_px=raw_motion))
    rows=_v4_three_frame_spike_filter(outcomes,rows,start,end,cfg,cal,scale)
    return _v4_short_gap_bridge(outcomes,rows,grays,start,end,cfg,cal,scale)

def save_line_diagnostics(path,line_rows):
    keys=['frame','status','reason']
    for i in range(4):
        keys+= [f'line_{i+1}_coverage',f'line_{i+1}_offset_px',f'line_{i+1}_third_min_coverage',f'line_{i+1}_tilt_px',f'line_{i+1}_mean_strength',f'line_{i+1}_reason']
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in line_rows:
            obj={k:r[k] for k in ('frame','status','reason')}
            for i,part in enumerate(r['line_info']):
                for src,dst in [('coverage','coverage'),('offset_px','offset_px'),
                                ('third_min_coverage','third_min_coverage'),('tilt_px','tilt_px'),
                                ('mean_strength','mean_strength'),('reason','reason')]:
                    obj[f'line_{i+1}_{dst}']=part.get(src)
            w.writerow(obj)

def main():
    cfg=get_args()
    scale=float(cfg.analysis_scale)
    if not (.3<=scale<=1.):raise ValueError('--analysis-scale must be between 0.3 and 1')
    info=json.loads(cfg.meta.read_text(encoding='utf-8'))
    src=cfg.video or Path(info['source_video'])
    grays,fps,(w,h)=load_frames_landscape(src,scale)
    total=len(grays)
    start=int(info['start_frame']);end=int(info['end_frame']);anchor=int(info['anchor_frame'])
    early=start if cfg.early_anchor_frame is None else int(cfg.early_anchor_frame)
    if not (0<=start<=early<anchor<=end<total):
        raise ValueError('Requires start <= early anchor < mid anchor <= end. Check Step1 meta')
    cap=cv2.VideoCapture(str(src));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    try:
        frame_mid=E.frame_at(cap,anchor)
        frame_early=E.frame_at(cap,early)
    finally:cap.release()
    if cfg.edge_points_json:
        quad,samples=_load_anchor_from_file(cfg.edge_points_json,anchor)
    else:
        print(f'[Step 3] MID anchor FRAME {anchor}: click center, then 12 phone-screen EDGE points')
        quad,samples=E.select_edges(frame_mid,cfg.select_zoom)
    if cfg.early_anchor_json:
        q_early, samples_early=_load_anchor_from_file(cfg.early_anchor_json,early)
    else:
        print(f'[Step 3] EARLY anchor FRAME {early}: click center, then 12 EDGE points. Corrects early drift.')
        q_early,samples_early=E.select_edges(frame_early,cfg.select_zoom)
    if not E.valid_quad(quad,w,h) or not E.valid_quad(q_early,w,h):
        raise ValueError('Anchor quad invalid / check orientation and click order')
    cfg.out.mkdir(parents=True,exist_ok=True)
    _save_anchor(cfg.out/'phone_anchor.json',anchor,quad,samples,frame_mid)
    _save_anchor(cfg.out/'phone_anchor_early.json',early,q_early,samples_early,frame_early)
    q0=quad*scale;qs=q_early*scale
    cfg.search_ratio=max(cfg.search_ratio,.045)
    cfg.edge_threshold=min(cfg.edge_threshold,9.)
    calibration=stats_motion(grays,anchor,q0,start,end,scale)
    calibration.update(video=str(src),frame_range=[start,end],anchor_frame=anchor,
        early_anchor_frame=early,frame_dimensions=[w,h],analysis_scale=scale,
        source_orientation='stored pixels (not rotation metadata)')
    (cfg.out/'tracking_calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf-8')
    print('[CALIBRATED]',{k:calibration[k] for k in ('samples','median_motion_px','p95_motion_px','corner_step_px','deform_step_px')})
    backward=run_direction(grays,anchor,range(anchor-1,start-1,-1),q0,cfg,calibration,scale)
    forward=run_direction(grays,early,range(early+1,anchor),qs,cfg,calibration,scale)
    combined,warnings=_combine_anchors(grays,early,anchor,qs,q0,backward,forward,cfg,calibration,scale)
    outcomes=combined.copy()
    if early>start:
        outcomes.update(run_direction(grays,early,range(early-1,start-1,-1),qs,cfg,calibration,scale))
    if anchor<end:
        outcomes.update(run_direction(grays,anchor,range(anchor+1,end+1),q0,cfg,calibration,scale))
    line_rows=apply_line_verification(outcomes,grays,start,end,cfg,scale,calibration)
    save_line_diagnostics(cfg.out/'line_diagnostics.csv',line_rows)
    with (cfg.out/'temporal_diagnostics.csv').open('w',newline='',encoding='utf-8') as td:
        keys=['frame','status','reason','v4_reason','v4_midpoint_px','v4_corner_px',
              'v4_angle_deg','v4_side_count','v4_raw_delta_px',
              'v4_interp_error_px','v4_bridge_note']
        wrt=csv.DictWriter(td,fieldnames=keys);wrt.writeheader()
        for row in line_rows:
            wrt.writerow({k:row.get(k) for k in keys})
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
    if not writer.isOpened(): raise RuntimeError('VideoWriter failed')
    try:
        for i in range(total):
            ok,frame=cap.read()
            if not ok:break
            if i<start or i>end:continue
            r=outcomes[i]
            q=r['quad']/scale if r['quad'] is not None else None
            vis=E.overlay(frame,i,q,r['status'],r['edge_counts'])
            cv2.putText(vis,r['reason'][:70],(12,52),cv2.FONT_HERSHEY_SIMPLEX,.56,(0,0,220),2)
            writer.write(vis)
            if cfg.show:
                cv2.imshow('Step3 LINE V4',cv2.resize(vis,(960,540)))
                if cv2.waitKey(1)&255 in (27,ord('q')):
                    cfg.show=False;cv2.destroyAllWindows()
    finally:
        writer.release();cap.release()
        if cfg.show:cv2.destroyAllWindows()
    summary=dict(version='step3_v4',counts=dict(counts),total=end-start+1,
       v4_line_motion_limits=_v4_limits(cfg,calibration),calibration=calibration,
       interanchor_gap_warnings=warnings,
       one_frame_interpolated=sum(r.get('v4_reason')=='one_frame_interpolated' for r in line_rows),
       warning='recovered/interpolated points are not ground-truth validated; inspect overlay and ensure screen border alignment')
    (cfg.out/'tracking_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('[DONE] Step 3 LINE V4 TWO ANCHOR',dict(counts),'valid',end-start+1-counts['lost'],'/',end-start+1)
    print(' ',(cfg.out/'phone_corners.csv').resolve())
    print(' ',(cfg.out/'phone_overlay.mp4').resolve())
    print(' ',(cfg.out/'tracking_summary.json').resolve())
    print(' ',(cfg.out/'line_diagnostics.csv').resolve())
    print(' ',(cfg.out/'temporal_diagnostics.csv').resolve())

if __name__=='__main__':
    main()
