"""UnlockHolmes Step 3 hybrid v4 (conservative): 12 manually selected edge points + optical flow + edge fitting.
Standalone: no step3_phone_track_edges.py required.
Save Step4-compatible phone_corners.csv. Each frame tries both (1) tracking manually
selected edge points with forward/back KLT, and (2) detecting four screen edges.
Require physically plausible shape; use independently checked KLT when edge detection
fails, without marking blind extrapolation as valid. Tracking failure is per-frame,
not automatically propagated to all earlier/later frames.
"""
from __future__ import annotations
import argparse
import csv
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
    def find_edge(gray, segment, diag, cfg):
        """Fit a line through strong gradients normal to a predicted border."""
        a = np.asarray(segment[0],np.float32); b = np.asarray(segment[1],np.float32)
        delta = b-a
        length = float(np.linalg.norm(delta))
        if length < 15:
            return None, 0, float('nan')
        tangent = delta/length
        normal = np.array([-tangent[1],tangent[0]],np.float32)
        radius = max(2., min(float(diag)*cfg.search_ratio, 20.))
        offsets = np.arange(-int(np.ceil(radius)),int(np.ceil(radius))+1,dtype=np.float32)
        n = max(16,min(65,int(length/4)))
        ts = np.linspace(.08,.92,n,dtype=np.float32)
        xy = a[None,:]+ts[:,None]*delta[None,:]
        probes=xy[:,None,:]+offsets[None,:,None]*normal[None,None,:]
        mx=np.ascontiguousarray(probes[:,:,0]); my=np.ascontiguousarray(probes[:,:,1])
        gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
        gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
        sx=cv2.remap(gx,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        sy=cv2.remap(gy,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        scores=np.abs(sx*normal[0]+sy*normal[1])
        choice=np.argmax(scores,axis=1)
        best=scores[np.arange(n),choice]
        keep=best >= max(5.,float(cfg.edge_threshold))
        if int(keep.sum()) < int(cfg.edge_min_inliers):
            return None, int(keep.sum()), float('nan')
        hits=probes[np.arange(n),choice,:][keep]
        # Iterative trimmed fit rejects isolated fingers and background clutter.
        for _ in range(3):
            if len(hits) < cfg.edge_min_inliers:
                return None, len(hits), float('nan')
            line=_EdgeHelpers.fit_line(hits)
            origin,direction=line
            errs=np.abs((hits[:,0]-origin[0])*direction[1] -
                        (hits[:,1]-origin[1])*direction[0])
            threshold=max(1.0,min(float(diag)*cfg.max_edge_residual_ratio,3.2))
            ok=errs<=threshold
            if int(ok.sum()) == len(hits):break
            hits=hits[ok]
        if len(hits) < cfg.edge_min_inliers:
            return None,len(hits),float('nan')
        line=_EdgeHelpers.fit_line(hits)
        origin,direction=line
        residual=float(np.median(np.abs((hits[:,0]-origin[0])*direction[1] -
                                        (hits[:,1]-origin[1])*direction[0])))
        if residual > min(float(diag)*cfg.max_edge_residual_ratio,3.2):
            return None,len(hits),residual
        return line,len(hits),residual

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
    p.add_argument('--shift-ratio',type=float,default=.025)
    p.add_argument('--deform-ratio',type=float,default=.015)
    p.add_argument('--edge-min-inliers',type=int,default=7)
    p.add_argument('--edge-threshold',type=float,default=12.)
    p.add_argument('--max-edge-residual-ratio',type=float,default=.011)
    p.add_argument('--min-klt-points',type=int,default=6)
    p.add_argument('--klt-fb-px',type=float,default=2.0)
    p.add_argument('--klt-ransac-px',type=float,default=3.0)
    p.add_argument('--max-fusion-disagreement-ratio',type=float,default=.025,
                   help='If KLT and edge corners disagree more than this fraction of screen diagonal, reject edge fit')
    p.add_argument('--max-klt-steps-without-edge',type=int,default=4,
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
    p.add_argument('--max-corner-step-px', type=float, default=8.0,
                   help='Maximum displacement of any single corner per adjacent frame')
    p.add_argument('--max-deform-step-px', type=float, default=4.5,
                   help='Maximum relative deformation (after subtracting common translation)')
    p.add_argument('--max-area-change-ratio', type=float, default=.06,
                   help='Maximum screen area fractional change in one frame')
    p.add_argument('--max-fusion-disagreement-px', type=float, default=8.0,
                   help='Maximum disagreement of KLT and edge corner estimates')
    p.add_argument('--max-contour-correction-px', type=float, default=3.5,
                   help='Maximum accepted contour shift from KLT pose (not per-axis)')
    p.add_argument('--max-last-edge-drift-ratio', type=float, default=.09,
                   help='Max drift since last independently edge-confirmed pose')
    p.add_argument('--min-recovery-inliers', type=int, default=12,
                   help='Minimum KLT inliers for a short KLT-only recovery')
    p.add_argument('--min-recovery-inlier-ratio', type=float, default=.5,
                   help='Minimum fraction of KLT inliers for short KLT-only recovery')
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
def run_side(cap, anchor, indices, q0, samples, cfg):
    """Conservative tracking away from anchor in either direction.

    Distinguish a confirmed quad from predictions. A drifted/unsupported pose
    must NOT be propagated as a trusted measurement or emitted to Step 4.
    """
    outcomes = {}
    prevgray = cv2.cvtColor(E.frame_at(cap, anchor), cv2.COLOR_BGR2GRAY)
    accepted = np.asarray(q0, np.float32).copy()
    points = safe_restart_points(prevgray, accepted,
                                 np.asarray(samples, np.float32).reshape(-1, 2))
    last_edge_confirmed = accepted.copy()
    klt_only_streak = 0
    unsupported_streak = 0
    lost_streak = 0
    last_output = None
    for idx in indices:
        gray = cv2.cvtColor(E.frame_at(cap, idx), cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        kp, next_points, n, ratio, kreason, model, reproj = _klt_motion(
            prevgray, gray, points, accepted, cfg)
        kvalid = False
        kshift = kdeform = np.nan
        if kp is not None:
            kvalid, reason_k, kshift, kdeform = plausible(kp, accepted, w, h, cfg)
            if not kvalid:
                kreason = reason_k

        pred = kp if kvalid else accepted
        ep, counts, residuals, ereason = edge_candidate(gray, pred, cfg)
        evalid = False
        eshift = edeform = disagreement = np.nan
        if ep is not None:
            evalid, ereason, eshift, edeform = plausible(ep, accepted, w, h, cfg)
            if kvalid:
                disagreement = float(np.max(np.linalg.norm(ep-kp, axis=1)))
                disagreement_limit = min(cfg.max_fusion_disagreement_px,
                                         size(accepted)*cfg.max_fusion_disagreement_ratio)
                if disagreement > disagreement_limit:
                    evalid, ereason = False, 'edge_klt_disagreement'
            else:
                # A plausible edge on its own can be a line on a finger or a
                # nearby object. Do not silently relock with no motion evidence.
                evalid, ereason = False, 'edge_without_valid_klt'

        output = None
        status = 'lost'
        reason = 'unverified'
        correction_px = np.nan
        supported_sides = 0
        if evalid:
            accepted = np.asarray(ep, np.float32).copy()
            output = accepted.copy()
            status, reason = 'tracked', 'edge_klt_confirmed'
            klt_only_streak = unsupported_streak = lost_streak = 0
            last_edge_confirmed = accepted.copy()
            points = safe_restart_points(gray, accepted, next_points)
        elif kvalid:
            klt_only_streak += 1
            # An uninterrupted long KLT-only track is NOT automatically trusted,
            # even if its contours appear edge-like. Require regular confirmation.
            if klt_only_streak > cfg.max_klt_steps_without_edge:
                status, reason = 'lost', 'klt_only_limit'
                lost_streak += 1
                # Keeping accepted frozen intentionally prevents error cascading.
                points = safe_restart_points(gray, accepted, project_edge_points(accepted))
            else:
                blurred = cv2.GaussianBlur(gray, (3, 3), 0)
                gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
                mag = cv2.magnitude(gx, gy)
                threshold = max(30., float(np.percentile(mag[::8, ::8], 80)))
                refined, sides = _refine_translation(
                    (gx, gy, threshold), kp, cfg.edge_search_px)
                correction_px = float(np.max(np.linalg.norm(refined-kp, axis=1)))
                supported_sides = int(sum(
                    s >= cfg.edge_support_threshold for s in sides))
                # The original V3 did NOT recheck plausibility after refinement.
                refine_ok, refine_reason, _, _ = plausible(refined, accepted, w, h, cfg)
                within_correction = correction_px <= cfg.max_contour_correction_px
                drift_px = float(np.max(np.linalg.norm(refined-last_edge_confirmed, axis=1)))
                within_drift = drift_px <= size(last_edge_confirmed)*cfg.max_last_edge_drift_ratio
                enough_points = (n >= max(cfg.min_klt_points, cfg.min_recovery_inliers)
                                 and ratio >= cfg.min_recovery_inlier_ratio)
                contour_ok = (supported_sides >= cfg.min_supported_sides
                              and refine_ok and within_correction and within_drift
                              and enough_points)
                if contour_ok:
                    candidate = np.asarray(refined, np.float32)
                    reason = f'contour_supported_{model}'
                    unsupported_streak = 0
                else:
                    candidate = np.asarray(kp, np.float32)
                    unsupported_streak += 1
                    # Even without gradients, allow only a SINGLE high-confidence
                    # KLT frame; next frame must have independent confirmation.
                    fallback_drift = float(np.max(np.linalg.norm(candidate-last_edge_confirmed, axis=1)))
                    short_ok = (unsupported_streak <= cfg.max_unsupported_frames
                                and enough_points
                                and fallback_drift <= size(last_edge_confirmed)*cfg.max_last_edge_drift_ratio)
                    reason = 'short_klt_no_contour' if short_ok else (
                        'contour_correction_exceeded' if not within_correction else
                        'refined_'+refine_reason if not refine_ok else
                        'edge_anchor_drift' if not within_drift else
                        'insufficient_contour_support')
                    contour_ok = short_ok
                if contour_ok:
                    accepted = candidate.copy()
                    output = accepted.copy()
                    status = 'recovered'
                    lost_streak = 0
                    points = safe_restart_points(gray, accepted, next_points)
                else:
                    lost_streak += 1
                    # No assumption that last-frame phone stays fixed in the future.
                    # We do not issue unvalidated coordinates to Step 4.
                    points = safe_restart_points(gray, accepted,
                                                 project_edge_points(accepted))
        else:
            klt_only_streak += 1
            unsupported_streak += 1
            lost_streak += 1
            reason = f'edge:{ereason};klt:{kreason}'
            points = safe_restart_points(gray, accepted, project_edge_points(accepted))

        shift_accepted = (float(np.max(np.linalg.norm(output - last_output, axis=1)))
                          if output is not None and last_output is not None else np.nan)
        # Note: last_output is only for the diagnostic and not for tracking.
        outcomes[idx] = (output, status, reason, counts, residuals, n, ratio,
                         kshift, kdeform, eshift, edeform, disagreement,
                         klt_only_streak, correction_px, supported_sides,
                         shift_accepted, lost_streak)
        last_output = output.copy() if output is not None else None
        prevgray = gray
    return outcomes

def main():
    cfg=get_args()
    info=json.loads(cfg.meta.read_text(encoding='utf-8'))
    src=cfg.video or Path(info['source_video'])
    cap=cv2.VideoCapture(str(src))
    if not cap.isOpened():raise FileNotFoundError(src)
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        start=int(info['start_frame']);end=int(info['end_frame']);anchor=int(info['anchor_frame'])
        if not(0<=start<=end<total and 0<=anchor<total and fps>0):raise ValueError('Invalid frames')
        frame=E.frame_at(cap,anchor)
        if cfg.edge_points_json:
            obj=json.loads(cfg.edge_points_json.read_text(encoding='utf-8'))
            samples=np.asarray(obj['edge_points'] if isinstance(obj,dict) else obj,dtype=np.float64).reshape(4,3,2)
            quad=E.lines_to_quad([E.fit_line(x) for x in samples])
            if not E.valid_quad(quad,w,h):raise ValueError('Invalid edge points')
        else:
            print('[Step3 hybrid] Click phone center; select 3 points each edge in order: TL-TR, TR-BR, BR-BL, BL-TL')
            quad,samples=E.select_edges(frame,cfg.select_zoom)
        cfg.out.mkdir(parents=True,exist_ok=True)
        (cfg.out/'phone_anchor.json').write_text(json.dumps({'anchor_frame':anchor,
          'corners':{n:[float(v) for v in q] for n,q in zip(E.NAMES,quad)},
          'edge_points':np.asarray(samples).tolist()},indent=2),encoding='utf-8')
        cv2.imwrite(str(cfg.out/'phone_anchor.jpg'),E.overlay(frame,anchor,quad,'anchor'))
        base=(quad,'anchor','anchor',[0]*4,[0.]*4,12,1.,0.,0.,0.,0.,0.,0,np.nan,0,np.nan,0)
        results={anchor:base}
        if end>anchor:results.update(run_side(cap,anchor,range(anchor+1,end+1),quad,samples,cfg))
        if start<anchor:results.update(run_side(cap,anchor,range(anchor-1,start-1,-1),quad,samples,cfg))
        cols=['frame','time_sec','status','inliers','inlier_ratio']+[f'{n}_{d}' for n in E.NAMES for d in ('x','y')]
        dcols=['frame','status','reason','klt_inliers','klt_inlier_ratio',
          'klt_shift_px','klt_deform_px','edge_shift_px','edge_deform_px','edge_klt_disagreement_px',
          'klt_only_streak','contour_correction_px','contour_supported_sides',
          'accepted_corner_jump_px','lost_streak']+[f'edge_{i+1}_points' for i in range(4)]+[f'edge_{i+1}_residual_px' for i in range(4)]
        writer=cv2.VideoWriter(str(cfg.out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():raise RuntimeError('Could not open video writer')
        counts={'anchor':0,'tracked':0,'recovered':0,'lost':0}
        try:
            with (cfg.out/'phone_corners.csv').open('w',newline='',encoding='utf-8') as fo, \
                 (cfg.out/'hybrid_diagnostics.csv').open('w',newline='',encoding='utf-8') as fd:
                cw=csv.DictWriter(fo,fieldnames=cols);cw.writeheader()
                dw=csv.DictWriter(fd,fieldnames=dcols);dw.writeheader()
                for fi in range(start,end+1):
                    (q,status,reason,ec,er,kn,kr,ks,kd,es,ed,dis,streak,
                     correction_px,supported_sides,corner_jump,lost_run)=results.get(fi,
                        (None,'lost','not_checked',[0]*4,[np.nan]*4,0,0,
                         np.nan,np.nan,np.nan,np.nan,np.nan,0,np.nan,0,np.nan,0))
                    counts[status]+=1
                    row=dict(frame=fi,time_sec=round(fi/fps,5),status=status,
                             inliers=sum(ec) if status=='tracked' else kn,inlier_ratio=round(kr,4))
                    for j,name in enumerate(E.NAMES):
                        for dim,k in (('x',0),('y',1)):
                            row[f'{name}_{dim}']=round(float(q[j,k]),3) if q is not None else ''
                    cw.writerow(row)
                    diag=dict(frame=fi,status=status,reason=reason,klt_inliers=kn,klt_inlier_ratio=round(kr,4),
                        klt_shift_px=ks,klt_deform_px=kd,edge_shift_px=es,edge_deform_px=ed,
                        edge_klt_disagreement_px=dis,klt_only_streak=streak,
                        contour_correction_px=correction_px,contour_supported_sides=supported_sides,
                        accepted_corner_jump_px=corner_jump,lost_streak=lost_run)
                    for i in range(4):diag[f'edge_{i+1}_points']=ec[i];diag[f'edge_{i+1}_residual_px']=er[i]
                    dw.writerow(diag)
                    im=E.overlay(E.frame_at(cap,fi),fi,q,status,ec)
                    cv2.putText(im,reason[:75],(12,52),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),2)
                    writer.write(im)
                    if cfg.show:
                        cv2.imshow('Step3 hybrid preview',cv2.resize(im,(960,540)))
                        if cv2.waitKey(1)&255 in (27,ord('q')):
                            cfg.show=False;cv2.destroyWindow('Step3 hybrid preview')
        finally:
            writer.release()
            if cfg.show:cv2.destroyAllWindows()
        print('[DONE] Step 3 hybrid V4 conservative',counts,'valid',end-start+1-counts['lost'],'/',end-start+1)
        print(' ',(cfg.out/'phone_corners.csv').resolve())
        print(' ',(cfg.out/'hybrid_diagnostics.csv').resolve())
        print(' ',(cfg.out/'phone_overlay.mp4').resolve())
    finally:cap.release()
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt as e:
        print('[CANCELLED]',e)
        raise SystemExit(1)
