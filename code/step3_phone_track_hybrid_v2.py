"""UnlockHolmes Step 3 hybrid v2: 12 manually selected edge points + optical flow + edge fitting.

Place this file NEXT TO step3_phone_track_edges.py (imports its selection and edge functions).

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

import step3_phone_track_edges as E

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

    p.add_argument('--shift-ratio',type=float,default=.045)

    p.add_argument('--deform-ratio',type=float,default=.028)

    p.add_argument('--edge-min-inliers',type=int,default=7)

    p.add_argument('--edge-threshold',type=float,default=12.)

    p.add_argument('--max-edge-residual-ratio',type=float,default=.011)

    p.add_argument('--min-klt-points',type=int,default=6)

    p.add_argument('--klt-fb-px',type=float,default=2.5)

    p.add_argument('--klt-ransac-px',type=float,default=3.0)

    p.add_argument('--max-fusion-disagreement-ratio',type=float,default=.03,

                   help='If KLT and edge corners disagree more than this fraction of screen diagonal, reject edge fit')

    p.add_argument('--max-klt-steps-without-edge',type=int,default=8,

                   help='How many consecutive frames trusted KLT alone can support')

    p.add_argument('--adaptive-klt-max-steps',type=int,default=40,
                   help='Maximum consecutive KLT-only frames when extra confidence checks pass')
    p.add_argument('--adaptive-min-inliers',type=int,default=15,
                   help='Minimum RANSAC KLT inliers for long KLT-only sequences')
    p.add_argument('--adaptive-min-inlier-ratio',type=float,default=.35,
                   help='Minimum inlier fraction for long KLT-only sequences')
    p.add_argument('--adaptive-max-anchor-drift-ratio',type=float,default=.35,
                   help='Maximum predicted displacement from last edge-confirmed quad, relative to its diagonal')
    return p.parse_args()

def size(q):

    return float(np.linalg.norm(np.asarray(q).max(axis=0)-np.asarray(q).min(axis=0)))

def plausible(q,ref,w,h,cfg,steps=1):

    if not E.valid_quad(np.asarray(q,dtype=np.float32),w,h):

        return False,'invalid_quad',float('nan'),float('nan')

    diag=size(ref)

    move=np.asarray(q)-np.asarray(ref)

    sh=float(np.max(np.linalg.norm(move,axis=1)))

    df=float(np.max(np.linalg.norm(move-move.mean(axis=0),axis=1)))

    # Per-frame bound is applied to sequential observations, not to all-time anchor drift.
    allow=max(1,steps)

    if sh>diag*cfg.shift_ratio*allow:

        return False,'shift_exceeded',sh,df

    if df>diag*cfg.deform_ratio*allow:

        return False,'deformation_exceeded',sh,df

    area=abs(float(cv2.contourArea(np.asarray(q,dtype=np.float32))))

    prev=abs(float(cv2.contourArea(np.asarray(ref,dtype=np.float32))))

    if not .84**allow<=area/prev<=1.19**allow:

        return False,'area_change_exceeded',sh,df

    return True,'ok',sh,df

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

def run_side(cap,anchor,indices,q0,samples,cfg):
    """Keep a private prediction even when the quad is withheld from Step 4.

    An unverified quad is *never* called edge-confirmed. After the normal
    fallback window, KLT output is allowed only with stronger checks.
    """
    outcomes={}
    prevgray=cv2.cvtColor(E.frame_at(cap,anchor),cv2.COLOR_BGR2GRAY)
    q_est=np.asarray(q0,dtype=np.float32).copy()  # internal prediction
    q_confirmed=q_est.copy()                      # last independently edge-confirmed location
    points=safe_restart_points(prevgray,q_est,np.asarray(samples,dtype=np.float32).reshape(-1,2))
    unverified=0

    for idx in indices:
        gray=cv2.cvtColor(E.frame_at(cap,idx),cv2.COLOR_BGR2GRAY)
        M,next_points,n,ratio,klt_reason=klt_model(prevgray,gray,points,cfg)
        kp=apply_affine(q_est,M) if M is not None else None
        kvalid=False;kreason=klt_reason;kshift=kdeform=np.nan
        if kp is not None:
            kvalid,kreason,kshift,kdeform=plausible(kp,q_est,gray.shape[1],gray.shape[0],cfg)
        prediction=kp if kvalid else q_est
        ep,counts,residuals,edge_reason=edge_candidate(gray,prediction,cfg)
        evalid=False;ereason=edge_reason;eshift=edeform=np.nan
        disagreement=np.nan
        if ep is not None:
            evalid,ereason,eshift,edeform=plausible(ep,q_est,gray.shape[1],gray.shape[0],cfg)
            if kvalid:
                disagreement=float(np.max(np.linalg.norm(ep-kp,axis=1)))
            if evalid and kvalid and disagreement>size(q_est)*cfg.max_fusion_disagreement_ratio:
                evalid=False;ereason='edge_klt_disagreement'

        # Distance from the most recent *independently* edge-confirmed pose.
        drift=(float(np.max(np.linalg.norm(kp-q_confirmed,axis=1)))
               if kvalid else float('nan'))
        strong=(kvalid and n>=cfg.adaptive_min_inliers and
                ratio>=cfg.adaptive_min_inlier_ratio and
                drift<=size(q_confirmed)*cfg.adaptive_max_anchor_drift_ratio)

        if evalid:
            q_est=ep.astype(np.float32)
            q_confirmed=q_est.copy()
            output=q_est.copy()
            status='tracked';reason='edge_confirmed';unverified=0
        elif kvalid:
            # Always advance the *internal* pose when a valid frame-to-frame
            # observation exists, even if we decline to publish a quad.
            q_est=kp.astype(np.float32)
            unverified+=1
            if unverified<=cfg.max_klt_steps_without_edge:
                output=q_est.copy();status='recovered';reason='klt_fallback_'+ereason
            elif unverified<=cfg.adaptive_klt_max_steps and strong:
                output=q_est.copy();status='recovered';reason='klt_extended_validated_'+ereason
            else:
                output=None;status='lost'
                reason=('klt_unverified_quality_or_drift' if not strong
                        else 'klt_unverified_time_limit')
        else:
            output=None;status='lost';reason='edge:'+ereason+';klt:'+kreason
            unverified+=1

        # KLT features are tied to consecutive real images, not to the last
        # quad written to output. Keep their state in lockstep with q_est.
        if M is not None and kvalid:
            points=next_points.astype(np.float32)
        elif status=='tracked' or len(points)<cfg.min_klt_points:
            points=safe_restart_points(gray,q_est,project_edge_points(q_est))
        if status=='tracked' and n>=cfg.min_klt_points:
            points=safe_restart_points(gray,q_est,points)

        outcomes[idx]=(output,status,reason,counts,residuals,
                       n,ratio,kshift,kdeform,eshift,edeform,disagreement,unverified)
        prevgray=gray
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

        base=(quad,'anchor','anchor',[0]*4,[0.]*4,12,1.,0.,0.,0.,0.,0.,0)

        results={anchor:base}

        if end>anchor:results.update(run_side(cap,anchor,range(anchor+1,end+1),quad,samples,cfg))

        if start<anchor:results.update(run_side(cap,anchor,range(anchor-1,start-1,-1),quad,samples,cfg))

        cols=['frame','time_sec','status','inliers','inlier_ratio']+[f'{n}_{d}' for n in E.NAMES for d in ('x','y')]

        dcols=['frame','status','reason','klt_inliers','klt_inlier_ratio',

          'klt_shift_px','klt_deform_px','edge_shift_px','edge_deform_px','edge_klt_disagreement_px',

          'klt_only_streak']+[f'edge_{i+1}_points' for i in range(4)]+[f'edge_{i+1}_residual_px' for i in range(4)]

        writer=cv2.VideoWriter(str(cfg.out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))

        if not writer.isOpened():raise RuntimeError('Could not open video writer')

        counts={'anchor':0,'tracked':0,'recovered':0,'lost':0}

        try:

            with (cfg.out/'phone_corners.csv').open('w',newline='',encoding='utf-8') as fo, \
                 (cfg.out/'hybrid_diagnostics.csv').open('w',newline='',encoding='utf-8') as fd:

                cw=csv.DictWriter(fo,fieldnames=cols);cw.writeheader()

                dw=csv.DictWriter(fd,fieldnames=dcols);dw.writeheader()

                for fi in range(start,end+1):

                    q,status,reason,ec,er,kn,kr,ks,kd,es,ed,dis,streak=results.get(fi,

                        (None,'lost','not_checked',[0]*4,[np.nan]*4,0,0,np.nan,np.nan,np.nan,np.nan,np.nan,0))

                    counts[status]+=1

                    row=dict(frame=fi,time_sec=round(fi/fps,5),status=status,

                             inliers=sum(ec) if status=='tracked' else kn,inlier_ratio=round(kr,4))

                    for j,name in enumerate(E.NAMES):

                        for dim,k in (('x',0),('y',1)):

                            row[f'{name}_{dim}']=round(float(q[j,k]),3) if q is not None else ''

                    cw.writerow(row)

                    diag=dict(frame=fi,status=status,reason=reason,klt_inliers=kn,klt_inlier_ratio=round(kr,4),

                        klt_shift_px=ks,klt_deform_px=kd,edge_shift_px=es,edge_deform_px=ed,

                        edge_klt_disagreement_px=dis,klt_only_streak=streak)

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

        print('[DONE] Step 3 hybrid',counts,'valid',end-start+1-counts['lost'],'/',end-start+1)

        print(' ',(cfg.out/'phone_corners.csv').resolve())

        print(' ',(cfg.out/'hybrid_diagnostics.csv').resolve())

        print(' ',(cfg.out/'phone_overlay.mp4').resolve())

    finally:cap.release()

if __name__=='__main__':

    try:main()

    except KeyboardInterrupt as e:

        print('[CANCELLED]',e)

        raise SystemExit(1)
