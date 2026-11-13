
"""Video fingertip tracker v5: manual seed + bidirectional optical flow,
plus automatic phone-screen corner tracking via the SAME optical flow.
 
Purpose: diagnose/track a fingertip on a consent-based test gesture video.
Unlike previous versions, this does NOT assume MediaPipe landmark 8 is correct.
When tracking is uncertain, a frame is marked missing rather than replaced by
an arbitrary hand landmark. This is NOT guaranteed to recover every frame.
 
NEW in v5: --select-screen used to click the four phone-screen corners ONCE
at the anchor frame and then hold that single polygon fixed for the whole
clip. It now tracks each of those four corners frame-by-frame with the same
Lucas-Kanade optical flow (cv2.calcOpticalFlowPyrLK) already used for the
fingertip, so the screen ROI follows the phone even if the camera or the
phone moves (e.g. the phone is held in a hand rather than lying flat). You
still click the four corners only once, at the anchor frame; everything
after that is automatic.
 
Examples:
  python finger_trajectory_pilot_v4.py input.mp4 --anchor-frame 7 --pick-tip
  python finger_trajectory_pilot_v4.py input.mp4 --anchor-frame 7 --seed 477 714
  python finger_trajectory_pilot_v4.py input.mp4 --anchor-frame 7 --pick-tip --select-screen
 
Requires: pip install opencv-python numpy matplotlib
"""
 
import argparse
import csv
import math
import shutil
import tempfile
import time
from pathlib import Path
 
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
 
 
def click_points(frame, title, required=1, timeout=180):
    h, w = frame.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    ww, hh = round(w*scale), round(h*scale)
    points = []
    print(f'[ACTION] {title}: click {required} point(s), then ENTER or SPACE. R=reset, ESC=cancel.', flush=True)
    def callback(event, x, y, flags, user_data):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= required:
                points.clear()
            points.append((x/scale, y/scale))
    start = time.monotonic()
    try:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, callback)
        while True:
            canvas = cv2.resize(frame, (ww, hh)).copy()
            for i,(x,y) in enumerate(points):
                p = (round(x*scale),round(y*scale))
                cv2.circle(canvas,p,7,(255,0,255),-1)
                cv2.putText(canvas,str(i+1),(p[0]+8,p[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,0,255),2)
            cv2.putText(canvas, f'{len(points)}/{required} | ENTER=confirm | R=reset | ESC=cancel',
                        (12,30),cv2.FONT_HERSHEY_SIMPLEX,.54,(0,0,0),4)
            cv2.putText(canvas, f'{len(points)}/{required} | ENTER=confirm | R=reset | ESC=cancel',
                        (12,30),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),2)
            cv2.imshow(title,canvas)
            key=cv2.waitKey(30)&0xFF
            if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                raise RuntimeError('Selection window was closed.')
            if time.monotonic()-start>timeout:
                raise RuntimeError('Selection timeout; try --seed X Y instead.')
            if key==27:
                raise RuntimeError('Selection cancelled.')
            if key in (ord('r'),ord('R'),8):points.clear()
            if key in (13,10,32) and len(points)==required:
                return np.asarray(points,dtype=np.float32)
    except cv2.error as e:
        raise RuntimeError('OpenCV GUI is unavailable; use --seed X Y.') from e
    finally:
        try:cv2.destroyWindow(title)
        except cv2.error:pass
 
 
def safe_open_video(path,temp_dir):
    # Avoid Windows OpenCV non-ASCII path problems.
    safe=temp_dir/('source'+path.suffix.lower())
    shutil.copyfile(path,safe)
    cap=cv2.VideoCapture(str(safe))
    if not cap.isOpened():raise RuntimeError(f'Cannot open video: {path}')
    return cap, safe
 
 
def load_grays(cap, count_hint, report_every):
    gray_frames=[]
    print('Loading video frames...',flush=True)
    while True:
        ok,frame=cap.read()
        if not ok:break
        gray_frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
        if len(gray_frames)%report_every==0:
            print(f'  Loaded {len(gray_frames)}/{count_hint if count_hint>0 else "?"}',flush=True)
    if not gray_frames:raise RuntimeError('Video has no readable frames')
    return gray_frames
 
 
def roi_contains(point,poly,margin):
    if poly is None:return True
    return cv2.pointPolygonTest(poly,tuple(map(float,point)),True)>=-float(margin)
 
 
def lk_step(gray_a,gray_b,p,max_step,fb_threshold,photometric_threshold):
    """Forward-backward checked pyramidal LK, with local appearance check.
 
    This is the single shared optical-flow primitive: it is used both for the
    fingertip (below) and for the four phone-screen corners (further below).
    Given one point in frame A, it returns where that point moved to in frame
    B - this is exactly the "find it once, then let the tracker follow it"
    behavior, applied to whichever point you hand it.
    """
    old=np.asarray(p,dtype=np.float32).reshape(1,1,2)
    params=dict(winSize=(31,31),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,35,.005),
                minEigThreshold=1e-5)
    forward,st1,_=cv2.calcOpticalFlowPyrLK(gray_a,gray_b,old,None,**params)
    if forward is None or st1 is None or st1[0,0]!=1:
        return None,'lk_failed',None
    backward,st2,_=cv2.calcOpticalFlowPyrLK(gray_b,gray_a,forward,None,**params)
    if backward is None or st2 is None or st2[0,0]!=1:
        return None,'backcheck_failed',None
    new=forward[0,0].astype(float)
    fb=float(np.linalg.norm(backward[0,0]-old[0,0]))
    displacement=float(np.linalg.norm(new-old[0,0]))
    h,w=gray_a.shape
    if not np.isfinite(new).all() or not (0<=new[0]<w and 0<=new[1]<h):
        return None,'outside_image',fb
    if fb>fb_threshold:return None,'backcheck_rejected',fb
    if displacement>max_step:return None,'jump_rejected',fb
    # Correlation of a *small* region around the moving location. A uniform
    # patch cannot be evaluated reliably; let the LK back-check decide.
    patch_a=cv2.getRectSubPix(gray_a,(17,17),tuple(map(float,old[0,0])))
    patch_b=cv2.getRectSubPix(gray_b,(17,17),tuple(map(float,new)))
    if patch_a.std()>8 and patch_b.std()>8:
        a=patch_a.astype(np.float32)-float(patch_a.mean())
        b=patch_b.astype(np.float32)-float(patch_b.mean())
        corr=float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
        if corr<photometric_threshold:
            return None,'appearance_rejected',fb
    return new,'flow',fb
 
 
def propagate(grays,anchor,pt,direction,output,status,fb_errors,max_step,fb_threshold,
              appearance_threshold,poly_lookup,screen_margin):
    """Trace the FINGERTIP from anchor toward one end. Stop (do not invent
    coordinates) at loss.
 
    poly_lookup(t) returns the screen polygon to test against at frame t (or
    None if no screen was selected). It used to be a single fixed polygon;
    now it can be a per-frame polygon supplied by track_screen_corners(),
    so the allowed region follows the phone instead of staying static.
    """
    pos=np.asarray(pt,dtype=float)
    t=anchor+direction
    while 0<=t<len(grays):
        nxt,why,fb=lk_step(grays[t-direction],grays[t],pos,max_step,fb_threshold,appearance_threshold)
        if nxt is None:
            status[t]=why
            break
        if not roi_contains(nxt,poly_lookup(t),screen_margin):
            status[t]='outside_screen';break
        output[t]=nxt
        status[t]='flow'
        fb_errors[t]=fb
        pos=nxt
        t+=direction
    # Frames beyond a lost tracking point are deliberately left as NaN.
 
 
def propagate_corner(grays,anchor,pt,direction,output,status,max_step,fb_threshold,
                      appearance_threshold):
    """NEW: trace ONE phone-screen corner across frames, using the exact same
    lk_step() primitive as the fingertip above - this is the "find it once,
    then follow it automatically" tracker.
 
    Corners differ from the fingertip in one way: if a corner's track is
    lost for a frame (e.g. motion blur, a hand occluding it), we FREEZE it at
    its last known position rather than leaving it missing. Downstream
    homography needs four corners on every frame to build a valid
    perspective transform, so a frozen-but-flagged corner is more useful
    than a gap. The frozen frames are still recorded in `status` so this is
    visible and auditable rather than silently guessed.
    """
    pos=np.asarray(pt,dtype=float)
    t=anchor+direction
    while 0<=t<len(grays):
        nxt,why,_fb=lk_step(grays[t-direction],grays[t],pos,max_step,fb_threshold,appearance_threshold)
        if nxt is None:
            output[t]=pos
            status[t]=f'frozen:{why}'
            t+=direction
            continue
        output[t]=nxt
        status[t]='flow'
        pos=nxt
        t+=direction
 
 
def track_screen_corners(grays,anchor_frame,anchor_corners,max_step,fb_threshold,
                          appearance_threshold):
    """NEW: run propagate_corner() independently for each of the 4 corners
    clicked once at the anchor frame, returning a (n_frames, 4, 2) array -
    i.e. the phone's screen polygon for every frame, fully automatic from a
    single manual click at the anchor frame.
    """
    n=len(grays)
    corners=np.full((n,4,2),np.nan,dtype=float)
    statuses=[['untracked']*4 for _ in range(n)]
    for c in range(4):
        corners[anchor_frame,c]=anchor_corners[c]
        statuses[anchor_frame][c]='manual_anchor'
        out_c=corners[:,c,:]
        st_c=[row[c] for row in statuses]
        for direction in (-1,1):
            propagate_corner(grays,anchor_frame,anchor_corners[c],direction,out_c,st_c,
                              max_step,fb_threshold,appearance_threshold)
        for t in range(n):
            statuses[t][c]=st_c[t]
    return corners,statuses
 
 
def plot_trajectory(positions,where):
    xs=positions[:,0];ys=positions[:,1]
    good=np.isfinite(xs)&np.isfinite(ys)
    fig,ax=plt.subplots(figsize=(7,7))
    ax.plot(xs,ys,'.-',linewidth=1.5,markersize=3,label='LK optical flow')
    if good.any():
        ids=np.flatnonzero(good)
        ax.scatter(xs[ids[0]],ys[ids[0]],s=80,label='First valid',zorder=4)
        ax.scatter(xs[ids[-1]],ys[ids[-1]],marker='x',s=80,label='Last valid',zorder=4)
        ax.legend()
    ax.set_title('Fingertip optical-flow trajectory (gaps = tracking lost)')
    ax.set_xlabel('x (px)');ax.set_ylabel('y (px)');ax.invert_yaxis()
    ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(where,dpi=160);plt.close(fig)
 
 
def render_video(safe_path,dest,fps,w,h,positions,status,poly_lookup,report_every):
    cap=cv2.VideoCapture(str(safe_path))
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():raise RuntimeError('VideoWriter failed. Check OpenCV codecs.')
    trail=[];prev_valid=False
    try:
        for t in range(len(positions)):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Video read failed at frame {t}')
            poly=poly_lookup(t)
            if poly is not None:cv2.polylines(frame,[poly],True,(0,215,255),2,cv2.LINE_AA)
            valid=bool(np.isfinite(positions[t]).all())
            if valid:
                p=tuple(np.rint(positions[t]).astype(int))
                if not prev_valid:trail.append([p])
                else:trail[-1].append(p)
                cv2.circle(frame,p,8,(0,255,0),-1)
            prev_valid=valid
            for stroke in trail:
                if len(stroke)>1:
                    cv2.polylines(frame,[np.asarray(stroke,dtype=np.int32)],False,(0,255,0),2,cv2.LINE_AA)
            label=f'Frame {t} | {status[t]} | Tip: {"YES" if valid else "NO"}'
            cv2.putText(frame,label,(20,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(frame,label,(20,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
            writer.write(frame)
            if (t+1)%report_every==0:print(f'  Rendered {t+1}/{len(positions)} frames',flush=True)
    finally:
        cap.release();writer.release()
 
 
def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('video',type=Path)
    parser.add_argument('--anchor-frame',type=int,default=7)
    choose=parser.add_mutually_exclusive_group()
    choose.add_argument('--pick-tip',action='store_true',help='click the ACTUAL fingertip; recommended')
    choose.add_argument('--seed',nargs=2,type=float,metavar=('X','Y'),help='skip GUI using video pixel coordinates')
    parser.add_argument('--select-screen',action='store_true',
                         help='click four phone-screen corners ONCE at the anchor frame; '
                              'they are then tracked automatically every frame with optical flow')
    parser.add_argument('--out',type=Path,default=None,help='override default tracking output directory')
    parser.add_argument('--screen-margin',type=float,default=30.,help='allowed margin outside screen polygon (px)')
    parser.add_argument('--max-step',type=float,default=65.,help='max fingertip movement in one frame (px)')
    parser.add_argument('--max-fb-error',type=float,default=4.,help='max forward-backward optical-flow error (px)')
    parser.add_argument('--min-correlation',type=float,default=0.35,help='min local patch correlation')
    parser.add_argument('--corner-max-step',type=float,default=40.,
                         help='max phone-corner movement in one frame (px); raise this if the phone is handheld')
    parser.add_argument('--corner-max-fb-error',type=float,default=3.,
                         help='max forward-backward optical-flow error for corners (px)')
    parser.add_argument('--corner-min-correlation',type=float,default=0.4,
                         help='min local patch correlation for corners')
    parser.add_argument('--progress-every',type=int,default=10)
    args=parser.parse_args()
    path=args.video.expanduser().resolve()
    if not path.is_file():parser.error(f'File not found: {path}')
    if args.anchor_frame<0 or args.progress_every<1 or args.max_step<=0 or args.max_fb_error<=0:
        parser.error('Invalid anchor frame / thresholds')
    output=(args.out.expanduser().resolve() if args.out is not None else path.parent/(path.stem+'_results_v4'))
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='tipflow_') as td:
        tmp=Path(td)
        cap,safe_path=safe_open_video(path,tmp)
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps<1:fps=30.
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if w<1 or h<1:raise RuntimeError('Invalid video dimensions')
        grays=load_grays(cap,total,args.progress_every)
        cap.release()
        n=len(grays)
        if args.anchor_frame>=n:raise RuntimeError(f'Anchor frame must be < {n}')
        print(f'Video: {w}x{h}, {fps:.2f} fps, {n} frames',flush=True)
        anchor_color_cap=cv2.VideoCapture(str(safe_path))
        anchor_color_cap.set(cv2.CAP_PROP_POS_FRAMES,args.anchor_frame)
        ok,anchor_image=anchor_color_cap.read();anchor_color_cap.release()
        if not ok:raise RuntimeError('Unable to read anchor frame')
 
        corners_per_frame=None
        corner_status=None
        if args.select_screen:
            pts=click_points(anchor_image,'Select 4 screen corners',required=4)
            hull=cv2.convexHull(pts).reshape(-1,2)
            if len(hull)!=4 or cv2.contourArea(hull.astype(np.float32))<100:
                raise RuntimeError('Four corners do not form a valid screen polygon')
            print('Tracking phone-screen corners across all frames (same optical flow as the fingertip)...',flush=True)
            corners_per_frame,corner_status=track_screen_corners(
                grays,args.anchor_frame,hull.astype(float),
                args.corner_max_step,args.corner_max_fb_error,args.corner_min_correlation)
 
        def poly_at(t):
            if corners_per_frame is None:return None
            pts_t=corners_per_frame[t]
            if not np.isfinite(pts_t).all():return None
            return np.rint(pts_t).astype(np.int32).reshape(-1,1,2)
 
        if args.seed is not None:
            anchor=np.asarray(args.seed,dtype=float)
            print(f'Using seed {anchor.round(1).tolist()} without GUI',flush=True)
        else:
            anchor=click_points(anchor_image,'Click ACTUAL fingertip',required=1)[0].astype(float)
        if not (0<=anchor[0]<w and 0<=anchor[1]<h):raise RuntimeError('Seed is outside video')
        if not roi_contains(anchor,poly_at(args.anchor_frame),args.screen_margin):
            raise RuntimeError('Seed outside screen polygon; reselect the screen/tip')
        positions=np.full((n,2),np.nan,dtype=float)
        status=['untracked']*n
        fb_errors=np.full(n,np.nan)
        positions[args.anchor_frame]=anchor;status[args.anchor_frame]='manual_anchor'
        print('Tracking backward and forward from anchor (no MediaPipe jumps)...',flush=True)
        for direction in (-1,1):
            propagate(grays,args.anchor_frame,anchor,direction,positions,status,fb_errors,
                      args.max_step,args.max_fb_error,args.min_correlation,poly_at,args.screen_margin)
        # If loss is found, the frame immediately at loss is marked as such;
        # all further frames on that side remain 'untracked'.
        out_csv=output/'fingertip.csv'
        with out_csv.open('w',newline='',encoding='utf-8-sig') as fh:
            cw=csv.writer(fh)
            cw.writerow(['frame','time_s','detected','x_px','y_px','status','fb_error_px','method'])
            for t,p in enumerate(positions):
                good=np.isfinite(p).all()
                cw.writerow([t,round(t/fps,4),int(good),
                             round(float(p[0]),2) if good else '',round(float(p[1]),2) if good else '',
                             status[t],round(float(fb_errors[t]),3) if np.isfinite(fb_errors[t]) else '',
                             'manual' if t==args.anchor_frame else 'optical_flow' if good else 'none'])
        plot_trajectory(positions,output/'trajectory.png')
        render_video(safe_path,tmp/'tracked.mp4',fps,w,h,positions,status,poly_at,args.progress_every)
        shutil.copy2(tmp/'tracked.mp4',output/'tracked.mp4')
        if corners_per_frame is not None:
            # NEW: per-frame corner track, replacing the old single static
            # screen_polygon.csv. homography.py does not read this file yet -
            # share it and I'll wire up a per-frame homography pass next.
            with (output/'screen_corners_per_frame.csv').open('w',newline='',encoding='utf-8-sig') as fh:
                cw=csv.writer(fh)
                cw.writerow(['frame','corner','x_px','y_px','status'])
                for t in range(n):
                    for c in range(4):
                        x,y=corners_per_frame[t,c]
                        good=np.isfinite([x,y]).all()
                        cw.writerow([t,c,round(float(x),2) if good else '',round(float(y),2) if good else '',
                                     corner_status[t][c]])
            # Keep the anchor-frame-only polygon too, for anything still reading the old file.
            with (output/'screen_polygon.csv').open('w',newline='',encoding='utf-8-sig') as fh:
                cw=csv.writer(fh);cw.writerow(['corner','x_px','y_px'])
                for i,p in enumerate(corners_per_frame[args.anchor_frame]):cw.writerow([i,int(round(p[0])),int(round(p[1]))])
        good=int(np.isfinite(positions).all(axis=1).sum())
        print(f'Completed: {good}/{n} frames tracked. Missing {n-good} frames; no fake bridges.',flush=True)
        if corners_per_frame is not None:
            frozen=sum(1 for t in range(n) for c in range(4) if corner_status[t][c].startswith('frozen'))
            print(f'Screen corners: {frozen} corner-frames were frozen at their last known position (see screen_corners_per_frame.csv).',flush=True)
        print(f'Output: {output}',flush=True)
        print('Review tracked.mp4. Optical flow may drift; if a point leaves the fingertip, choose a better anchor frame.',flush=True)
 
if __name__=='__main__':
    main()
 
