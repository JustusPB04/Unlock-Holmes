"""STEP 2 — Frame-wise phone-screen homography, independent of pattern matching.

Inputs: Step 1 fingertip.csv + the same source video; 3+ manually selected
phone-screen quadrilaterals, or a saved --corners-json.
Outputs: normalized_trajectory.csv, screen_motion_keyframes.json,
         screen_corners_by_frame.csv, registration QA images/video.
"""
from __future__ import annotations
import csv
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_tracking(csv_path: Path):
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if not rows or not {'frame', 'x_px', 'y_px'}.issubset(rows[0]):
        raise ValueError('Step 1 CSV missing frame/x_px/y_px or empty')
    prev = -1
    for row in rows:
        f = int(row['frame'])
        if f <= prev: raise ValueError('Frame IDs must be increasing')
        prev = f
        try:
            x, y = float(row['x_px']), float(row['y_px'])
        except (ValueError, TypeError):
            x, y = math.nan, math.nan
        valid = np.isfinite([x, y]).all() and str(row.get('detected','1')).lower() not in ('0','false')
        row['_frame'] = f
        row['_xy'] = (x,y) if valid else (math.nan,math.nan)
        row['_valid'] = bool(valid)
    return rows


def read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = capture.read()
    if not ok: raise RuntimeError(f'Could not read video frame {index}')
    return frame


def select_four(frame, title):
    h,w = frame.shape[:2]
    scale = min(1.0, 1100/max(h,w))
    size = (int(round(w*scale)),int(round(h*scale)))
    pts=[]
    print('[ACTION]', title, '— click TL,TR,BR,BL; Enter=confirm, R=reset, ESC=cancel', flush=True)
    def mouse(event,x,y,flags,userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(pts)==4: pts.clear()
            pts.append([x/scale,y/scale])
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        started=time.monotonic()
        while True:
            view=cv2.resize(frame,size).copy()
            for i,p in enumerate(pts):
                xy=tuple(np.rint(np.array(p)*scale).astype(int))
                cv2.circle(view,xy,7,(0,220,255),-1)
                cv2.putText(view,str(i+1),(xy[0]+9,xy[1]-9),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            cv2.imshow(title,view)
            key=cv2.waitKey(30)&0xff
            if key in (13,10,32) and len(pts)==4: break
            if key in (ord('r'),ord('R'),8): pts.clear()
            if key==27:raise RuntimeError('Screen-corner selection canceled')
            if time.monotonic()-started>300:raise RuntimeError('Corner selection timed out')
            if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:raise RuntimeError('Selection window closed')
    finally:
        cv2.destroyWindow(title)
    return validate_corners(pts)


def validate_corners(points):
    a=np.asarray(points,dtype=np.float64)
    if a.shape!=(4,2) or not np.isfinite(a).all():
        raise ValueError('Need four finite screen corners in TL,TR,BR,BL order')
    if cv2.contourArea(a.astype(np.float32))<50 or not cv2.isContourConvex(a.astype(np.float32)):
        raise ValueError('Screen corners invalid: select TL,TR,BR,BL (UI orientation)')
    return a


def keyframe_corners(cap, frame_count, start, end, keyframes=None, corners_json=None):
    if corners_json:
        with Path(corners_json).open(encoding='utf-8-sig') as file:
            obj=json.load(file)
        mapping=obj.get('keyframes',obj)
        corners={int(k):validate_corners(v) for k,v in mapping.items()}
        if not corners: raise ValueError('No corners in JSON')
    else:
        frames = sorted(set(int(v.strip()) for v in keyframes.split(',') if v.strip())) if keyframes else sorted(set([start,(start+end)//2,end]))
        corners={f: select_four(read_frame(cap,f),f'Phone screen - frame {f}') for f in frames}
    if min(corners)<0 or max(corners)>=frame_count:raise ValueError('Keyframe outside video')
    return corners


def interpolate_corners(anchors,n):
    times=np.array(sorted(anchors))
    values=np.stack([anchors[int(t)] for t in times])
    result=np.empty((n,4,2),float)
    for c in range(4):
        for d in range(2):
            result[:,c,d]=np.interp(np.arange(n),times,values[:,c,d])
    return result


def H_from_corners(quad):
    dst=np.array([[0,0],[1,0],[1,1],[0,1]],dtype=np.float32)
    H=cv2.getPerspectiveTransform(np.asarray(quad,dtype=np.float32),dst)
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-14:
        raise ValueError('Degenerate screen homography; check clicked corners')
    return H


def project(points,H):
    a=np.asarray(points,dtype=float).reshape(-1,2)
    out=np.full_like(a,np.nan)
    good=np.isfinite(a).all(axis=1)
    if good.any():
        out[good]=cv2.perspectiveTransform(a[good].astype(np.float32).reshape(-1,1,2),np.asarray(H,float)).reshape(-1,2)
    return out


def plot_motion_comparison(out, raw_uv, corrected_uv, aspect):
    fig,axes=plt.subplots(1,2,figsize=(9,6))
    for ax,pts,name in zip(axes,[raw_uv,corrected_uv],['Fixed reference homography','Frame-wise homography']):
        if len(pts):ax.plot(pts[:,0],pts[:,1],'.-',lw=1.5,markersize=2)
        ax.add_patch(plt.Rectangle((0,0),1,1,fill=False,ec='gray',lw=2))
        ax.set(xlim=(-.2,1.2),ylim=(1.2,-.2),title=name,xlabel='u',ylabel='v')
        ax.set_aspect(1/aspect,adjustable='box')
    fig.tight_layout();fig.savefig(out,dpi=155);plt.close(fig)


def draw_reference_overlay(out, frame, ref_H, uv_pts):
    image=frame.copy()
    # Keep gaps as gaps; never connect a missing fingertip across time.
    stroke=[]
    for uv in list(uv_pts)+[[math.nan,math.nan]]:
        if np.isfinite(uv).all():stroke.append(uv)
        else:
            if len(stroke)>1:
                raw=project(stroke,np.linalg.inv(ref_H))
                cv2.polylines(image,[np.rint(raw).astype(np.int32).reshape(-1,1,2)],False,(255,150,0),3,cv2.LINE_AA)
            stroke=[]
    cv2.imwrite(str(out),image)


def render_qc_video(source, destination, frames, fps, corners, positions, uv_all, selected_range):
    cap=cv2.VideoCapture(str(source))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer=cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened(): raise RuntimeError('Could not open VideoWriter')
    frame_to_idx={row['_frame']:i for i,row in enumerate(positions)}
    trails=[];last=-2
    try:
        for f in range(frames):
            ok,image=cap.read()
            if not ok:break
            cv2.polylines(image,[np.rint(corners[f]).astype(np.int32).reshape(-1,1,2)],True,(0,210,255),2)
            i=frame_to_idx.get(f)
            selected=selected_range[0]<=f<=selected_range[1]
            valid=i is not None and positions[i]['_valid']
            if valid:
                xy=tuple(np.rint(positions[i]['_xy']).astype(int))
                cv2.circle(image,xy,8,(0,225,0) if selected else (0,0,245),-1)
                if selected and np.isfinite(uv_all[i]).all():
                    if f!=last+1:trails.append([])
                    trails[-1].append(uv_all[i]);last=f
            # Reproject saved screen-relative points into CURRENT phone frame.
            Hinv=np.linalg.inv(H_from_corners(corners[f]))
            for trail in trails:
                if len(trail)>1:
                    pix=project(trail,Hinv)
                    cv2.polylines(image,[np.rint(pix).astype(np.int32).reshape(-1,1,2)],False,(255,110,0),2)
            cv2.putText(image,f'frame {f} | {"TRACKED" if valid else "MISSING"} | {"IN RANGE" if selected else "OUTSIDE RANGE"}',
                        (16,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            writer.write(image)
    finally:
        cap.release();writer.release()


def run(tracking_csv:Path, video:Path, out:Path, start=None, end=None, keyframes=None,
        corners_json=None, no_render_video=False, screen_aspect=.46):
    out.mkdir(parents=True,exist_ok=True)
    trace=read_tracking(tracking_csv)
    with tempfile.TemporaryDirectory(prefix='unlock_video_') as tmp:
        # OpenCV on Windows may fail on paths with Hangul: copy to ASCII temp path.
        safe=Path(tmp)/('source'+video.suffix.lower())
        shutil.copyfile(video,safe)
        cap=cv2.VideoCapture(str(safe))
        if not cap.isOpened():raise RuntimeError(f'Could not open video {video}')
        try:
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps=float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps<1:fps=30.
            if not frame_count or trace[-1]['_frame']>=frame_count:raise ValueError('Tracking CSV and video do not match')
            first = 0 if start is None else int(start)
            last = frame_count-1 if end is None else int(end)
            if first<0 or last>=frame_count or first>last:raise ValueError('Invalid start/end frame range')
            anchors=keyframe_corners(cap,frame_count,first,last,keyframes,corners_json)
            corners=interpolate_corners(anchors,frame_count)
            Hs=[H_from_corners(quad) for quad in corners]
            uv_all=np.array([project([r['_xy']],Hs[r['_frame']])[0] for r in trace])
            ref=sorted(anchors)[len(anchors)//2]
            fixed=np.array([project([r['_xy']],Hs[ref])[0] for r in trace])
            mask=np.array([first<=r['_frame']<=last for r in trace])
            # NaNs remain in the path so missing frames are never bridged.
            plot_motion_comparison(out/'before_after_overlay.png',fixed[mask],uv_all[mask],screen_aspect)
            draw_reference_overlay(out/'video_overlay_corrected.png',read_frame(cap,ref),Hs[ref],uv_all[mask])
            with (out/'screen_motion_keyframes.json').open('w',encoding='utf-8') as file:
                json.dump({'corner_order':'TL,TR,BR,BL (screen UI orientation)',
                           'keyframes':{str(k):v.round(3).tolist() for k,v in sorted(anchors.items())}},file,indent=2)
            with (out/'normalized_trajectory.csv').open('w',newline='',encoding='utf-8-sig') as file:
                wr=csv.writer(file);wr.writerow(['frame','time_s','detected','x_px','y_px','u_motion','v_motion','in_requested_range','status'])
                for r,p in zip(trace,uv_all):
                    wr.writerow([r['_frame'],r.get('time_s',''),int(r['_valid']),
                                *[round(z,5) if np.isfinite(z) else '' for z in r['_xy']],
                                *[round(z,7) if np.isfinite(z) else '' for z in p],
                                int(first<=r['_frame']<=last),r.get('status','')])
            with (out/'screen_corners_by_frame.csv').open('w',newline='',encoding='utf-8-sig') as file:
                wr=csv.writer(file);wr.writerow(['frame','source','tl_x','tl_y','tr_x','tr_y','br_x','br_y','bl_x','bl_y'])
                for f,c in enumerate(corners):
                    wr.writerow([f,'manual' if f in anchors else 'interpolated',*[round(z,3) for z in c.ravel()]])
            if not no_render_video:
                render_qc_video(safe,out/'framewise_overlay.mp4',frame_count,fps,corners,trace,uv_all,(first,last))
            else:
                (out/'framewise_overlay.mp4').unlink(missing_ok=True)
            manifest={'reference_frame':ref,'motion_keyframes':sorted(anchors),
                      'requested_frames':[first,last], 'frame_count':frame_count,
                      'note':'Homography applies to screen plane; a hovering fingertip has parallax error.'}
            (out/'homography_summary.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            print(f'[STEP 2] normalized {sum(int(r["_valid"]) for r in trace)} fingertip frames; {len(anchors)} corner keyframes')
            return manifest
        finally:
            cap.release()
