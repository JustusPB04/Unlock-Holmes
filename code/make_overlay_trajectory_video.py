"""Join existing Step 4 overlay and continuous trajectory videos, side by side.

Run from unlock-fin. Uses only completed Step 4 outputs, OpenCV and NumPy.
Auto mode prefers V4 where both clips exist; otherwise it uses existing results.
Neither source clips nor tracking data are modified.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

IDS = [f'{g}{i:02d}' for g in ('3001','3002','6001','6002') for i in range(1,13)]
TAGS = {'v4':'step4_preview_v4','existing':'step4_preview_recovery'}


def choose_pair(base, version):
    for kind in (('v4','existing') if version=='auto' else (version,)):
        folder=base/TAGS[kind]
        left=folder/'screen_overlay.mp4'
        right=folder/'normalized_trajectory.mp4'
        if left.is_file() and right.is_file():
            return kind,left,right
    return None


def fit(image,w,h,background):
    panel=np.full((h,w,3),background,np.uint8)
    ih,iw=image.shape[:2]
    scale=min(w/iw,h/ih)
    nw,nh=max(1,round(iw*scale)),max(1,round(ih*scale))
    view=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    x,y=(w-nw)//2,(h-nh)//2
    panel[y:y+nh,x:x+nw]=view
    return panel


def label(image,text,xy,size=.68,color=(22,22,22)):
    cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def open_writer(path,fps,dimensions):
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,dimensions)
    if not w.isOpened():
        w.release()
        raise RuntimeError('Cannot create video '+str(path))
    return w


def render_pair(pair,vid,output,fps,width,height):
    kind,p1,p2=pair
    a=cv2.VideoCapture(str(p1));b=cv2.VideoCapture(str(p2))
    out=None
    hbar=44
    full=(width+height,height+hbar)
    temp=output.with_name(output.stem+'.part.mp4')
    try:
        if not (a.isOpened() and b.isOpened()):
            raise RuntimeError('Cannot open one of the Step 4 clips')
        fa,fb=a.get(cv2.CAP_PROP_FPS),b.get(cv2.CAP_PROP_FPS)
        if not (math.isfinite(fa) and math.isfinite(fb) and fa>0 and fb>0 and abs(fa-fb)<.05):
            raise RuntimeError(f'Unsynchronized source FPS: {fa}, {fb}')
        ca,cb=int(a.get(cv2.CAP_PROP_FRAME_COUNT)),int(b.get(cv2.CAP_PROP_FRAME_COUNT))
        if ca>0 and cb>0 and ca!=cb:
            raise RuntimeError(f'Unsynchronized source frame counts: {ca}, {cb}')
        out=open_writer(temp,fps,full)
        src_i=0;written=0
        while True:
            x,im1=a.read();y,im2=b.read()
            if x!=y:raise RuntimeError('One Step 4 clip ended before the other')
            if not x:break
            # Both Step 4 clips are emitted in the same source-frame loop.
            # Resample the pair together, preserving the common timeline.
            frame_end=(src_i+1)/fa
            if written/fps < frame_end-1e-9:
                frame=np.full((full[1],full[0],3),255,np.uint8)
                label(frame,f'{vid} | {kind.upper()} | Screen + fingertip overlay',(14,29))
                label(frame,'Normalized trajectory',(width+14,29))
                frame[hbar:,:width]=fit(im1,width,height,255)
                frame[hbar:,width:]=fit(im2,height,height,255)
                cv2.line(frame,(width,0),(width,full[1]-1),(205,205,205),1)
                while written/fps < frame_end-1e-9:
                    out.write(frame);written+=1
            src_i+=1
        if written==0:raise RuntimeError('No decodable frames')
        out.release();out=None
        temp.replace(output)
        return written
    finally:
        a.release();b.release()
        if out is not None:out.release()
        if temp.exists():temp.unlink()


def append_video(writer,path,dimensions,fps):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():raise RuntimeError('Cannot reopen '+str(path))
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05:
            raise RuntimeError('Existing output FPS differs; use --overwrite')
        while True:
            ok,frame=cap.read()
            if not ok:break
            if tuple(frame.shape[1::-1])!=dimensions:
                raise RuntimeError('Existing output dimensions differ; use --overwrite')
            writer.write(frame)
    finally:
        cap.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--version',choices=('auto','v4','existing'),default='auto')
    p.add_argument('--ids',nargs='+',choices=IDS)
    p.add_argument('--ver2',action='store_true')
    p.add_argument('--all-in-one',action='store_true')
    p.add_argument('--fps',type=float,default=30)
    p.add_argument('--width',type=int,default=960,help='Left overlay panel width')
    p.add_argument('--height',type=int,default=540,help='Both panel heights; right is square')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    if not (math.isfinite(a.fps) and a.fps>0 and a.width>=240 and a.height>=160 and a.width%2==0 and a.height%2==0):
        p.error('Use positive FPS and even dimensions')
    ids=sorted(set(a.ids or [v for v in IDS if not a.ver2 or v[:4] in ('3002','6002')]))
    root=a.root.resolve()
    out=root/'results'/'overlay_trajectory_videos'/a.version
    out.mkdir(parents=True,exist_ok=True)
    successful=[]
    for vid in ids:
        pair=choose_pair(root/'results'/vid,a.version)
        if pair is None:
            print('[MISSING]',vid,'Step 4 pair',flush=True);continue
        target=out/f'{vid}_{pair[0]}.mp4'
        try:
            if target.is_file() and not a.overwrite:
                print('[REUSE]',target,flush=True)
            else:
                n=render_pair(pair,vid,target,a.fps,a.width,a.height)
                print('[DONE]',vid,pair[0],n,'frames',flush=True)
            successful.append(target)
        except (OSError,RuntimeError,ValueError) as e:
            print('[ERROR]',vid,str(e),flush=True)
    if a.all_in_one and successful:
        name='all_ver2' if a.ver2 and not a.ids else 'selected' if a.ids else 'all_48'
        combined=out/f'{name}.mp4'
        if combined.exists() and not a.overwrite:
            print('[EXISTS]',combined,'Use --overwrite to rebuild.')
            return 1
        temp=combined.with_name(combined.stem+'.part.mp4')
        dims=(a.width+a.height,a.height+44)
        w=open_writer(temp,a.fps,dims)
        try:
            for item in successful:append_video(w,item,dims,a.fps)
            w.release();w=None
            temp.replace(combined)
            print('[COMBINED]',combined,flush=True)
        finally:
            if w is not None:w.release()
            if temp.exists():temp.unlink()
    print(f'[DONE] {len(successful)}/{len(ids)} videos | {out}')
    return 0 if len(successful)==len(ids) else 1


if __name__=='__main__':
    raise SystemExit(main())
