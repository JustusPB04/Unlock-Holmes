"""Inspect possible first touchscreen contact in UnlockHolmes video.

Click an approximate thumb/screen contact point only while touching; S skips
non-contact/occluded frames. The tool never claims visible skin is proof of touch.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start',type=int,default=18)
    p.add_argument('--end',type=int,default=36)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--center-x',type=int,default=580)
    p.add_argument('--center-y',type=int,default=405)
    p.add_argument('--radius',type=int,default=135)
    p.add_argument('--zoom',type=float,default=2.5)
    a=p.parse_args()
    if a.radius<10 or a.zoom<=0 or a.step<1 or a.end<a.start:
        p.error('invalid radius, zoom, step or frame range')
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():raise FileNotFoundError(a.video)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0<=a.start<=a.end<total:raise ValueError(f'Frame range must be 0..{total-1}')
    frames=list(range(a.start,a.end+1,a.step))
    a.out.mkdir(parents=True,exist_ok=True)
    annotations={}
    win='Initial contact inspection - click touch point / S skip / B back / Q quit'
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    current={'rect':(0,0,1,1),'frame':None,'clicked':None}

    def on_mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            x0,y0,x1,y1=current['rect']
            px=x0+x/a.zoom;py=y0+y/a.zoom
            if x0<=px<x1 and y0<=py<y1:
                current['clicked']=[round(px,2),round(py,2)]
    cv2.setMouseCallback(win,on_mouse)
    idx=0
    while 0<=idx<len(frames):
        frame_no=frames[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_no)
        ok,frame=cap.read()
        if not ok:raise RuntimeError(f'Cannot read frame {frame_no}')
        h,w=frame.shape[:2]
        x0=max(0,a.center_x-a.radius);x1=min(w,a.center_x+a.radius)
        y0=max(0,a.center_y-a.radius);y1=min(h,a.center_y+a.radius)
        if x1<=x0 or y1<=y0:raise ValueError('Crop center outside image')
        current['rect']=(x0,y0,x1,y1)
        current['clicked']=annotations.get(frame_no,{}).get('point')
        while True:
            cropped=frame[y0:y1,x0:x1]
            vis=cv2.resize(cropped,None,fx=a.zoom,fy=a.zoom,interpolation=cv2.INTER_LINEAR)
            point=current['clicked']
            if point is not None:
                q=(int(round((point[0]-x0)*a.zoom)),int(round((point[1]-y0)*a.zoom)))
                cv2.drawMarker(vis,q,(0,0,255),cv2.MARKER_CROSS,12,1)
            lines=[f'FRAME {frame_no}   {idx+1}/{len(frames)}',
                   'Click contact point then ENTER = save',
                   'S = no contact / unknown   B = back',
                   'R = clear click   Q = save & quit',
                   'Only click if contact looks plausible']
            for j,line in enumerate(lines):
                yy=25+25*j
                cv2.putText(vis,line,(9,yy),cv2.FONT_HERSHEY_SIMPLEX,.51,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(vis,line,(9,yy),cv2.FONT_HERSHEY_SIMPLEX,.51,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,vis)
            key=cv2.waitKey(30)&0xff
            if key in (13,10,ord('w')):
                if point is None:continue
                annotations[frame_no]={'status':'annotated','point':current['clicked']}
                idx+=1;break
            if key==ord('s'):
                annotations[frame_no]={'status':'skipped','point':None}
                idx+=1;break
            if key in (8,ord('b')):
                idx=max(0,idx-1);break
            if key==ord('r'):
                current['clicked']=None
            if key in (ord('q'),27):
                idx=len(frames);break
    cap.release()
    cv2.destroyAllWindows()
    output={'source_video':str(a.video),'frames':{str(k):v for k,v in sorted(annotations.items())},
            'note':'Human annotations; contact/occlusion cannot be proven from camera alone.'}
    (a.out/'initial_contact_annotations.json').write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
    with (a.out/'initial_contact_annotations.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['frame','status','x','y'])
        for k,v in sorted(annotations.items()):
            pt=v['point'];wr.writerow([k,v['status'],'' if pt is None else pt[0],'' if pt is None else pt[1]])
    print(f'[DONE] {len(annotations)} frames saved to {a.out}')
    print('Review early contact and compare with 26-frame start before changing Step 1.')

if __name__=='__main__':main()
