"""Compare visible wallpaper pattern dots to independently calibrated screen grid.

This is a diagnostic only. It does not alter Step1..Step5 outputs.
OpenCV GUI: select a clear 18..24 frame, screen corners, then mark visible dots.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import cv2
import numpy as np

WINDOW = 'Grid alignment - zoomed video'
NAMES = ['TL', 'TR', 'BR', 'BL'] + [str(i) for i in range(1,10)]

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=int,default=18)
    p.add_argument('--end',type=int,default=24)
    p.add_argument('--frame',type=int,default=22)
    p.add_argument('--zoom',type=float,default=2.4)
    p.add_argument('--crop',default='315,295,745,530',help='Original pixels x1,y1,x2,y2 for zoomed ROI')
    return p.parse_args()

def frame_at(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
    ok,f=cap.read()
    if not ok:raise RuntimeError('Cannot read frame '+str(idx))
    return f

def portrait_nodes(cal):
    cx,cy,sx,sy=[float(cal[k]) for k in ('center_x','center_y','spacing_x','spacing_y')]
    return np.array([[cx+(col-1)*sx,cy+(row-1)*sy] for row in range(3) for col in range(3)],np.float32)

def main():
    a=arguments();cal=json.loads(a.calibration.read_text(encoding='utf-8'))
    pts_uv=portrait_nodes(cal)
    crop=[int(v.strip()) for v in a.crop.split(',')]
    if len(crop)!=4 or a.zoom<=0 or a.end<a.start:raise ValueError('Invalid crop/zoom/frame interval')
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():raise FileNotFoundError(a.video)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.start<0 or a.end>=total:raise ValueError('Requested frame interval outside the video')
    cur=max(a.start,min(a.end,a.frame));stage='frame'
    data=[];index=0;skip=[]; mouse_xy=[]
    cropx1,cropy1,cropx2,cropy2=crop
    if cropx2<=cropx1 or cropy2<=cropy1:raise ValueError('Invalid crop rectangle')
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    def on_mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and stage=='points' and index < len(NAMES):
            mouse_xy.append([cropx1+x/a.zoom,cropy1+y/a.zoom])
    cv2.setMouseCallback(WINDOW,on_mouse)
    try:
        while True:
            frame=frame_at(cap,cur)
            h,w=frame.shape[:2]
            if not(0<=cropx1<cropx2<=w and 0<=cropy1<cropy2<=h):raise ValueError(f'Crop outside frame ({w}x{h})')
            cropped=frame[cropy1:cropy2,cropx1:cropx2]
            vis=cv2.resize(cropped,(round(cropped.shape[1]*a.zoom),round(cropped.shape[0]*a.zoom)),interpolation=cv2.INTER_LINEAR)
            # collect newly clicked points in event loop, one each iteration
            while mouse_xy:
                pt=mouse_xy.pop(0)
                if index < len(NAMES):
                    data.append(pt);index+=1
            for i,pt in enumerate(data):
                if pt is None:continue
                x,y=round((pt[0]-cropx1)*a.zoom),round((pt[1]-cropy1)*a.zoom)
                cv2.drawMarker(vis,(x,y),(0,220,255),cv2.MARKER_CROSS,14,1,cv2.LINE_AA)
                cv2.putText(vis,NAMES[i],(x+7,y-6),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            # After 4 corners, draw expected grid in red; user clicks observed dots in green
            H=None; expected=None
            if index>=4 and all(p is not None for p in data[:4]):
                corners=np.array(data[:4],np.float32)
                H=cv2.getPerspectiveTransform(np.array([[0,0],[1,0],[1,1],[0,1]],np.float32),corners)
                expected=cv2.perspectiveTransform(pts_uv.reshape(1,-1,2),H)[0]
                for i,pt in enumerate(expected):
                    x,y=round((pt[0]-cropx1)*a.zoom),round((pt[1]-cropy1)*a.zoom)
                    cv2.circle(vis,(x,y),9,(0,0,255),2,cv2.LINE_AA)
                    cv2.putText(vis,str(i+1),(x+7,y+17),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,255),1)
            if stage=='frame':
                message=f'FRAME {cur}  A/D: previous/next ({a.start}-{a.end}) | ENTER: select frame | Q quit'
            elif index<len(NAMES):
                message=f'FRAME {cur} | CLICK {NAMES[index]} | S skip hidden dot | BACKSPACE undo | R reset | Q quit'
            else:message='DONE | ENTER or W save | BACKSPACE undo | R reset | Q quit'
            cv2.rectangle(vis,(0,0),(vis.shape[1],38),(0,0,0),-1)
            cv2.putText(vis,message,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(WINDOW,vis)
            key=cv2.waitKeyEx(40)
            if key in (ord('q'),ord('Q'),27):raise KeyboardInterrupt('Cancelled')
            if stage=='frame':
                if key in (ord('d'),ord('D'),2555904,83):cur=min(a.end,cur+1)
                if key in (ord('a'),ord('A'),2424832,81):cur=max(a.start,cur-1)
                if key in (10,13,ord('w')):stage='points'
                continue
            if key in (8,127) and data:
                data.pop();index-=1
            if key in (ord('r'),ord('R')):data=[];index=0;mouse_xy.clear()
            if key in (ord('s'),ord('S')) and 4<=index<len(NAMES):
                data.append(None);index+=1
            if key in (10,13,ord('w'),ord('W')) and index==len(NAMES):break
        # Draw final full original-resolution evidence image
        if H is None or expected is None:raise RuntimeError('No valid screen corners')
        out=a.out;out.mkdir(parents=True,exist_ok=True)
        full=frame.copy()
        screen_quad=np.array(data[:4],np.int32)
        cv2.polylines(full,[screen_quad],True,(0,255,255),2)
        distances=[]; per_node=[]
        for n,exp in enumerate(expected,1):
            e=np.array(exp)
            ex=tuple(np.rint(e).astype(int))
            cv2.circle(full,ex,8,(0,0,255),2,cv2.LINE_AA)
            cv2.putText(full,str(n),tuple(np.array(ex)+[10,12]),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),2)
            obs=data[n+3]
            if obs is not None:
                p=np.array(obs,dtype=float)
                ob=tuple(np.rint(p).astype(int))
                cv2.drawMarker(full,ob,(30,255,30),cv2.MARKER_CROSS,15,2)
                cv2.line(full,ex,ob,(255,255,0),2)
                dist=float(np.linalg.norm(e-p));distances.append(dist)
            else:dist=None
            per_node.append({'node':n,'expected_x':round(float(e[0]),3),'expected_y':round(float(e[1]),3),
               'observed_x':None if obs is None else obs[0],'observed_y':None if obs is None else obs[1],
               'error_px':None if dist is None else round(dist,3)})
        cv2.imwrite(str(out/'video_grid_comparison.jpg'),full)
        with (out/'node_errors.csv').open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,fieldnames=list(per_node[0]));wr.writeheader();wr.writerows(per_node)
        info={'frame':cur,'manual_screen_corners':dict(zip(NAMES[:4],data[:4])),
              'manual_nodes':{str(i+1):data[i+4] for i in range(9)},
              'calibration_grid':cal,'node_errors':per_node,
              'evaluated_nodes':len(distances),'mean_error_px':None if not distances else round(float(np.mean(distances)),3),
              'max_error_px':None if not distances else round(float(max(distances)),3),
              'interpretation':'Independent screen-corner fit vs visible wallpaper dots; image and dots manually marked.'}
        (out/'diagnosis.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f'[DONE] Frame {cur}: {len(distances)} visible grid nodes marked')
        if distances:print(f'Mean error={np.mean(distances):.3f}px | Max error={max(distances):.3f}px')
        else:print('[WARN] No visible dots marked. Choose another frame where dots are visible.')
        print('Saved:',out.resolve())
    finally:
        cap.release();cv2.destroyAllWindows()

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt as e:print('[CANCELLED]',e)
