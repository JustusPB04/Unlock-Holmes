"""Overlay a calibrated 3x3 grid and manually annotated contact points on v22 video.

Uses the SAME Step 3 corner convention and homography as Step 4. Does not
change the tracking/pattern inference results, and does not assume true touch.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np

NAMES = ('TL','TR','BR','BL')
DEST = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float32)

def load_phone(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    return {int(r['frame']):r for r in rows}

def corners(row):
    try:
        q = np.array([[float(row[f'{name}_x']),float(row[f'{name}_y'])] for name in NAMES],dtype=np.float32)
    except (TypeError,ValueError,KeyError):
        return None
    return q if np.isfinite(q).all() else None

def annotation_map(path):
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    out={}
    for f,entry in data['frames'].items():
        if isinstance(entry,dict):
            if entry.get('status')!='annotated' or entry.get('point') is None:continue
            pt=entry['point']
        else:
            if entry is None:continue
            pt=entry
        out[int(f)]=np.array(pt,dtype=np.float32)
    return out

def grid_points(c):
    cx=float(c['center_x']);cy=float(c['center_y']);sx=float(c['spacing_x']);sy=float(c['spacing_y'])
    if sx<=0 or sy<=0:raise ValueError('Invalid grid spacing')
    return np.array([[cx+(j-1)*sx,cy+(i-1)*sy] for i in range(3) for j in range(3)],dtype=np.float32)

def txy(points,H):
    return cv2.perspectiveTransform(np.array(points,dtype=np.float32).reshape(1,-1,2),H)[0]

def annotate_frame(frame,f,q,pts,manual,point_uv,dists,nearest,hit_radius,zoom):
    vis=frame.copy(); grid=txy(pts, cv2.getPerspectiveTransform(DEST,q))
    screen_poly=np.rint(q).astype(np.int32)
    cv2.polylines(vis,[screen_poly],True,(100,215,255),2,cv2.LINE_AA)
    for i,xy in enumerate(grid):
        p=tuple(np.rint(xy).astype(int))
        col=(30,220,30) if i==0 else (245,195,35)
        cv2.circle(vis,p,7,col,2,cv2.LINE_AA)
        cv2.putText(vis,str(i+1),(p[0]+9,p[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.55,col,2,cv2.LINE_AA)
    if manual is not None:
        mp=tuple(np.rint(manual).astype(int))
        cv2.drawMarker(vis,mp,(20,20,240),cv2.MARKER_CROSS,17,2,cv2.LINE_AA)
        cv2.line(vis,mp,tuple(np.rint(grid[0]).astype(int)),(20,20,240),2,cv2.LINE_AA)
    msg=f'Frame {f} | {"manual shown" if manual is not None else "no manual point"}'
    cv2.putText(vis,msg,(20,35),cv2.FONT_HERSHEY_SIMPLEX,.67,(0,0,0),4,cv2.LINE_AA)
    cv2.putText(vis,msg,(20,35),cv2.FONT_HERSHEY_SIMPLEX,.67,(255,255,255),2,cv2.LINE_AA)
    if point_uv is not None:
        msg2=f'node1={dists[0]:.3f} node4={dists[3]:.3f} closest={nearest} | threshold={hit_radius:.2f}'
        cv2.putText(vis,msg2,(20,65),cv2.FONT_HERSHEY_SIMPLEX,.57,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(vis,msg2,(20,65),cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),2,cv2.LINE_AA)
    # Crop centered on projected grid 1 and the manual point; 350-px square region.
    keypts=np.vstack([grid,np.asarray(manual).reshape(1,2)]) if manual is not None else grid
    xmin,xmax=float(keypts[:,0].min()),float(keypts[:,0].max())
    ymin,ymax=float(keypts[:,1].min()),float(keypts[:,1].max())
    center=((xmin+xmax)*.5,(ymin+ymax)*.5)
    rad=max(100,min(225,int(max(xmax-xmin,ymax-ymin)*.63)))
    l=int(round(center[0]-rad));t=int(round(center[1]-rad));r=l+rad*2;b=t+rad*2
    l=max(0,l);t=max(0,t);r=min(frame.shape[1],r);b=min(frame.shape[0],b)
    crop=vis[t:b,l:r]
    if crop.size==0:crop=vis
    crop=cv2.resize(crop,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
    return vis,crop

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--phone',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--manual',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=int,default=25)
    p.add_argument('--end',type=int,default=36)
    p.add_argument('--zoom',type=float,default=2.0)
    p.add_argument('--hit-radius',type=float,default=.32)
    a=p.parse_args()
    if a.end<a.start or a.zoom<=0: p.error('Invalid start/end or zoom')
    a.out.mkdir(parents=True,exist_ok=True)
    phone=load_phone(a.phone);man=annotation_map(a.manual)
    grid=grid_points(json.loads(a.calibration.read_text(encoding='utf-8-sig')))
    sx=float(json.loads(a.calibration.read_text(encoding='utf-8-sig'))['spacing_x'])
    sy=float(json.loads(a.calibration.read_text(encoding='utf-8-sig'))['spacing_y'])
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():raise FileNotFoundError(a.video)
    rows=[]; panels=[]
    try:
        for f in range(a.start,a.end+1):
            cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Cannot read frame {f}')
            q=corners(phone[f]) if f in phone else None
            manual=man.get(f)
            if q is None:
                status='no_phone_corners'
                if manual is not None:cv2.drawMarker(frame,tuple(np.rint(manual).astype(int)),(0,0,255),cv2.MARKER_CROSS,18,2)
                cv2.putText(frame,f'FRAME {f}: NO PHONE CORNERS (not extrapolated)',(15,40),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
                cv2.imwrite(str(a.out/f'frame_{f:03d}.jpg'),frame)
                rows.append({'frame':f,'status':status,'manual_x':manual[0] if manual is not None else '', 'manual_y':manual[1] if manual is not None else ''})
                continue
            H=cv2.getPerspectiveTransform(q,DEST)
            pt_uv=txy([manual],H)[0] if manual is not None else None
            dist=None; near=None
            if pt_uv is not None:
                dist=np.linalg.norm((grid-pt_uv)/np.array([sx,sy]),axis=1)
                near=int(np.argmin(dist))+1
            full,crop=annotate_frame(frame,f,q,grid,manual,pt_uv,dist,near,a.hit_radius,a.zoom)
            cv2.imwrite(str(a.out/f'frame_{f:03d}.jpg'),full)
            cv2.imwrite(str(a.out/f'zoom_{f:03d}.jpg'),crop)
            row={'frame':f,'status':'annotated' if manual is not None else 'no_manual_point',
                'manual_x':round(float(manual[0]),3) if manual is not None else '',
                'manual_y':round(float(manual[1]),3) if manual is not None else '',
                'u':round(float(pt_uv[0]),6) if pt_uv is not None else '',
                'v':round(float(pt_uv[1]),6) if pt_uv is not None else '',
                'node1_distance_grid_units':round(float(dist[0]),4) if dist is not None else '',
                'node4_distance_grid_units':round(float(dist[3]),4) if dist is not None else '',
                'nearest_node':near if near is not None else '',
                'node1_hit':int(dist[0]<=a.hit_radius) if dist is not None else '',
                'node4_hit':int(dist[3]<=a.hit_radius) if dist is not None else ''}
            rows.append(row)
            # Fixed-size tiles for quick comparison
            tile=cv2.resize(crop,(400,400),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,f'FRAME {f}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(tile,f'FRAME {f}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
            panels.append(tile)
    finally:cap.release()
    fields=['frame','status','manual_x','manual_y','u','v','node1_distance_grid_units','node4_distance_grid_units','nearest_node','node1_hit','node4_hit']
    with (a.out/'alignment_distances.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows(rows)
    if panels:
        cols=3; nrows=math.ceil(len(panels)/cols)
        montage=np.full((nrows*400,cols*400,3),245,np.uint8)
        for i,tile in enumerate(panels):montage[(i//cols)*400:(i//cols+1)*400,(i%cols)*400:(i%cols+1)*400]=tile
        cv2.imwrite(str(a.out/'alignment_montage.jpg'),montage)
    print('[DONE] Grid alignment diagnosis')
    print('Frames:',a.start,'-',a.end,'| annotated with phone corners:',sum(r['status']=='annotated' for r in rows))
    for r in rows:
        if r['status']=='annotated':print(f"{r['frame']}: node1={r['node1_distance_grid_units']:.3f}, node4={r['node4_distance_grid_units']:.3f}, nearest={r['nearest_node']}")
    print('Results:',a.out.resolve())
    print('Note: annotation and photographic grid positions are estimates, not proof of touchscreen contact.')

if __name__=='__main__':main()
