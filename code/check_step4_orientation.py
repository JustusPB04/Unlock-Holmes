#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare Step4's normalized screen orientation with the 90-degree rotated candidate.
Only needs opencv-python, numpy and Step3 phone_corners.csv.
Example:
  python code/check_step4_orientation.py --video video/v36.mov --phone results/v36/step3_v3/phone_corners.csv --frame 44 --out results/v36/step4_orientation_check.jpg
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

NAMES=('TL','TR','BR','BL')
TARGET=np.array([[0,0],[360,0],[360,780],[0,780]], np.float32)
ORDERINGS={
    'Current Step4 : TL TR BR BL': (0,1,2,3),
    '90 deg rotation: BL TL TR BR': (3,0,1,2),
    '180 deg rotation: BR BL TL TR': (2,3,0,1),
    '270 deg rotation: TR BR BL TL': (1,2,3,0),
}

def crop_and_resize(im, x0,y0,x1,y1, out_shape=(410,840)):
    roi=im[y0:y1,x0:x1]
    th,tw=out_shape[1],out_shape[0]
    hh,ww=roi.shape[:2]
    k=min(tw/max(1,ww),th/max(1,hh))
    resized=cv2.resize(roi,(max(1,round(ww*k)),max(1,round(hh*k))))
    dst=np.full((th,tw,3),245,np.uint8)
    yy=(th-resized.shape[0])//2; xx=(tw-resized.shape[1])//2
    dst[yy:yy+resized.shape[0],xx:xx+resized.shape[1]]=resized
    return dst

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',required=True,type=Path)
    p.add_argument('--phone',required=True,type=Path)
    p.add_argument('--frame',required=True,type=int)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    with a.phone.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if (r.get('frame') and int(r['frame'])==a.frame)]
    if not rows: raise ValueError(f'Frame {a.frame} not in {a.phone}')
    row=rows[0]
    if row.get('status')=='lost': raise ValueError('Frame is lost; use one with anchor/tracked/recovered status')
    quad=np.array([[float(row[f'{n}_x']),float(row[f'{n}_y'])] for n in NAMES],np.float32)
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened(): raise ValueError('Video cannot be opened')
    if hasattr(cv2,'CAP_PROP_ORIENTATION_AUTO'):cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    cap.set(cv2.CAP_PROP_POS_FRAMES,a.frame)
    ok,frame=cap.read();cap.release()
    if not ok:raise ValueError('Frame cannot be read')
    x0=max(0,int(np.min(quad[:,0]))-35);x1=min(frame.shape[1],int(np.max(quad[:,0]))+35)
    y0=max(0,int(np.min(quad[:,1]))-35);y1=min(frame.shape[0],int(np.max(quad[:,1]))+35)
    src=frame.copy()
    cv2.polylines(src,[np.rint(quad).astype(np.int32)],True,(20,220,20),3,cv2.LINE_AA)
    for point,name in zip(quad,NAMES):
        xy=tuple(np.rint(point).astype(int))
        cv2.circle(src,xy,5,(0,0,255),-1,cv2.LINE_AA)
        cv2.putText(src,name,(xy[0]+8,xy[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),3,cv2.LINE_AA)
        cv2.putText(src,name,(xy[0]+8,xy[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    panels=[crop_and_resize(src,x0,y0,x1,y1)]
    panels[0]=cv2.copyMakeBorder(panels[0],70,0,0,0,cv2.BORDER_CONSTANT,value=(250,250,250))
    cv2.putText(panels[0],f'INPUT: frame {a.frame}',(10,35),cv2.FONT_HERSHEY_SIMPLEX,.64,(0,0,0),2,cv2.LINE_AA)
    for label,indices in ORDERINGS.items():
        H=cv2.getPerspectiveTransform(quad[list(indices)],TARGET)
        warped=cv2.warpPerspective(frame,H,(361,781))
        cv2.rectangle(warped,(0,0),(360,780),(0,220,255),3)
        cv2.putText(warped,'TOP', (145,35),cv2.FONT_HERSHEY_SIMPLEX,.85,(15,20,230),2,cv2.LINE_AA)
        cv2.putText(warped,'BOTTOM', (114,765),cv2.FONT_HERSHEY_SIMPLEX,.7,(15,20,230),2,cv2.LINE_AA)
        for i in (1,2):
            cv2.line(warped,(int(i*360/3),0),(int(i*360/3),780),(160,180,40),1,cv2.LINE_AA)
            cv2.line(warped,(0,int(i*780/3)),(360,int(i*780/3)),(160,180,40),1,cv2.LINE_AA)
        panel=np.full((910,410,3),250,np.uint8)
        panel[86:867,24:385]=warped
        cv2.putText(panel,label[:31],(10,34),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA)
        cv2.putText(panel,'Source top edge: '+NAMES[indices[0]]+' -> '+NAMES[indices[1]],(10,62),cv2.FONT_HERSHEY_SIMPLEX,.48,(45,45,45),1,cv2.LINE_AA)
        panels.append(panel)
    # Align first panel height to other panels.
    first=panels[0]
    if first.shape[0]<910:first=cv2.copyMakeBorder(first,0,910-first.shape[0],0,0,cv2.BORDER_CONSTANT,value=(250,250,250))
    panels[0]=first
    combined=cv2.hconcat(panels)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(a.out),combined):raise ValueError('Failed writing image')
    top_mid=(quad[3]+quad[0])*.5
    for label,indices in list(ORDERINGS.items())[:2]:
        H=cv2.getPerspectiveTransform(quad[list(indices)],np.array([[0,0],[1,0],[1,1],[0,1]],np.float32))
        uv=cv2.perspectiveTransform(top_mid.reshape(1,1,2),H).reshape(2)
        print(f'[{label}] midpoint(BL,TL) -> u={uv[0]:.3f}, v={uv[1]:.3f}')
    print('[SAVED]',a.out.resolve())
    print('Compare source UP edge with the TOP in each candidate. No tracking or CSV changed.')
if __name__=='__main__':main()
