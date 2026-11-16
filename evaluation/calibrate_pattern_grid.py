"""Measure Android lock-pattern grid from an independent screenshot/photo.
Click screen TL,TR,BR,BL then pattern dots 1,3,7,9; output Step5 v4 calibration JSON.
Do not draw actual unlock pattern in the calibration image.
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np

LABELS=['screen TL','screen TR','screen BR','screen BL','dot 1 (top left)','dot 3 (top right)','dot 7 (bottom left)','dot 9 (bottom right)']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--max-height',type=int,default=580,help='Maximum displayed image height (pixels)')
    p.add_argument('--max-width',type=int,default=900,help='Maximum displayed image width (pixels)')
    a=p.parse_args()
    img=cv2.imread(str(a.image))
    if img is None: raise FileNotFoundError(f'Cannot open image: {a.image}')
    h,w=img.shape[:2]
    if a.max_height<100 or a.max_width<100: raise ValueError('Display limits must be >= 100 pixels')
    scale=min(1.,a.max_width/w,a.max_height/h)
    new_w=max(1,round(w*scale));new_h=max(1,round(h*scale))
    scale_x=new_w/w;scale_y=new_h/h
    base=cv2.resize(img,(new_w,new_h),interpolation=cv2.INTER_AREA) if scale<1 else img.copy()
    clicked=[]
    win='Grid calibration: screen corners then dots 1 3 7 9'
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and len(clicked)<8:clicked.append((x/scale_x,y/scale_y))
    cv2.setMouseCallback(win,mouse)
    print(f'Display size: {new_w}x{new_h}; original: {w}x{h} (coordinates preserved).')
    print('Click: screen TL, TR, BR, BL; then dot 1, 3, 7, 9 (according to phone portrait orientation).')
    print('Backspace=undo, R=reset, Enter=save, Q=quit. Use the real pattern entry UI but do not trace a pattern.')
    while True:
        vis=base.copy()
        for i,pt in enumerate(clicked):
            x,y=np.rint(np.array(pt)*np.array([scale_x,scale_y])).astype(int)
            cv2.drawMarker(vis,(x,y),(0,255,255),cv2.MARKER_CROSS,13,1)
            cv2.putText(vis,LABELS[i],(min(x+8,vis.shape[1]-190),max(20,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
        prompt=LABELS[len(clicked)] if len(clicked)<8 else 'DONE: press Enter to save'
        cv2.rectangle(vis,(0,0),(vis.shape[1],36),(0,0,0),-1)
        cv2.putText(vis,prompt+' | Backspace undo | R reset | Enter save', (8,25),cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),2)
        cv2.imshow(win,vis)
        k=cv2.waitKey(30)&0xff
        if k in (ord('q'),27): raise SystemExit('Cancelled')
        if k in (8,127) and clicked:clicked.pop()
        if k==ord('r'):clicked.clear()
        if k in (10,13) and len(clicked)==8:break
    cv2.destroyAllWindows()
    corners=np.float32(clicked[:4]);dots=np.float32(clicked[4:])
    target=np.float32([[0,0],[1,0],[1,1],[0,1]])
    if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners))<100:raise ValueError('Invalid screen quadrilateral')
    H=cv2.getPerspectiveTransform(corners,target)
    xy=cv2.perspectiveTransform(dots.reshape(1,-1,2),H)[0]
    p1,p3,p7,p9=xy
    # Robustly average the four outer dots; adjacent spacing is half their extent.
    left=(p1[0]+p7[0])/2;right=(p3[0]+p9[0])/2
    top=(p1[1]+p3[1])/2;bottom=(p7[1]+p9[1])/2
    sx=(right-left)/2;sy=(bottom-top)/2
    if sx<=0 or sy<=0:raise ValueError('Grid orientation is reversed. Check screenshot orientation and click order.')
    result={'center_x':float((left+right)/2),'center_y':float((top+bottom)/2),
            'spacing_x':float(sx),'spacing_y':float(sy)}
    if not (0<result['center_x']<1 and 0<result['center_y']<1 and 0<sx<.5 and 0<sy<.5):
        raise ValueError('Grid outside phone. Check that screen corners are actual display corners.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Calibrated dots normalized:')
    for label,pnt in zip((1,3,7,9),xy):print(f' {label}: {pnt[0]:.4f},{pnt[1]:.4f}')
    print('Calibration:',json.dumps(result))
    print('Saved:',a.out)
    print('TIP: If the source is a photo, ensure pattern dots and display corners are in the same single image.')

if __name__=='__main__':main()
