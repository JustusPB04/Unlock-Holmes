"""UnlockHolmes Step 3 v1: manual corner ground truth and per-frame pixel-error evaluation.
Uses only OpenCV + numpy + Python standard library. Never modifies tracking CSV.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

NAMES = ('TL', 'TR', 'BR', 'BL')  # retain the v1 CSV names and ordering, do not sort by screen position
COLORS = ((255, 180, 0), (0, 210, 255), (100, 200, 255), (220, 130, 255))


def args_parse():
    p = argparse.ArgumentParser(description='Evaluate Step3 v1 corners with human-marked reference points.')
    p.add_argument('--video', required=True, type=Path, help='Original video, not the overlaid preview')
    p.add_argument('--phone', required=True, type=Path, help='v1 phone_corners.csv')
    p.add_argument('--out', default=Path('results/step3_eval'), type=Path)
    p.add_argument('--frames', default='23,30,35,43,48,53,58,63,68,75', help='Comma-separated original frame numbers')
    p.add_argument('--roi', type=int, default=130, help='Half width of inspection square in source pixels')
    p.add_argument('--zoom', type=float, default=2.7, help='Zoom used in corner picker')
    p.add_argument('--no-gui', action='store_true', help='Only evaluate previously saved manual_corners.json')
    p.add_argument('--reference', type=Path, help='Read manual annotations from another path (optional)')
    return p.parse_args()


def load_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(f'CSV not found: {path}')
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        required = {'frame', *(f'{c}_{axis}' for c in NAMES for axis in ('x','y'))}
        missing = required - cols
        if missing:
            raise ValueError(f'Missing CSV columns: {sorted(missing)}')
        for row in reader:
            fi = int(row['frame'])
            try:
                pts = np.array([[float(row[f'{c}_x']), float(row[f'{c}_y'])] for c in NAMES], np.float32)
                if not np.all(np.isfinite(pts)):
                    pts = None
            except (ValueError, TypeError):
                pts = None
            result[fi] = {'points': pts, 'status': row.get('status', ''), 'inliers': row.get('inliers', ''), 'ratio': row.get('inlier_ratio','')}
    return result


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f'Could not read frame {index}. Check original video path and frame range.')
    return frame


def crop_square(frame, center, half):
    h, w = frame.shape[:2]
    cx, cy = map(int, np.round(center))
    x0, y0 = max(0, cx-half), max(0, cy-half)
    x1, y1 = min(w, cx+half+1), min(h, cy+half+1)
    return frame[y0:y1, x0:x1].copy(), x0, y0


def pick_corner(frame, name, frame_index, predicted, roi, zoom):
    """Enlarged local image. Left click sets point; ENTER confirms; S skips corner; Q exits."""
    h, w = frame.shape[:2]
    if predicted is None:
        center = (w/2, h/2)
        half = max(w, h)
    else:
        center = predicted
        half = roi
    crop, x0, y0 = crop_square(frame, center, half)
    # Avoid huge high-res windows when prediction isn't available
    factor = min(zoom, 1050/max(crop.shape[:2])) if predicted is None else zoom
    factor = max(.3, factor)
    scaled_w, scaled_h = max(2, round(crop.shape[1]*factor)), max(2, round(crop.shape[0]*factor))
    selected = {'point': None}
    win = f'Step3 v1 GT | frame {frame_index} | {name}'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if y < 64: return
            xx = x0 + x/factor; yy = y0 + (y-64)/factor
            selected['point'] = (float(np.clip(xx, 0, w-1)), float(np.clip(yy, 0, h-1)))
    cv2.setMouseCallback(win, mouse)
    try:
        while True:
            img = cv2.resize(crop, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            img = cv2.copyMakeBorder(img, 64, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22,22,22))
            if predicted is not None:
                px, py = int(round((predicted[0]-x0)*factor)), int(round((predicted[1]-y0)*factor))
                cv2.drawMarker(img, (px, py+64), (0, 0, 255), cv2.MARKER_CROSS, 27, 2)
            if selected['point'] is not None:
                px, py = int(round((selected['point'][0]-x0)*factor)), int(round((selected['point'][1]-y0)*factor))
                cv2.circle(img, (px, py+64), 7, (0, 255, 0), 2)
            text1 = f'FRAME {frame_index}  {name}  | RED = predicted / GREEN = manually selected'
            cv2.putText(img, text1, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .49, (255,255,255), 1, cv2.LINE_AA)
            cv2.putText(img, 'Click virtual straight-edge intersection | ENTER accept | S skip | R retry | Q quit',
                        (10, 47), cv2.FONT_HERSHEY_SIMPLEX, .43, (235,235,235), 1, cv2.LINE_AA)
            cv2.imshow(win, img)
            key = cv2.waitKey(50) & 0xff
            if key in (13,10,ord('w')):
                if selected['point'] is not None:
                    return selected['point']
                print('Click on the actual screen corner first.')
            elif key in (ord('s'),):
                return None
            elif key in (ord('r'), 8):
                selected['point'] = None
            elif key in (ord('q'),27):
                raise KeyboardInterrupt('User stopped annotation; earlier frames retained')
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    raise KeyboardInterrupt('Annotation window closed')
            except cv2.error:
                raise KeyboardInterrupt('Annotation window closed')
    finally:
        try: cv2.destroyWindow(win)
        except cv2.error: pass


def save_reference(path, reference, source):
    data = {'source_video': str(source), 'point_order': list(NAMES), 'notes': 'Human approximated virtual intersections of straight screen edges; review uncertainty around rounded corners.',
            'frames': {str(k): v for k,v in sorted(reference.items())}}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def overlay_image(frame, frame_index, predicted, ground_truth, errors):
    vis = frame.copy()
    if predicted is not None:
        cv2.polylines(vis, [np.round(predicted).astype(np.int32)], True, (0,0,255), 2)
    if ground_truth is not None:
        cv2.polylines(vis, [np.round(ground_truth).astype(np.int32)], True, (0,255,0), 2)
    for i, name in enumerate(NAMES):
        if predicted is not None:
            p = tuple(np.round(predicted[i]).astype(int))
            cv2.drawMarker(vis, p, (0,0,255), cv2.MARKER_CROSS, 18, 2)
        if ground_truth is not None:
            g = tuple(np.round(ground_truth[i]).astype(int))
            cv2.circle(vis, g, 5, (0,255,0), -1)
            if predicted is not None:
                cv2.line(vis, tuple(np.round(predicted[i]).astype(int)), g, (0,255,255), 2)
                cv2.putText(vis, f'{name} {errors[i]:.1f}px', (g[0]+8,g[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(vis, f'{name} {errors[i]:.1f}px', (g[0]+8,g[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0,0), (vis.shape[1], 55), (25,25,25), -1)
    summary = f'Frame {frame_index}   GT green / v1 red'
    if errors is not None: summary += f'   mean {float(np.mean(errors)):.1f}px   max {float(np.max(errors)):.1f}px'
    cv2.putText(vis, summary, (12,34), cv2.FONT_HERSHEY_SIMPLEX, .68, (255,255,255), 2, cv2.LINE_AA)
    return vis


def intersection_over_union(a,b):
    a = cv2.convexHull(a.astype(np.float32))
    b = cv2.convexHull(b.astype(np.float32))
    area_a = cv2.contourArea(a); area_b = cv2.contourArea(b)
    inter, _ = cv2.intersectConvexConvex(a,b)
    denom = area_a+area_b-inter
    return float(inter/denom) if denom>0 else float('nan')


def make_graph(rows, out):
    valid = [r for r in rows if r['mean_error_px'] != '']
    W,H = 1100,500
    canvas = np.full((H,W,3),255,np.uint8)
    left, right, top, bottom = 85,45,80,85
    if not valid:
        cv2.putText(canvas, 'No valid annotations to plot.', (100,250), cv2.FONT_HERSHEY_SIMPLEX, 1,(20,20,20),2)
        cv2.imwrite(str(out),canvas);return
    xs = [int(r['frame']) for r in valid]
    ys = [float(r['mean_error_px']) for r in valid]
    ymax = max(10.0, math.ceil(max(ys)*1.2/5)*5)
    xmin, xmax = min(xs), max(xs)
    if xmin==xmax: xmax+=1
    def pt(x,y):
        return (int(left+(x-xmin)/(xmax-xmin)*(W-left-right)), int(H-bottom-y/ymax*(H-top-bottom)))
    for j in range(6):
        yv = ymax*j/5; x,y=pt(xmin,yv)
        cv2.line(canvas,(left,y),(W-right,y),(229,229,229),1)
        cv2.putText(canvas,f'{yv:.1f}',(18,y+6),cv2.FONT_HERSHEY_SIMPLEX,.53,(55,55,55),1)
    cv2.line(canvas,(left,top),(left,H-bottom),(60,60,60),2)
    cv2.line(canvas,(left,H-bottom),(W-right,H-bottom),(60,60,60),2)
    cv2.putText(canvas,'STEP 3 V1 - MEAN CORNER ERROR', (left,42),cv2.FONT_HERSHEY_SIMPLEX,.86,(20,20,20),2)
    for i,(x,y) in enumerate(zip(xs,ys)):
        a=pt(x,y)
        if i: cv2.line(canvas,pt(xs[i-1],ys[i-1]),a,(180,110,25),2)
        cv2.circle(canvas,a,5,(180,110,25),-1)
        cv2.putText(canvas,str(x),(a[0]-10,H-bottom+24),cv2.FONT_HERSHEY_SIMPLEX,.43,(60,60,60),1)
        cv2.putText(canvas,f'{y:.1f}',(a[0]-10,a[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.4,(60,60,60),1)
    cv2.putText(canvas,'Original frame index', (W//2-85,H-17),cv2.FONT_HERSHEY_SIMPLEX,.6,(55,55,55),1)
    cv2.imwrite(str(out), canvas)


def evaluate(cap, requested, predictions, reference, out):
    rows=[]; details=[]
    for fi in requested:
        pr = predictions.get(fi)
        predicted = pr['points'] if pr else None
        rec=reference.get(fi)
        actual=None
        if isinstance(rec,dict) and all(rec.get(k) is not None for k in NAMES):
            actual=np.array([rec[k] for k in NAMES],np.float32)
        errors = np.linalg.norm(predicted-actual,axis=1) if predicted is not None and actual is not None else None
        row={'frame':fi,'status':pr['status'] if pr else 'NOT_IN_CSV','inliers':pr['inliers'] if pr else '', 'inlier_ratio':pr['ratio'] if pr else '',
             'annotated':1 if actual is not None else 0}
        for i,n in enumerate(NAMES):row[f'{n}_error_px']=round(float(errors[i]),3) if errors is not None else ''
        row['mean_error_px']=round(float(np.mean(errors)),3) if errors is not None else ''
        row['max_error_px']=round(float(np.max(errors)),3) if errors is not None else ''
        row['iou']=round(intersection_over_union(predicted,actual),5) if errors is not None else ''
        rows.append(row)
        if actual is not None:
            frame=read_frame(cap,fi)
            vis=overlay_image(frame,fi,predicted,actual,errors)
            cv2.imwrite(str(out/f'comparison_frame_{fi:04d}.jpg'),vis)
        if errors is not None:
            details.append({'frame':fi,'errors_px':{n:float(errors[i]) for i,n in enumerate(NAMES)}})
    fieldnames=['frame','status','inliers','inlier_ratio','annotated',*(f'{n}_error_px' for n in NAMES),'mean_error_px','max_error_px','iou']
    with (out/'corner_error.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
    make_graph(rows,out/'mean_error_graph.png')
    means=[float(r['mean_error_px']) for r in rows if r['mean_error_px']!='']
    summary={'requested_frames':requested,'annotated_frames':sum(r['annotated'] for r in rows),
             'evaluated_frames':len(means), 'overall_mean_corner_error_px':round(float(np.mean(means)),3) if means else None,
             'worst_frame':int(max((r for r in rows if r['mean_error_px']!=''),key=lambda r:r['mean_error_px'])['frame']) if means else None,
             'note':'Manual corners are approximate virtual intersections; this is not a physical metrology ground truth.'}
    (out/'evaluation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n[EVALUATION]')
    for r in rows:
        print(f" Frame {r['frame']:>4}: {'NOT EVALUATED' if r['mean_error_px']=='' else str(r['mean_error_px'])+'px mean, '+str(r['max_error_px'])+'px max'}")
    print('Results:',out.resolve())
    return summary


def main():
    args=args_parse()
    if args.roi<20 or args.zoom<=0: raise ValueError('--roi must be >=20 and --zoom must be >0')
    frames=list(dict.fromkeys(int(x.strip()) for x in args.frames.split(',') if x.strip()))
    if not frames: raise ValueError('No frames provided')
    args.out.mkdir(parents=True,exist_ok=True)
    preds=load_predictions(args.phone)
    if not args.video.is_file(): raise FileNotFoundError(f'Original video not found: {args.video}')
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open original video: {args.video}')
    ref_path=args.reference or (args.out/'manual_corners.json')
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in frames:
            if fi<0 or fi>=total: raise ValueError(f'Frame {fi} outside video range 0..{total-1}')
        if ref_path.is_file():
            loaded=json.loads(ref_path.read_text(encoding='utf-8'))
            if loaded.get('point_order') != list(NAMES):
                raise ValueError('Annotation point order mismatch. Expected TL,TR,BR,BL.')
            if loaded.get('source_video') and Path(loaded['source_video']).name.lower()!=args.video.name.lower():
                raise ValueError('Existing reference was made for a different video filename.')
            reference={int(k):v for k,v in loaded.get('frames',{}).items()}
        else: reference={}
        if not args.no_gui:
            print('Annotate approximate virtual intersections of each straight screen edge.')
            print('v1 names are preserved, even if phone is rotated: TL,TR,BR,BL from original labels.')
            try:
                for fi in frames:
                    if fi in reference and all(reference[fi].get(k) is not None for k in NAMES):
                        print(f'Skip frame {fi}: already annotated (delete entry from manual_corners.json to redo)')
                        continue
                    frame=read_frame(cap,fi)
                    pr=preds.get(fi)
                    points=pr['points'] if pr else None
                    entry=reference.get(fi, {})
                    for i,name in enumerate(NAMES):
                        if name in entry and entry[name] is not None:continue
                        predicted=points[i] if points is not None else None
                        selected=pick_corner(frame,name,fi,predicted,args.roi,args.zoom)
                        entry[name]=list(selected) if selected is not None else None
                    reference[fi]=entry
                    save_reference(args.out/'manual_corners.json',reference,args.video)
                    print('Saved frame',fi)
            except KeyboardInterrupt as exc:
                print('Stopped:',exc,'; saved annotations retained')
            finally:
                cv2.destroyAllWindows()
        elif not ref_path.is_file():
            raise FileNotFoundError(f'--no-gui requested but annotations do not exist: {ref_path}')
        evaluate(cap,frames,preds,reference,args.out)
    finally:
        cap.release()

if __name__=='__main__':main()
