r"""UnlockHolmes: manually validate the FIRST movement (Step 2 + Step 3 -> Step 4).

For each requested frame, annotate one contact point and 4 phone screen corners.
Each point is shown in its OWN zoomed window, centered at its automatic prediction.
No split screen; markers are tiny crosshairs. Saves annotations immediately.

Example (Windows CMD, project root):
python evaluation\evaluate_initial_segment.py --video video\v22.mp4 --finger results\v22\step2\finger.csv --phone results\v22\step3\phone_corners.csv --out results\eval\v22\initial --frames 21,24,27,30,32,35

Use --reuse-only to recompute plots from saved annotations without opening the GUI.
Requires opencv-python, numpy, matplotlib.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

CORNER_NAMES = ('TL', 'TR', 'BR', 'BL')
DEST = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
WINDOW = 'UnlockHolmes initial-segment evaluation'
COLORS = {'raw': (0, 210, 255), 'corrected': (0, 0, 255), 'picked': (0, 220, 0), 'auto': (0, 190, 255)}


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--finger', type=Path, required=True)
    p.add_argument('--phone', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', default='21,24,27,30,32,35')
    p.add_argument('--zoom', type=float, default=5, help='Magnification of original pixels (default 5)')
    p.add_argument('--window-width', type=int, default=1000)
    p.add_argument('--window-height', type=int, default=720)
    p.add_argument('--reuse-only', action='store_true', help='Recompute results from saved annotations, no GUI')
    p.add_argument('--redo', action='store_true', help='Reannotate already saved frames')
    return p.parse_args()


def number(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def point(row, a, b):
    if row is None:
        return None
    x, y = number(row.get(a)), number(row.get(b))
    return [x, y] if x is not None and y is not None else None


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {int(row['frame']): row for row in csv.DictReader(f) if row.get('frame', '').strip()}


def get_quad(row):
    pts = [point(row, name+'_x', name+'_y') for name in CORNER_NAMES]
    if any(p is None for p in pts):
        return None
    return pts


def cross(img, x, y, color, size=3, thickness=1):
    p = (int(round(x)), int(round(y)))
    cv2.line(img, (p[0]-size, p[1]), (p[0]+size, p[1]), color, thickness, cv2.LINE_AA)
    cv2.line(img, (p[0], p[1]-size), (p[0], p[1]+size), color, thickness, cv2.LINE_AA)


def choose_zoomed_point(frame, frame_no, what, predicted, other_points, zoom, window_width, window_height):
    """Single enlarged image, with +/- zoom, arrow keys to pan and a mouse click to select.

    Keep displayed coordinates in ORIGINAL frame pixels regardless of zoom/pan.
    """
    h, w = frame.shape[:2]
    if predicted is None:
        predicted = [w/2, h/2]
    view_w, view_h = window_width, window_height - 75
    state = {'cx': float(predicted[0]), 'cy': float(predicted[1]), 'zoom': float(zoom),
             'picked': None, 'origin': (0,0), 'scale': zoom}

    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and y >= 75:
            x0, y0 = state['origin']
            scale = state['scale']
            state['picked'] = [float(np.clip(x0 + (x + 0.5) / scale, 0, w - 1)),
                               float(np.clip(y0 + (y - 75 + 0.5) / state['scale_y'], 0, h - 1))]

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, window_width, window_height)
    cv2.setMouseCallback(WINDOW, mouse)
    while True:
        z = state['zoom']
        crop_w = max(10, int(math.ceil(view_w / z)))
        crop_h = max(10, int(math.ceil(view_h / z)))
        x0 = round(state['cx'] - crop_w/2)
        y0 = round(state['cy'] - crop_h/2)
        # Pad out-of-image regions rather than altering the coordinate mapping.
        x1, y1 = x0 + crop_w, y0 + crop_h
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x1, w), min(y1, h)
        crop = np.full((crop_h, crop_w, 3), 40, np.uint8)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = frame[sy0:sy1, sx0:sx1]
        actual_scale_x = view_w/crop_w
        actual_scale_y = view_h/crop_h
        view = cv2.resize(crop, (view_w, view_h), interpolation=cv2.INTER_NEAREST)
        header = np.full((75, view_w, 3), 25, np.uint8)
        lines = [f'Frame {frame_no} | {what} | zoom {z:.1f}x',
                 'Click TRUE position, then ENTER | arrows: pan | +/-: zoom | R: retry | S: skip | Q: quit']
        for i, label in enumerate(lines):
            cv2.putText(header, label, (10, 27+i*31), cv2.FONT_HERSHEY_SIMPLEX, .58, (245,245,245), 1, cv2.LINE_AA)
        canvas = np.vstack([header, view])
        def marker(p, color, size=3):
            if p is None:
                return
            x = (p[0]-x0)*actual_scale_x
            y = 75+(p[1]-y0)*actual_scale_y
            if 0 <= x < view_w and 75 <= y < window_height:
                cross(canvas, x, y, color, size=size, thickness=1)
        for p, col in other_points:
            marker(p, col, 3)
        marker(predicted, COLORS['auto'], 4)
        marker(state['picked'], COLORS['picked'], 5)
        # IMPORTANT: mapping uses actual effective resize scales.
        state['origin'] = (x0, y0)
        state['scale'] = actual_scale_x
        state['scale_y'] = actual_scale_y
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKeyEx(30)
        if key in (13, 10, ord('w'), ord('W')):
            if state['picked'] is not None:
                return [round(c, 3) for c in state['picked']], False
            print('[WARN] Click a point before saving, or press S to skip.')
        elif key in (ord('s'), ord('S')):
            return None, False
        elif key in (ord('r'), ord('R')):
            state['picked'] = None
        elif key in (ord('+'), ord('=')):
            state['zoom'] = min(16.0, z * 1.25)
        elif key in (ord('-'), ord('_')):
            state['zoom'] = max(1.0, z/1.25)
        elif key in (2424832, 81):
            state['cx'] -= 18
        elif key in (2555904, 83):
            state['cx'] += 18
        elif key in (2490368, 82):
            state['cy'] -= 18
        elif key in (2621440, 84):
            state['cy'] += 18
        elif key in (ord('q'), ord('Q'), 27):
            return None, True
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None, True
        except cv2.error:
            return None, True


def homography(quad, xy):
    if quad is None or xy is None:
        return None
    q = np.asarray(quad, np.float32)
    p = np.asarray(xy, np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or not np.isfinite(p).all():
        return None
    if abs(cv2.contourArea(q)) < 100 or not cv2.isContourConvex(q.reshape(-1,1,2)):
        return None
    H = cv2.getPerspectiveTransform(q, DEST)
    uv = cv2.perspectiveTransform(p.reshape(1,1,2), H)[0,0]
    if not np.isfinite(uv).all():
        return None
    return [float(uv[0]), float(uv[1])]


def normdist(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))) if a is not None and b is not None else None


def assess(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def stats(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return {'count':len(vals),'mean':round(float(np.mean(vals)),6) if vals else None,
                'max':round(float(max(vals)),6) if vals else None}

    summary = {'frames_evaluated':len(rows), 'frame_indices':[r['frame'] for r in rows],
               'A_error_vs_D':stats('A_error'), 'B_error_vs_D':stats('B_error'),
               'C_error_vs_D':stats('C_error'),
               'mean_step2_gain_A_to_B':None, 'mean_step3_gain_B_to_C':None,
               'reference':'D = manually clicked fingertip + manually clicked screen corners (approximate only)',
               'warning':'Six sparse frames cannot reconstruct the full pattern or establish exact physical contact.'}
    for field, a, b in [('mean_step2_gain_A_to_B','A_error','B_error'),
                        ('mean_step3_gain_B_to_C','B_error','C_error')]:
        diffs = [r[a]-r[b] for r in rows if r.get(a) is not None and r.get(b) is not None]
        if diffs:
            summary[field] = round(float(np.mean(diffs)),6)
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    fields = ['frame']
    for k in ('A','B','C','D'):
        fields.extend([k+'_u', k+'_v'])
    fields += ['A_error','B_error','C_error']
    with (out/'initial_homography_eval.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in rows:
            item={'frame':r['frame']}
            for k in ('A','B','C','D'):
                p=r.get(k)
                item[k+'_u']=round(p[0],6) if p else ''
                item[k+'_v']=round(p[1],6) if p else ''
            for k in ('A','B','C'):
                item[k+'_error']=round(r[k+'_error'],6) if r.get(k+'_error') is not None else ''
            writer.writerow(item)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for label, color, marker in [('A','tab:gray','o'),('B','tab:blue','o'),
                                 ('C','tab:orange','o'),('D','tab:green','x')]:
        pairs=[(r['frame'],r[label]) for r in rows if r.get(label) is not None]
        if pairs:
            pts=np.asarray([p for _,p in pairs])
            ax.plot(pts[:,0],pts[:,1],marker=marker,label=label,linewidth=1.7)
            for frame,p in pairs:
                ax.annotate(str(frame),tuple(p),fontsize=8,xytext=(3,4),textcoords='offset points')
    ax.set_aspect('equal',adjustable='datalim');ax.invert_yaxis()
    ax.set(xlabel='Normalized screen u',ylabel='Normalized screen v',
           title='Initial trajectory: A raw/auto, B corrected/auto, C corrected/manual, D manual/manual')
    ax.grid(alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(out/'initial_trajectory_comparison.png',dpi=190);plt.close(fig)

    fig, ax=plt.subplots(figsize=(9,4.5))
    for k in ('A','B','C'):
        values=[(r['frame'],r[k+'_error']) for r in rows if r.get(k+'_error') is not None]
        if values:
            ax.plot([x for x,y in values],[y for x,y in values],'-o',label=f'{k} vs D')
    ax.set(xlabel='Video frame',ylabel='Normalized Euclidean distance',title='Initial frames: localization error against manual reference')
    ax.grid(alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(out/'initial_error_by_frame.png',dpi=190);plt.close(fig)

    print('\n[DONE] Initial segment evaluation')
    print('Results:',out.resolve())
    for label in ('A','B','C'):
        print(f'  {label} mean error vs D:',summary[label+'_error_vs_D']['mean'])
    print('  A -> B mean gain:',summary['mean_step2_gain_A_to_B'])
    print('  B -> C mean gain:',summary['mean_step3_gain_B_to_C'])


def main():
    args=arguments()
    for path in (args.video,args.finger,args.phone):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.zoom < 1 or args.window_width < 400 or args.window_height < 300:
        raise ValueError('Use zoom >= 1, window-width >=400 and window-height>=300')
    frames=sorted(set(int(x.strip()) for x in args.frames.split(',') if x.strip()))
    finger=read_csv(args.finger);phone=read_csv(args.phone)
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.video}')
    length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx in frames:
        if idx not in finger or idx not in phone or not 0<=idx<length:
            raise ValueError(f'Frame {idx} missing from CSV or outside video')
    args.out.mkdir(parents=True,exist_ok=True)
    ann_path=args.out/'initial_annotations.json'
    if ann_path.is_file():
        data=json.loads(ann_path.read_text(encoding='utf-8'))
        annotations=data.get('frames',{})
    else:
        annotations={}
    aborted=False
    try:
        if args.reuse_only and not ann_path.is_file():
            raise FileNotFoundError(f'No saved annotations at {ann_path}')
        if not args.reuse_only:
            for idx in frames:
                if str(idx) in annotations and not args.redo:
                    print(f'Frame {idx}: saved annotation exists; skipping (use --redo to redo).')
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok,frame=cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot read frame {idx}')
                fr,ph=finger[idx],phone[idx]
                raw=point(fr,'raw_x','raw_y') or point(fr,'x','y')
                corrected=point(fr,'corrected_x','corrected_y') or point(fr,'x','y')
                q=get_quad(ph)
                if q is None:
                    raise ValueError(f'No phone quad at frame {idx}')
                others=[]
                if raw:others.append((raw,COLORS['raw']))
                clicked,quit_now=choose_zoomed_point(frame,idx,'FINGER CONTACT',corrected,
                    others,args.zoom,args.window_width,args.window_height)
                if quit_now:
                    aborted=True;break
                corners={}
                if clicked is not None:
                    for j,name in enumerate(CORNER_NAMES):
                        p,quit_now=choose_zoomed_point(frame,idx,f'SCREEN {name}',q[j],[],
                            args.zoom,args.window_width,args.window_height)
                        if quit_now:
                            aborted=True;break
                        corners[name]=p
                    if aborted:break
                annotations[str(idx)]={'contact':clicked,'corners':corners}
                ann_path.write_text(json.dumps({'source_video':str(args.video), 'frames':annotations,
                    'note':'Human-annotated approximate contact and straight-edge virtual corners.'},
                    ensure_ascii=False,indent=2),encoding='utf-8')
                print(f'Frame {idx}: annotation saved')
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if aborted:
        print('[INFO] Cancelled. Completed frames are saved; run again to resume.')
    records=[]
    for idx in frames:
        ann=annotations.get(str(idx))
        if not ann:
            continue
        contact=ann.get('contact')
        manual_q=[ann.get('corners',{}).get(n) for n in CORNER_NAMES]
        if contact is None or any(p is None for p in manual_q):
            print(f'Frame {idx}: missing manual contact or corners; not included in paired comparison')
            continue
        fr,ph=finger[idx],phone[idx]
        raw=point(fr,'raw_x','raw_y') or point(fr,'x','y')
        cor=point(fr,'corrected_x','corrected_y') or point(fr,'x','y')
        q=get_quad(ph)
        A=homography(q,raw)
        B=homography(q,cor)
        C=homography(manual_q,cor)
        D=homography(manual_q,contact)
        records.append({'frame':idx,'A':A,'B':B,'C':C,'D':D,
                        'A_error':normdist(A,D),'B_error':normdist(B,D),'C_error':normdist(C,D)})
    if not records:
        print('[WARN] No complete annotated frames to compare.')
        return
    assess(records,args.out)

if __name__=='__main__':
    main()
