"""UnlockHolmes Step 4: fingertip camera pixels -> phone-plane normalized (u,v).

Uses Step 2 finger.csv and Step 3 v1 phone_corners.csv. No pattern guessing.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np

NAMES = ('TL', 'TR', 'BR', 'BL')
DEST = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
VALID_STATUSES = {'anchor', 'tracked', 'ok', 'recovered'}


def args_parser():
    p = argparse.ArgumentParser(description='Step 4: normalize fingertip trajectory using tracked phone corners')
    p.add_argument('--video', type=Path, required=True, help='original MP4 video')
    p.add_argument('--meta', type=Path, required=True, help='Step 1 video_info.json')
    p.add_argument('--finger', type=Path, required=True, help='Step 2 finger.csv')
    p.add_argument('--phone', type=Path, required=True, help='Step 3 v1 phone_corners.csv')
    p.add_argument('--out', type=Path, default=Path('results/step4'))
    p.add_argument('--show', action='store_true', help='show a preview during processing')
    p.add_argument('--canvas', type=int, default=600, help='normalized preview square size (pixels)')
    p.add_argument('--margin', type=float, default=0.15, help='normalized coordinate margin for visualization')
    return p.parse_args()


def read_csv_by_frame(path: Path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames or 'frame' not in rdr.fieldnames:
            raise ValueError(f'Missing frame column: {path}')
        return {int(r['frame']): r for r in rdr if r.get('frame', '').strip()}


def optional_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def get_quad(row):
    if row is None:
        return None, 'missing_phone_frame'
    status = str(row.get('status', '')).strip().lower()
    if status not in VALID_STATUSES:
        return None, 'bad_phone_status:' + (status or 'empty')
    values = [optional_float(row.get(f'{name}_{axis}')) for name in NAMES for axis in ('x', 'y')]
    if any(v is None for v in values):
        return None, 'missing_phone_corners'
    q = np.asarray(values, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return None, 'invalid_phone_geometry'
    area = abs(cv2.contourArea(q))
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if area < 100 or min(sides) < 8:
        return None, 'invalid_phone_geometry'
    return q, ''


def transform_point(q, xy):
    h = cv2.getPerspectiveTransform(q, DEST)
    out = cv2.perspectiveTransform(np.asarray(xy, np.float32).reshape(1, 1, 2), h)[0, 0]
    if not np.isfinite(out).all():
        return None
    return float(out[0]), float(out[1])


def to_canvas(u, v, size, margin):
    # Leave space for slight outside-screen fingertip excursions.
    return round(size * (margin + u * (1 - 2 * margin))), round(size * (margin + v * (1 - 2 * margin)))


def draw_canvas(trail, current, size, margin):
    img = np.full((size, size, 3), 248, dtype=np.uint8)
    box = [to_canvas(u,v,size,margin) for u,v in ((0,0),(1,0),(1,1),(0,1))]
    cv2.polylines(img, [np.asarray(box, np.int32)], True, (75,75,75), 2)
    # Reference axes, not Android lock node positions.
    for label, coord in [('TL',(0,0)),('TR',(1,0)),('BR',(1,1)),('BL',(0,1))]:
        xy = to_canvas(*coord,size,margin)
        cv2.circle(img, xy, 5, (60,60,60), -1)
        cv2.putText(img, label, (xy[0]+8, xy[1]-5), cv2.FONT_HERSHEY_SIMPLEX, .5, (40,40,40), 1, cv2.LINE_AA)
    last = None
    for u,v,continuous in trail[-2000:]:
        now = to_canvas(u,v,size,margin)
        if last is not None and continuous:
            cv2.line(img, last, now, (48,122,210), 2, cv2.LINE_AA)
        last = now
    if current is not None:
        cv2.circle(img, to_canvas(*current,size,margin), 6, (20,20,225), -1)
    cv2.putText(img, 'Normalized phone plane (not 3x3 grid)', (12,25), cv2.FONT_HERSHEY_SIMPLEX,.55,(35,35,35),1,cv2.LINE_AA)
    return img


def main():
    a = args_parser()
    if a.canvas < 250 or not (0 < a.margin < .4):
        raise ValueError('Use --canvas >= 250 and 0 < --margin < 0.4')
    for path in [a.video, a.meta, a.finger, a.phone]:
        if not path.is_file():
            raise FileNotFoundError(f'File not found: {path}')
    meta = json.loads(a.meta.read_text(encoding='utf-8'))
    start, end = int(meta['start_frame']), int(meta['end_frame'])
    if start > end:
        raise ValueError('Invalid Step 1 start/end range')
    fingers = read_csv_by_frame(a.finger)
    phones = read_csv_by_frame(a.phone)
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise RuntimeError('Cannot open input video')
    fps = float(meta.get('fps') or cap.get(cv2.CAP_PROP_FPS) or 24)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or w <= 0 or h <= 0:
        raise ValueError('Invalid video fps/size')
    a.out.mkdir(parents=True, exist_ok=True)
    csv_out = a.out/'screen_trajectory.csv'
    video_out = a.out/'screen_overlay.mp4'
    normalized_out = a.out/'normalized_trajectory.mp4'
    writer = cv2.VideoWriter(str(video_out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    writer_norm = cv2.VideoWriter(str(normalized_out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(a.canvas,a.canvas))
    if not writer.isOpened() or not writer_norm.isOpened():
        raise RuntimeError('Cannot open output video writer')
    fieldnames = ['frame','time_sec','status','reason','finger_source','finger_x','finger_y','u','v','inside_screen','phone_status','phone_inliers','phone_inlier_ratio']
    counts = {'ok':0,'missing_finger':0,'invalid_phone':0,'outside_screen':0}
    trail=[]; previous_ok=False; rows=0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        with csv_out.open('w',newline='',encoding='utf-8') as outf:
            wr=csv.DictWriter(outf,fieldnames=fieldnames);wr.writeheader()
            for fi in range(start,end+1):
                ok,frame=cap.read()
                if not ok:
                    print(f'[WARN] Video ended early at frame {fi}')
                    break
                fr=fingers.get(fi); ph=phones.get(fi)
                quad,reason=get_quad(ph)
                fx=optional_float(fr.get('x')) if fr else None
                fy=optional_float(fr.get('y')) if fr else None
                if str(fr.get('source','')).lower()=='lost' if fr else False:
                    fx=fy=None
                status='ok'; pos=None
                if quad is None:
                    status='invalid_phone'; counts[status]+=1
                elif fx is None or fy is None:
                    status='missing_finger';reason='missing_fingertip';counts[status]+=1
                else:
                    pos=transform_point(quad,(fx,fy))
                    if pos is None:
                        status='invalid_phone';reason='projection_failed';counts[status]+=1
                    else:
                        status='ok';counts['ok']+=1
                        if not (0<=pos[0]<=1 and 0<=pos[1]<=1): counts['outside_screen']+=1
                        trail.append((pos[0],pos[1],previous_ok))
                previous_ok = status=='ok'
                if quad is not None:
                    cv2.polylines(frame,[np.int32(np.rint(quad))],True,(0,220,0),2,cv2.LINE_AA)
                if fx is not None and fy is not None:
                    cv2.circle(frame,(round(fx),round(fy)),6,(0,0,255),-1)
                msg = f'Frame {fi} | {status}' + (f' | u={pos[0]:.3f} v={pos[1]:.3f}' if pos else '')
                cv2.putText(frame,msg,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(frame,msg,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                canvas=draw_canvas(trail,pos,a.canvas,a.margin)
                writer.write(frame);writer_norm.write(canvas)
                if a.show:
                    preview=cv2.resize(frame,(round(w*min(1,850/w)),round(h*min(1,850/w))))
                    cv2.imshow('Step4 - camera',preview);cv2.imshow('Step4 - normalized',canvas)
                    if cv2.waitKey(1)&255 in (27,ord('q')):
                        print('[INFO] Preview stopped by user; outputs are partial')
                        break
                wr.writerow({'frame':fi,'time_sec':round(fi/fps,5),'status':status,'reason':reason,'finger_source':fr.get('source','') if fr else '',
                    'finger_x':fx if fx is not None else '', 'finger_y':fy if fy is not None else '',
                    'u':round(pos[0],6) if pos else '', 'v':round(pos[1],6) if pos else '',
                    'inside_screen':int(0<=pos[0]<=1 and 0<=pos[1]<=1) if pos else '',
                    'phone_status':ph.get('status','') if ph else '',
                    'phone_inliers':ph.get('inliers','') if ph else '',
                    'phone_inlier_ratio':ph.get('inlier_ratio','') if ph else ''})
                rows+=1
    finally:
        cap.release();writer.release();writer_norm.release();cv2.destroyAllWindows()
    summary={'frames_processed':rows,'start_frame':start,'end_frame':end,'valid_projection_frames':counts['ok'],
        'missing_fingertip_frames':counts['missing_finger'],'invalid_phone_frames':counts['invalid_phone'],
        'projected_outside_screen_frames':counts['outside_screen'],
        'corner_convention':'TL->(0,0), TR->(1,0), BR->(1,1), BL->(0,1) using original Step3 labels; no reordering',
        'warnings':['This is a planar projection of visible fingertip, not physical contact point.',
                    'Phone tracking drift propagates directly into projected coordinates.',
                    'No Android pattern nodes are inferred in this step.']}
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[DONE] Step 4')
    for p in (csv_out,video_out,normalized_out,a.out/'summary.json'):
        print(' ',p.resolve())
    print('  valid:',counts['ok'],'/',rows,'outside:',counts['outside_screen'],'invalid phone:',counts['invalid_phone'])

if __name__=='__main__':
    main()
