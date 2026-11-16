"""UnlockHolmes Step 3: initialize each of 4 screen edges with 3 clicks;
track the edges (not hand/background keypoints) and intersect fitted lines.

Works with Step 4's phone_corners.csv. No automatic recovery from lost tracking:
never silently propagate a warped quadrilateral as valid.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ('TL', 'TR', 'BR', 'BL')
EDGES = ('TL-TR', 'TR-BR', 'BR-BL', 'BL-TL')
COLORS = ((40, 210, 60), (255, 190, 30), (60, 160, 255), (255, 100, 210))


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=None)
    p.add_argument('--meta', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('results/step3_edges'))
    p.add_argument('--select-zoom', type=float, default=3.0,
                   help='Selection crop enlargement, with fit-to-screen cap')
    p.add_argument('--edge-points-json', type=Path, help='Optional 12 clicked points as four lists of 3 [x,y], skipping GUI')
    p.add_argument('--show', action='store_true')
    p.add_argument('--search-ratio', type=float, default=0.032,
                   help='Edge search normal radius divided by current screen diagonal')
    p.add_argument('--shift-ratio', type=float, default=0.045,
                   help='Maximum corner displacement / diagonal per frame')
    p.add_argument('--deform-ratio', type=float, default=0.028,
                   help='Maximum per-corner displacement deviation from mean / diagonal')
    p.add_argument('--edge-min-inliers', type=int, default=7)
    p.add_argument('--edge-threshold', type=float, default=12.0,
                   help='Minimum image gradient along edge normal (8-bit intensity units)')
    p.add_argument('--max-edge-residual-ratio', type=float, default=0.011,
                   help='Maximum mean edge line fit residual divided by screen diagonal')
    return p.parse_args()


def frame_at(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Cannot read frame {idx}')
    return frame


def fit_line(points):
    """Orthogonal least squares line, returned as point and normalized tangent."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError('At least two points are required')
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    direction = vt[0]
    if np.linalg.norm(direction) < 1e-9:
        raise ValueError('Degenerate line')
    return center, direction / np.linalg.norm(direction)


def intersect(l1, l2):
    p, d = l1
    q, e = l2
    matrix = np.stack((d, -e), axis=1)
    if abs(np.linalg.det(matrix)) < 0.045:
        raise ValueError('Adjacent lines are nearly parallel')
    t = np.linalg.solve(matrix, q - p)[0]
    return p + t * d


def lines_to_quad(lines):
    # lines: top(TL-TR), right(TR-BR), bottom(BR-BL), left(BL-TL)
    return np.asarray([intersect(lines[3], lines[0]), intersect(lines[0], lines[1]),
                       intersect(lines[1], lines[2]), intersect(lines[2], lines[3])], np.float32)


def valid_quad(q, width, height):
    if not np.isfinite(q).all() or q.shape != (4, 2):
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(q.reshape(-1, 1, 2)) < 150:
        return False
    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if np.min(sides) < 12:
        return False
    if np.any(q[:, 0] < -width * .05) or np.any(q[:, 0] > width * 1.05):
        return False
    if np.any(q[:, 1] < -height * .05) or np.any(q[:, 1] > height * 1.05):
        return False
    return True


def select_edges(frame, zoom):
    h, w = frame.shape[:2]
    # Magnify a phone-centered region. Selecting its crop center manually keeps
    # the window small even for 1280x720 input.
    name = 'Step3 edges - select phone center then 12 edge points'
    state = {'center': None, 'clicks': []}
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    display_scale = min(1.0, 1100 / w, 720 / h)
    thumb = cv2.resize(frame, None, fx=display_scale, fy=display_scale)
    def mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state['center'] is None:
            state['center'] = np.array([x / display_scale, y / display_scale], np.float64)
        elif len(state['clicks']) < 12:
            state['clicks'].append(np.array([crop_x + x / actual_zoom, crop_y + y / actual_zoom], np.float64))
    cv2.setMouseCallback(name, mouse)
    crop_x = crop_y = 0.
    actual_zoom = 1.
    while state['center'] is None:
        vis = thumb.copy()
        cv2.putText(vis, 'Click approximate PHONE CENTER (then zoomed 12-point selection)',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
        cv2.imshow(name, vis)
        k = cv2.waitKey(30) & 0xff
        if k in (27, ord('q')):
            cv2.destroyWindow(name)
            raise KeyboardInterrupt('Cancelled')
    # Need enough room around the phone; initial window approx 80% of phone length.
    center = state['center']
    crop_w = min(w, max(280, int(w / max(1.0, zoom) * 1.55)))
    crop_h = min(h, max(170, int(h / max(1.0, zoom) * 1.55)))
    crop_x = int(np.clip(center[0] - crop_w / 2, 0, w - crop_w))
    crop_y = int(np.clip(center[1] - crop_h / 2, 0, h - crop_h))
    # 1000x700 is safe for most monitors. 1px in source -> actual_zoom px.
    actual_zoom = min(float(zoom), 1100 / crop_w, 680 / crop_h)
    crop = frame[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
    while True:
        vis = cv2.resize(crop, None, fx=actual_zoom, fy=actual_zoom)
        for j, p in enumerate(state['clicks']):
            x, y = np.rint((p - [crop_x, crop_y]) * actual_zoom).astype(int)
            color = COLORS[j // 3]
            cv2.drawMarker(vis, (int(x), int(y)), color, cv2.MARKER_CROSS, 11, 1)
            cv2.putText(vis, str(j + 1), (int(x) + 5, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1)
        for i in range(4):
            st = state['clicks'][3 * i:3 * i + 3]
            if len(st) >= 2:
                p0, d = fit_line(st)
                unit = d * 2000
                a = np.rint((p0 - unit - [crop_x, crop_y]) * actual_zoom).astype(int)
                b = np.rint((p0 + unit - [crop_x, crop_y]) * actual_zoom).astype(int)
                cv2.line(vis, tuple(a), tuple(b), COLORS[i], 1)
        n = len(state['clicks'])
        prompt = ('ENTER save | B undo | R reset | Q quit' if n == 12 else
                  f'{EDGES[n // 3]}: select point {n % 3 + 1}/3 (straight portion)')
        cv2.putText(vis, prompt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .54, (255, 255, 255), 3)
        cv2.putText(vis, prompt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .54, (10, 60, 255), 1)
        cv2.imshow(name, vis)
        k = cv2.waitKey(30) & 0xff
        if k in (27, ord('q')):
            cv2.destroyWindow(name)
            raise KeyboardInterrupt('Cancelled')
        if k in (ord('b'), 8, 127) and state['clicks']:
            state['clicks'].pop()
        if k == ord('r'):
            state['clicks'].clear()
        if k in (13, 10, ord('w'), ord('s')) and n == 12:
            try:
                lines = [fit_line(state['clicks'][3*i:3*i+3]) for i in range(4)]
                q = lines_to_quad(lines)
                if not valid_quad(q, w, h):
                    raise ValueError('Invalid quad; review click order and edge selection')
                # Check 3 points of each edge align reasonably.
                diag = float(np.linalg.norm(q.max(axis=0) - q.min(axis=0)))
                for i in range(4):
                    points = np.asarray(state['clicks'][3*i:3*i+3]); p0,d=lines[i]
                    residual = np.abs(d[0]*(points[:,1]-p0[1])-d[1]*(points[:,0]-p0[0]))
                    if residual.max() > max(3., diag * .025):
                        raise ValueError(f'Edge {EDGES[i]} has inconsistent 3 clicks')
                break
            except ValueError as e:
                print('[WARN]', e, 'Use B or R to correct clicks')
    cv2.destroyWindow(name)
    return q, np.asarray(state['clicks']).reshape(4, 3, 2)


def find_edge(gray, edge, diag, cfg):
    """Scan image gradients normal to predicted side and robustly fit a line."""
    h, w = gray.shape
    a, b = [np.asarray(x, np.float64) for x in edge]
    vec = b - a
    length = np.linalg.norm(vec)
    if length < 12:
        return None, 0, np.inf
    tangent = vec / length
    normal = np.array([-tangent[1], tangent[0]])
    radius = int(np.clip(diag * cfg.search_ratio, 3, 24))
    sample_count = max(20, min(100, int(length / 3)))
    along = np.linspace(.12, .88, sample_count)
    offsets = np.arange(-radius, radius + 1)
    rows = []
    for t in along:
        base = a * (1 - t) + b * t
        samples = base + offsets[:, None] * normal
        # cv2.getRectSubPix would be slower; bilinear interpolate through remap.
        sx = samples[:, 0].astype(np.float32).reshape(1, -1)
        sy = samples[:, 1].astype(np.float32).reshape(1, -1)
        if (sx.min() < 1 or sy.min() < 1 or sx.max() >= w-1 or sy.max() >= h-1):
            continue
        profile = cv2.remap(gray, sx, sy, cv2.INTER_LINEAR).ravel().astype(np.float32)
        # Symmetric finite difference over 2 px to resist pixel noise.
        contrast = np.abs(profile[2:] - profile[:-2]) * .5
        if len(contrast) == 0:
            continue
        # Prefer edges close to predicted line; texture far away is penalized.
        score = contrast - .55 * np.abs(offsets[1:-1])
        j = int(np.argmax(score)) + 1
        if contrast[j-1] < cfg.edge_threshold:
            continue
        rows.append((samples[j], float(contrast[j-1])))
    if len(rows) < cfg.edge_min_inliers:
        return None, len(rows), np.inf
    pts = np.array([x for x, _ in rows], np.float64)
    # Robust fit: iterative inlier trimming relative to fitted line.
    keep = np.ones(len(pts), bool)
    for _ in range(4):
        if keep.sum() < cfg.edge_min_inliers:
            return None, int(keep.sum()), np.inf
        line = fit_line(pts[keep])
        p, d = line
        res = np.abs(d[0]*(pts[:,1]-p[1])-d[1]*(pts[:,0]-p[0]))
        cutoff = max(2.0, min(4.5, diag * .009))
        revised = res < cutoff
        if np.array_equal(revised, keep):
            break
        keep = revised
    if keep.sum() < max(cfg.edge_min_inliers, int(len(pts) * .28)):
        return None, int(keep.sum()), np.inf
    line = fit_line(pts[keep])
    p, d = line
    residual = float(np.mean(np.abs(d[0]*(pts[keep,1]-p[1])-d[1]*(pts[keep,0]-p[0]))))
    if residual > diag * cfg.max_edge_residual_ratio:
        return None, int(keep.sum()), residual
    return line, int(keep.sum()), residual


def track_frame(gray, prev_quad, velocity, cfg):
    h, w = gray.shape
    diag = float(np.linalg.norm(prev_quad.max(axis=0) - prev_quad.min(axis=0)))
    guess = prev_quad + velocity
    results = [find_edge(gray, (guess[i], guess[(i+1)%4]), diag, cfg) for i in range(4)]
    counts = [x[1] for x in results]
    residuals = [x[2] for x in results]
    if any(line is None for line, _, _ in results):
        return None, 'edge_not_found', counts, residuals, np.nan, np.nan
    try:
        q = lines_to_quad([x[0] for x in results])
    except ValueError:
        return None, 'parallel_lines', counts, residuals, np.nan, np.nan
    if not valid_quad(q, w, h):
        return None, 'invalid_quad', counts, residuals, np.nan, np.nan
    motion = q-prev_quad
    maxshift = float(np.max(np.linalg.norm(motion, axis=1)))
    deform = float(np.max(np.linalg.norm(motion-motion.mean(axis=0), axis=1)))
    if maxshift > diag*cfg.shift_ratio:
        return None, 'shift_exceeded', counts, residuals, maxshift, deform
    if deform > diag*cfg.deform_ratio:
        return None, 'deformation_exceeded', counts, residuals, maxshift, deform
    area_ratio = float(cv2.contourArea(q)/cv2.contourArea(prev_quad))
    if not (.84 <= area_ratio <= 1.19):
        return None, 'area_change_exceeded', counts, residuals, maxshift, deform
    # Require substantial coverage on all sides, not just 7 nearby edge pixels.
    if min(counts) < cfg.edge_min_inliers:
        return None, 'low_edge_support', counts, residuals, maxshift, deform
    return q, 'tracked', counts, residuals, maxshift, deform


def overlay(frame, idx, quad, status, counts=None):
    vis = frame.copy()
    color = (0, 210, 0) if status in ('anchor','tracked') else (0, 0, 255)
    if quad is not None:
        poly = np.rint(quad).astype(np.int32)
        cv2.polylines(vis, [poly], True, color, 2)
        for name, p in zip(NAMES, poly):
            cv2.circle(vis, tuple(p), 5, (0,255,255), -1)
            cv2.putText(vis, name, tuple(p+[7,-7]), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
    cv2.putText(vis, f'FRAME {idx} | {status.upper()} | edge pts {counts or []}',
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .63, (0,0,0), 4)
    cv2.putText(vis, f'FRAME {idx} | {status.upper()} | edge pts {counts or []}',
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .63, color, 2)
    return vis


def run_direction(cap, anchor, indices, initial, cfg):
    outcomes={}
    prev = initial.copy()
    velocity = np.zeros((4,2), np.float32)
    lost = False
    for idx in indices:
        if lost:
            outcomes[idx] = (None, 'lost', [0]*4, [np.nan]*4, np.nan, np.nan)
            continue
        frame=frame_at(cap,idx)
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        q,status,counts,residuals,shift,deform=track_frame(gray,prev,velocity,cfg)
        outcomes[idx]=(q, status, counts,residuals,shift,deform)
        if q is None:
            lost=True  # no silent reuse / unverified recovery
        else:
            velocity = np.clip(q-prev, -8, 8) * .55
            prev=q
    return outcomes


def main():
    cfg=args_parser()
    if cfg.select_zoom <= 0 or cfg.search_ratio <= 0 or cfg.shift_ratio <= 0 or cfg.deform_ratio <= 0:
        raise ValueError('Zoom and all ratio parameters must be positive')
    info=json.loads(cfg.meta.read_text(encoding='utf-8'))
    video=cfg.video or Path(info['source_video'])
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video}')
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        anchor=int(info['anchor_frame']); start=int(info['start_frame']); end=int(info['end_frame'])
        if not (0 <= start <= end < total and 0 <= anchor < total and fps>0):
            raise ValueError('Invalid anchor/start/end')
        frame=frame_at(cap,anchor)
        if cfg.edge_points_json:
            data=json.loads(cfg.edge_points_json.read_text(encoding='utf-8'))
            if isinstance(data,dict):data=data.get('edge_points', data)
            samples=np.asarray(data,dtype=np.float64).reshape(4,3,2)
            quad=lines_to_quad([fit_line(x) for x in samples])
            if not valid_quad(quad,w,h):raise ValueError('Invalid initial 12-point edges')
        else:
            print('[Step3 edges] First click PHONE CENTER to zoom; then 3 clicks per side:')
            print('  TL-TR (short), TR-BR (long), BR-BL (short), BL-TL (long)')
            print('  Straight edge portions ONLY (avoid rounded corners and fingertip).')
            print('  B=undo, R=reset, Enter/W/S=save, Q=quit')
            quad,samples=select_edges(frame,cfg.select_zoom)
        cfg.out.mkdir(parents=True,exist_ok=True)
        (cfg.out/'phone_anchor.json').write_text(json.dumps({
            'anchor_frame':anchor,
            'corners':{n:[round(float(a),3) for a in q] for n,q in zip(NAMES,quad)},
            'edge_points':samples.tolist()},indent=2),encoding='utf-8')
        cv2.imwrite(str(cfg.out/'phone_anchor.jpg'), overlay(frame,anchor,quad,'anchor'))
        forward=list(range(anchor+1,end+1)) if end>anchor else []
        backward=list(range(anchor-1,start-1,-1)) if start<anchor else []
        results={anchor:(quad,'anchor',[0]*4,[0.]*4,0.,0.)}
        results.update(run_direction(cap,anchor,forward,quad,cfg))
        results.update(run_direction(cap,anchor,backward,quad,cfg))
        fields=['frame','time_sec','status','inliers','inlier_ratio']+[f'{n}_{dim}' for n in NAMES for dim in ('x','y')]
        diagnostics=['frame','status','reason','diagonal_px','max_shift_px','max_allowed_shift_px',
                     'deformation_px','max_allowed_deformation_px']+[f'edge_{i+1}_points' for i in range(4)]+[f'edge_{i+1}_residual_px' for i in range(4)]
        writer=cv2.VideoWriter(str(cfg.out/'phone_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():raise RuntimeError('Cannot initialize output MP4 writer')
        valid=0
        diag0=float(np.linalg.norm(quad.max(axis=0)-quad.min(axis=0)))
        try:
            with (cfg.out/'phone_corners.csv').open('w',newline='',encoding='utf-8') as f, \
                 (cfg.out/'edge_diagnostics.csv').open('w',newline='',encoding='utf-8') as g:
                wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
                dg=csv.DictWriter(g,fieldnames=diagnostics);dg.writeheader()
                for idx in range(start,end+1):
                    q,status,counts,res,shift,deform=results.get(idx,(None,'lost',[0]*4,[np.nan]*4,np.nan,np.nan))
                    row=dict(frame=idx,time_sec=round(idx/fps,5),status=status,
                             inliers=int(sum(counts)),inlier_ratio=round(float(min(counts)/max(counts)),3) if max(counts) else 0)
                    for j,n in enumerate(NAMES):
                        for dim,k in (('x',0),('y',1)):
                            row[f'{n}_{dim}']=round(float(q[j,k]),3) if q is not None else ''
                    wr.writerow(row)
                    detail=dict(frame=idx,status=status,reason='' if status in ('anchor','tracked') else status,
                                diagonal_px=round(diag0,3),max_shift_px=shift,
                                max_allowed_shift_px=round(diag0*cfg.shift_ratio,3),deformation_px=deform,
                                max_allowed_deformation_px=round(diag0*cfg.deform_ratio,3))
                    for j in range(4):
                        detail[f'edge_{j+1}_points']=counts[j]
                        detail[f'edge_{j+1}_residual_px']=res[j]
                    dg.writerow(detail)
                    img=overlay(frame_at(cap,idx),idx,q,status,counts)
                    writer.write(img)
                    valid+=int(status!='lost')
                    if cfg.show:
                        cv2.imshow('UnlockHolmes Step3 edges preview',cv2.resize(img,(960,540)))
                        if cv2.waitKey(1)&0xff in (27,ord('q')):
                            cfg.show=False
                            cv2.destroyWindow('UnlockHolmes Step3 edges preview')
        finally:
            writer.release()
            if cfg.show:cv2.destroyAllWindows()
        print(f'[DONE] Step 3 edges valid {valid}/{end-start+1} frames')
        print(' ',(cfg.out/'phone_corners.csv').resolve())
        print(' ',(cfg.out/'phone_overlay.mp4').resolve())
        print(' ',(cfg.out/'edge_diagnostics.csv').resolve())
    finally:
        cap.release()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt as e:
        print('[CANCELLED]',e)
        raise SystemExit(1)
