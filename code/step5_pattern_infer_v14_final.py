"""UnlockHolmes Step 5 V14 — calibrated geometry with conservative corner detection and quality review.

Requires an independent full-screen calibration of the experimental 3x3 grid.
Uses fixed node coordinates, bounded alignment, screen aspect, short-gap interpolation,
and hysteresis; reports tentative geometric visits, including revisits.
This is not credential verification.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IPHONE15_ASPECT = 1179 / 2556

def load_trajectory(path, smooth, max_gap, bridge_gap=2):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'frame', 'u', 'v', 'status'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected Step 4 CSV columns: frame,status,u,v')
        rows = []
        for r in reader:
            try:
                frame = int(r['frame'])
                status = str(r['status']).strip().lower()
                u = float(r['u']) if status == 'ok' else None
                v = float(r['v']) if status == 'ok' else None
                if u is not None and (not np.isfinite(u) or not np.isfinite(v) or not 0 <= u <= 1 or not 0 <= v <= 1):
                    u = v = None
                    reason = 'outside_screen_or_nonfinite'
                else:
                    reason = status if status != 'ok' else ''
            except (ValueError, TypeError):
                continue
            rows.append({'frame': frame, 'u': u, 'v': v, 'reason': reason})
    rows.sort(key=lambda r: r['frame'])
    if not rows:
        raise ValueError('Empty Step 4 trajectory')
    if len({r['frame'] for r in rows}) != len(rows):
        raise ValueError('Duplicate frame indices')
    diagnostics = []
    for r in rows:
        if r['u'] is None:
            diagnostics.append({'frame': r['frame'], 'reason': r['reason'] or 'invalid'})
    lookup = {r['frame']: r for r in rows}
    expanded = []
    for idx in range(rows[0]['frame'], rows[-1]['frame'] + 1):
        expanded.append(dict(lookup.get(idx, {'frame': idx, 'u': None, 'v': None, 'reason': 'missing_row'})))
    for r in expanded:
        if r['u'] is None and r['reason'] == 'missing_row':
            diagnostics.append({'frame': r['frame'], 'reason': 'missing_row'})
    i = 0
    bridges = []
    while i < len(expanded):
        if expanded[i]['u'] is not None:
            i += 1
            continue
        j = i
        while j < len(expanded) and expanded[j]['u'] is None:
            j += 1
        if i > 0 and j < len(expanded) and (j - i) <= bridge_gap:
            before = expanded[i - 1]
            after = expanded[j]
            for k in range(i, j):
                t = (expanded[k]['frame'] - before['frame']) / (after['frame'] - before['frame'])
                expanded[k]['u'] = before['u'] * (1 - t) + after['u'] * t
                expanded[k]['v'] = before['v'] * (1 - t) + after['v'] * t
                expanded[k]['interpolated'] = True
                bridges.append(expanded[k]['frame'])
        i = j
    groups, group = [], []
    for r in expanded:
        if r['u'] is None:
            if group:
                groups.append(group)
                group = []
        else:
            if group and r['frame'] - group[-1]['frame'] > max_gap + 1:
                groups.append(group)
                group = []
            group.append(r)
    if group:
        groups.append(group)
    runs = []
    for group in groups:
        xy = np.array([[r['u'], r['v']] for r in group], float)
        if smooth > 1:
            xy = np.array([np.median(xy[max(0, i - smooth // 2):min(len(xy), i + smooth // 2 + 1)], axis=0)
                            for i in range(len(xy))])
        runs.append((np.array([r['frame'] for r in group]), xy))
    return rows, runs, {
        'invalid_samples': sorted(diagnostics, key=lambda d: d['frame']),
        'interpolated_frames': bridges,
        'run_frame_ranges': [[int(t[0]), int(t[-1])] for t, _ in runs],
        'first_observed_frame': int(runs[0][0][0]) if runs else None,
        'last_observed_frame': int(runs[-1][0][-1]) if runs else None,
    }



def grid_from_box(box):
    u1, v1, u9, v9 = map(float, box)
    if not (0 <= u1 < u9 <= 1 and 0 <= v1 < v9 <= 1):
        raise ValueError("grid-box must be ordered: u1 v1 u9 v9 in [0,1]")
    return np.array([(u, v) for v in np.linspace(v1, v9, 3)
                     for u in np.linspace(u1, u9, 3)], dtype=float)


def validate_grid(nodes, aspect):
    nodes = np.asarray(nodes, dtype=float)
    if nodes.shape != (9, 2) or not np.all(np.isfinite(nodes)) or np.any(nodes < 0) or np.any(nodes > 1):
        raise ValueError("Expected nine finite normalized node coordinates in [0,1]")
    if not math.isfinite(aspect) or aspect <= 0:
        raise ValueError("aspect must be positive")
    a = nodes.reshape(3, 3, 2)
    if not np.all(np.diff(a[:, :, 0], axis=1) > 0) or not np.all(np.diff(a[:, :, 1], axis=0) > 0):
        raise ValueError("Click nodes row-major: 1,2,3 / 4,5,6 / 7,8,9")
    metric = nodes / np.array([1.0, aspect])
    g = metric.reshape(3, 3, 2)
    adjacent = np.concatenate([np.linalg.norm(np.diff(g, axis=0), axis=2).ravel(),
                               np.linalg.norm(np.diff(g, axis=1), axis=2).ravel()])
    if np.min(adjacent) < 1e-5:
        raise ValueError("Grid nodes must be distinct")
    spacing = float(np.median(adjacent))
    # Require reasonable regularity, but do not replace independently measured nodes.
    if max(adjacent) / min(adjacent) > 1.8:
        raise ValueError("Grid spacing is irregular; inspect click order and calibration")
    pair = np.linalg.norm(metric[:, None, :] - metric[None, :, :], axis=2)
    np.fill_diagonal(pair, np.inf)
    min_spacing = float(np.min(pair))
    if min_spacing < 0.55 * spacing:
        raise ValueError("Grid nodes overlap or calibration is malformed")
    return nodes, metric, spacing, min_spacing


def calibrate_image(path, aspect):
    """Click actual test-app grid on a portrait full-screen screenshot (once)."""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot open screenshot: {path}")
    h, w = img.shape[:2]
    if abs(w / h - aspect) > 0.035:
        raise ValueError(f"Screenshot aspect {w/h:.4f} differs from screen aspect {aspect:.4f}. "
                         "Use the full, uncropped portrait screen screenshot.")
    scale = min(1.0, 850.0 / h, 1100.0 / w)
    shown = cv2.resize(img, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    dh, dw = shown.shape[:2]
    clicks = []
    title = "Calibrate grid: click 1 to 9, Enter=save, R=reset, Backspace=undo, Q=cancel"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 9:
            clicks.append((int(x), int(y)))
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            canvas = shown.copy()
            for i, (x,y) in enumerate(clicks, 1):
                cv2.circle(canvas,(x,y),8,(0,255,0),2)
                cv2.putText(canvas,str(i),(x+9,y-8),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
            cv2.putText(canvas, f"Click node {len(clicks)+1}" if len(clicks)<9 else "Enter to save",
                        (8,23), cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
            cv2.imshow(title,canvas)
            key = cv2.waitKey(35) & 255
            if key in (13,10) and len(clicks)==9:
                return np.array([(x/max(1,dw-1), y/max(1,dh-1)) for x,y in clicks])
            if key in (8,127) and clicks:
                clicks.pop()
            if key in (ord('r'),ord('R')):
                clicks.clear()
            if key in (ord('q'),ord('Q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                raise SystemExit("Calibration cancelled; no grid saved.")
    finally:
        cv2.destroyAllWindows()


def load_grid(path, aspect_override=None):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    raw = data["nodes"]
    nodes = [raw[str(n)] for n in range(1,10)] if isinstance(raw,dict) else raw
    aspect = float(data.get("aspect", IPHONE15_ASPECT) if aspect_override is None else aspect_override)
    return (*validate_grid(nodes, aspect), aspect, data.get("source","calibration file"))


def save_grid(path, nodes, aspect, source, overwrite=False):
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use a new filename or --overwrite-grid")
    nodes, _, spacing, min_spacing = validate_grid(nodes, aspect)
    data = {"schema":"unlockholmes-grid-v1", "aspect":aspect, "source":source,
            "nodes":{str(i+1):[round(float(x),8),round(float(y),8)] for i,(x,y) in enumerate(nodes)},
            "spacing_metric":spacing,"min_spacing_metric":min_spacing}
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print("[DONE] Grid calibration:",path.resolve(),flush=True)


def densify(times, uv, step):
    """Subdivide only consecutive valid/short-bridged sections, never separate runs."""
    yield float(times[0]), uv[0].copy(), True
    for i in range(1,len(uv)):
        a,b=uv[i-1],uv[i]
        count=max(1,int(math.ceil(float(np.linalg.norm(b-a))/step)))
        for j in range(1,count+1):
            f=j/count
            yield float(times[i-1]+f*(times[i]-times[i-1])), a+f*(b-a), j==count


def _rdp_indices(points, eps):
    """Return ordered polyline corners; use actual observed coordinates only."""
    if len(points)<=2:
        return list(range(len(points)))
    keep={0,len(points)-1}
    stack=[(0,len(points)-1)]
    while stack:
        i,j=stack.pop()
        if j<=i+1:
            continue
        a,b=points[i],points[j]
        delta=b-a
        middle=points[i+1:j]
        denom=float(delta@delta)
        t=np.clip((middle-a)@delta/denom,0,1) if denom>1e-12 else np.zeros(len(middle))
        dist=np.linalg.norm(middle-(a+t[:,None]*delta),axis=1)
        k=int(np.argmax(dist))
        if dist[k]>eps:
            m=i+1+k
            keep.add(m)
            stack.extend([(i,m),(m,j)])
    idx=sorted(keep)
    return idx


def _alignment_anchors(runs, aspect, spacing, bridged_frames=()):
    """Corners + endpoints; never join different tracking runs.
    Endpoints adjacent to a long gap receive less weight than actual endpoints.
    """
    anchors=[]
    weights=[]
    metric_scale=np.array([1.,aspect])
    bridge_set=set(bridged_frames)
    for rid,(times,xy) in enumerate(runs):
        if not len(xy):
            continue
        metric=xy/metric_scale
        ids=_rdp_indices(metric,.16*spacing)
        for k,i in enumerate(ids):
            # Do not let interpolated frames drive alignment.
            if int(times[i]) in bridge_set:
                continue
            endpoint=(k==0 or k==len(ids)-1)
            whole_endpoint=(rid==0 and k==0) or (rid==len(runs)-1 and k==len(ids)-1)
            if endpoint:
                weight=1.6 if whole_endpoint else .55
            else:
                before=metric[ids[k-1]]; here=metric[i]; after=metric[ids[k+1]]
                a=here-before; b=after-here
                la,lb=float(np.linalg.norm(a)),float(np.linalg.norm(b))
                if min(la,lb)<.18*spacing:
                    continue
                angle=math.degrees(math.acos(np.clip((a@b)/(la*lb),-1,1)))
                if angle<24:
                    continue
                weight=1.0
            anchors.append(metric[i]);weights.append(weight)
    return np.asarray(anchors,dtype=float).reshape(-1,2),np.asarray(weights,dtype=float)


def _transform_runs(runs, center_uv, scale, offset_uv):
    return [(times,(xy-center_uv)*scale+center_uv+np.asarray(offset_uv))
            for times,xy in runs]


def estimate_alignment(runs, nodes, metric_nodes, aspect, spacing,
                       manual_offset=(0.,0.), max_shift_u=.10, max_shift_v=.08,
                       scale_range=.15, enabled=True, bridged_frames=()):
    """Fit a bounded per-video similarity correction to unlabeled geometric anchors.
    No ground-truth sequence or candidate database is used. Penalize corrections
    away from independently calibrated grid. If competing alignments differ,
    expose ambiguity instead of claiming a verified pattern.
    """
    center_uv=np.mean(nodes,axis=0)
    scale_uv=np.array([1.,aspect])
    center_metric=center_uv/scale_uv
    manual=np.asarray(manual_offset,dtype=float)
    anchors,weights=_alignment_anchors(runs,aspect,spacing,bridged_frames)
    identity=np.array([0.,0.,1.])
    bounds=np.array([max_shift_u,max_shift_v,scale_range],dtype=float)

    def score(params):
        params=np.atleast_2d(params).astype(float)
        if not len(anchors):
            return np.full(len(params),np.inf),np.full(len(params),np.inf)
        shift=(params[:,:2]+manual[None,:])/scale_uv
        fitted=(anchors[None,:,:]-center_metric[None,None,:])*params[:,2,None,None]+center_metric[None,None,:]+shift[:,None,:]
        distances=np.linalg.norm(fitted[:,:,None,:]-metric_nodes[None,None,:,:],axis=3)
        nearest=np.min(distances,axis=2)/spacing
        # Robust loss limits influence of individual mistracked turns.
        loss=np.where(nearest<=.55,nearest**2, 1.10*nearest-.3025)
        data=(loss*weights[None,:]).sum(axis=1)/weights.sum()
        delta=np.column_stack((params[:,:2],params[:,2]-1.))
        scaled=np.divide(delta,bounds[None,:],out=np.zeros_like(delta),where=bounds[None,:]>0)
        prior=.025*(scaled**2).sum(axis=1)
        mean=(nearest*weights[None,:]).sum(axis=1)/weights.sum()
        return data+prior,mean

    base_cost,base_error=score(identity)
    chosen=identity.copy()
    best_cost=float(base_cost[0]); best_error=float(base_error[0])
    ambiguous=False
    evaluated=0
    alt_score=None
    # Two corners alone leave scale/translation severely underdetermined.
    if enabled and len(anchors)>=3 and np.any(bounds>0):
        def span(bound,n):
            return np.linspace(-bound,bound,n) if bound>0 else np.array([0.])
        U,V,S=np.meshgrid(span(bounds[0],9),span(bounds[1],9),1+span(bounds[2],5),indexing='ij')
        coarse=np.column_stack((U.ravel(),V.ravel(),S.ravel()))
        costs,errors=score(coarse)
        best=coarse[int(np.argmin(costs))]
        step=np.array([bounds[0]/8,bounds[1]/8,bounds[2]/4])
        grids=[np.linspace(best[i]-step[i]*2,best[i]+step[i]*2,9) if step[i]>0 else [best[i]] for i in range(3)]
        ref=np.meshgrid(*grids,indexing='ij')
        refined=np.column_stack([a.ravel() for a in ref])
        refined=np.clip(refined,[-bounds[0],-bounds[1],1-bounds[2]],
                        [bounds[0],bounds[1],1+bounds[2]])
        params=np.unique(np.vstack((coarse,refined,identity)),axis=0)
        costs,errors=score(params)
        evaluated=len(params)
        ix=int(np.argmin(costs))
        # Do not modify an already well-aligned path for negligible gains.
        if float(base_cost[0])-float(costs[ix])>=.008:
            chosen=params[ix];best_cost=float(costs[ix]);best_error=float(errors[ix])
        shift_diff=(params[:,:2]-chosen[:2])/scale_uv
        scale_diff=np.abs(params[:,2]-chosen[2])*np.linalg.norm(np.ptp(metric_nodes,axis=0))/2
        distinct=(np.linalg.norm(shift_diff,axis=1)+scale_diff)>.35*spacing
        if np.any(distinct):
            alt_score=float(np.min(costs[distinct]))
            ambiguous=alt_score-best_cost<.015
    offset=manual+chosen[:2]
    corrected=_transform_runs(runs,center_uv,float(chosen[2]),offset)
    # Application is bounded; do not clip corrected points to screen edges.
    def finite(x):
        return round(float(x),6) if math.isfinite(float(x)) else None
    info={"enabled":enabled,"applied":bool(np.any(np.abs(chosen-identity)>1e-9)),
          "scale":round(float(chosen[2]),6),
          "manual_offset_uv":manual.tolist(),"automatic_offset_uv":chosen[:2].tolist(),
          "total_offset_uv":offset.tolist(),"center_uv":center_uv.tolist(),
          "anchor_count":len(anchors),"anchor_mean_distance_before_grid_units":finite(base_error[0]),
          "anchor_mean_distance_after_grid_units":finite(best_error),
          "score_before":finite(base_cost[0]),"score_after":finite(best_cost),
          "alternative_score":finite(alt_score) if alt_score is not None else None,
          "ambiguous":bool(ambiguous),"evaluated_transforms":int(evaluated),
          "bounds":{"max_shift_u":max_shift_u,"max_shift_v":max_shift_v,
                    "min_scale":1-scale_range,"max_scale":1+scale_range},
          "note":"Unlabeled geometric alignment; not a probability or verified accuracy."}
    return corrected,info

def infer_visits(runs, metric_nodes, aspect, spacing, min_spacing,
                 entry_ratio=.35, exit_ratio=.48, offset=(0.0,0.0), bridges=()):
    # Use a fraction of nearest neighbor spacing to keep node regions disjoint.
    # Metric coordinates preserve screen dimensions.
    entry = min(entry_ratio*spacing, .46*min_spacing)
    exit_radius = min(exit_ratio*spacing, .49*min_spacing)
    offset=np.asarray(offset,dtype=float)
    visits=[]
    run_paths=[]
    bridge_set=set(bridges)
    for run_idx,(times,xy) in enumerate(runs,1):
        uv=xy+offset
        metric=uv/np.array([1.,aspect])
        current=None
        active=None
        run_visits=[]
        distances_all=[]
        # Distances in multiples of grid spacing, not probabilities.
        for frame,pt,is_frame in densify(times,metric,max(.04*spacing,1e-5)):
            ds=np.linalg.norm(metric_nodes-pt,axis=1)
            nearest=int(np.argmin(ds))
            distances_all.append(float(ds[nearest]/spacing))
            if active is not None and ds[active]>exit_radius:
                active=None
                current=None
            if active is None and ds[nearest]<=entry:
                active=nearest
                if run_visits and run_visits[-1]["node"]==nearest+1:
                    # Suppress same-node jitter unless another node is visited;
                    # non-consecutive revisits remain separate.
                    current=run_visits[-1]
                else:
                    current={"run":run_idx,"node":nearest+1,"frame_enter":float(frame),
                             "frame_nearest":float(frame),"min_distance_grid_units":float(ds[nearest]/spacing),
                             "frame_exit":float(frame),"observed_frame_hits":0}
                    run_visits.append(current)
            if active is not None and current is not None:
                current["frame_exit"]=float(frame)
                dist=float(ds[active]/spacing)
                if dist<current["min_distance_grid_units"]:
                    current["frame_nearest"]=float(frame)
                    current["min_distance_grid_units"]=dist
                if is_frame and int(round(frame)) not in bridge_set:
                    current["observed_frame_hits"]+=1
        for event in run_visits:
            event["evidence"]="observed_frame" if event["observed_frame_hits"] else "segment_interpolation"
            for k in ("frame_enter","frame_nearest","frame_exit","min_distance_grid_units"):
                event[k]=round(event[k],6)
        visits.extend(run_visits)
        run_paths.append({"run":run_idx,"pattern":[v["node"] for v in run_visits],
                          "first_frame":int(times[0]),"last_frame":int(times[-1]),
                          "start_nearest_distance":round(distances_all[0],4),
                          "end_nearest_distance":round(distances_all[-1],4)})
    return visits,run_paths,entry,exit_radius


def _angle_deg(a,b):
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return math.degrees(math.acos(float(np.clip((a@b)/den,-1.,1.)))) if den>1e-12 else 0.


def _between_nodes(a,b,c):
    # Canonical 3x3 geometry: b lies strictly inside segment a--c.
    p=np.array([(a-1)%3,(a-1)//3])
    q=np.array([(b-1)%3,(b-1)//3])
    r=np.array([(c-1)%3,(c-1)//3])
    v=r-p; w=q-p
    return bool(v@v>0 and v[0]*w[1]==v[1]*w[0] and 0<w@v<v@v)


def _sample_at_arc(metric,arc,s):
    return np.array([np.interp(s,arc,metric[:,j]) for j in range(2)])


def _local_turn(metric,times,frame,spacing):
    if len(metric)<3:
        return 0.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(metric,axis=0),axis=1))]
    s=float(np.interp(frame,times,arc))
    span=.38*spacing
    if s<.10*spacing or arc[-1]-s<.10*spacing:
        return 0.
    before=_sample_at_arc(metric,arc,max(0.,s-span))
    center=_sample_at_arc(metric,arc,s)
    after=_sample_at_arc(metric,arc,min(arc[-1],s+span))
    return _angle_deg(center-before,after-center)


def _event(run,node,frame,distance,kind,angle=0.,observed=True):
    return {"run":run,"node":node,"frame_enter":round(float(frame),6),
            "frame_nearest":round(float(frame),6),"frame_exit":round(float(frame),6),
            "min_distance_grid_units":round(float(distance),6),
            "observed_frame_hits":int(observed),"evidence":kind,
            "corner_supported":kind=="turn_corner","turn_angle_deg":round(float(angle),3)}


def _collapse_adjacent(events):
    out=[]
    for e in sorted(events,key=lambda x:x['frame_nearest']):
        if out and out[-1]['node']==e['node']:
            prev=out[-1]
            prev['frame_enter']=min(prev['frame_enter'],e['frame_enter'])
            prev['frame_exit']=max(prev['frame_exit'],e['frame_exit'])
            prev['corner_supported']=prev.get('corner_supported',False) or e.get('corner_supported',False)
            prev['turn_angle_deg']=max(prev.get('turn_angle_deg',0.),e.get('turn_angle_deg',0.))
            prev['observed_frame_hits']=max(prev['observed_frame_hits'],e['observed_frame_hits'])
            if e['min_distance_grid_units']<prev['min_distance_grid_units']:
                prev['min_distance_grid_units']=e['min_distance_grid_units']
                prev['frame_nearest']=e['frame_nearest']
            if e['evidence']=='turn_corner' or prev['evidence']=='turn_corner':
                prev['evidence']='turn_corner'
        else:
            out.append(dict(e))
    return out


def _closest_in_interval(metric,times,point,t0,t1):
    """Closest point on the observed polyline, restricted to one run."""
    best=(float('inf'),None)
    for i in range(len(times)-1):
        if times[i+1]<t0 or times[i]>t1:
            continue
        dt=float(times[i+1]-times[i])
        if dt<=0:
            continue
        lo=max(0.,(t0-times[i])/dt); hi=min(1.,(t1-times[i])/dt)
        if lo>hi:
            continue
        d=metric[i+1]-metric[i]; den=float(d@d)
        f=float(np.clip((point-metric[i])@d/den,lo,hi)) if den>1e-12 else lo
        dist=float(np.linalg.norm(metric[i]+f*d-point))
        if dist<best[0]:
            best=(dist,float(times[i]+f*dt))
    return best


def refine_corner_visits(runs,metric_nodes,aspect,spacing,visits,run_paths,
                         corner_radius=.45,corner_angle=50.,middle_radius=.44,
                         bridges=()):
    """Add reliable observed corners, reject unsupported proximity-only turns,
    and recover a straight-through middle node only with same-run path evidence."""
    new_visits=[]; diagnostic={"added_corners":[],"removed_weak_turns":[],"added_middle_nodes":[]}
    bridged=set(bridges)
    for run_idx,(times,xy) in enumerate(runs,1):
        metric=xy/np.array([1.,aspect])
        ev=[dict(x,corner_supported=False,turn_angle_deg=0.) for x in visits if x['run']==run_idx]
        if len(metric)>=3:
            ids=_rdp_indices(metric,.105*spacing)
            for j in range(1,len(ids)-1):
                i=ids[j]
                if int(times[i]) in bridged: continue
                a=metric[i]-metric[ids[j-1]]
                b=metric[ids[j+1]]-metric[i]
                if min(np.linalg.norm(a),np.linalg.norm(b))<.19*spacing: continue
                angle=_angle_deg(a,b)
                if angle<corner_angle: continue
                ds=np.linalg.norm(metric_nodes-metric[i],axis=1)/spacing
                order=np.argsort(ds); n=int(order[0])+1
                if ds[order[0]]>corner_radius or ds[order[1]]-ds[order[0]]<.06:
                    continue
                t=float(times[i])
                adjacent=[x for x in ev if x['node']==n and x['frame_enter']-2<=t<=x['frame_exit']+2]
                if adjacent:
                    e=min(adjacent,key=lambda x:abs(x['frame_nearest']-t))
                    e['corner_supported']=True; e['turn_angle_deg']=round(angle,3)
                else:
                    e=_event(run_idx,n,t,ds[order[0]],'turn_corner',angle)
                    ev.append(e);diagnostic['added_corners'].append(e.copy())
        ev=_collapse_adjacent(ev)
        # Reject a weak visit if it implies a turn that the actual line never made.
        # Keep straight-through nodes and supported revisits (e.g. 7--5--3).
        changed=True
        while changed and len(ev)>=3:
            changed=False
            for j in range(1,len(ev)-1):
                a,b,c=ev[j-1],ev[j],ev[j+1]
                if _between_nodes(a['node'],b['node'],c['node']):continue
                local=_local_turn(metric,times,b['frame_nearest'],spacing)
                b['turn_angle_deg']=round(max(b['turn_angle_deg'],local),3)
                if not b['corner_supported'] and local<24 and b['min_distance_grid_units']>.19:
                    diagnostic['removed_weak_turns'].append(dict(b,local_angle_deg=round(local,3)))
                    del ev[j];ev=_collapse_adjacent(ev);changed=True;break
        # Insert only an intermediate node actually approached within the observed
        # same-run polyline between two visits; never insert across missing runs.
        merged=[]
        for j,a in enumerate(ev):
            merged.append(a)
            if j+1==len(ev):continue
            b=ev[j+1]
            for n in range(1,10):
                if not _between_nodes(a['node'],n,b['node']):continue
                d,t=_closest_in_interval(metric,times,metric_nodes[n-1],
                                          a['frame_nearest'],b['frame_nearest'])
                if t is None or not a['frame_nearest']<t<b['frame_nearest']:continue
                if d/spacing>middle_radius:continue
                e=_event(run_idx,n,t,d/spacing,'collinear_passage',observed=False)
                merged.append(e);diagnostic['added_middle_nodes'].append(e.copy())
        ev=_collapse_adjacent(merged)
        new_visits.extend(ev)
        run_paths[run_idx-1]['pattern']=[e['node'] for e in ev]
    return new_visits,run_paths,diagnostic


def quality_review(runs, visits, run_paths, alignment, aspect, spacing, entry_ratio, exit_ratio):
    """Report geometric warning signs without inventing or deleting observed visits."""
    out={"alignment_boundary_flags":[],"revisits":[],"run_endpoint_checks":[],
         "unassigned_moving_endpoints":[]}
    bounds=alignment["bounds"]
    if alignment["applied"]:
        for i,axis in enumerate(("u","v")):
            lim=bounds["max_shift_"+axis]
            if lim>0 and abs(alignment["automatic_offset_uv"][i])>=lim-1e-7:
                out["alignment_boundary_flags"].append("shift_"+axis)
        if bounds["max_scale"]-bounds["min_scale"]>1e-7:
            if abs(alignment["scale"]-bounds["min_scale"])<1e-7:
                out["alignment_boundary_flags"].append("min_scale")
            elif abs(alignment["scale"]-bounds["max_scale"])<1e-7:
                out["alignment_boundary_flags"].append("max_scale")
    for ri,((times,xy),path) in enumerate(zip(runs,run_paths),1):
        events=[e for e in visits if e["run"]==ri]
        seen=set()
        for e in events:
            if e["node"] in seen:
                out["revisits"].append({"run":ri,"node":e["node"],
                    "frame_nearest":e["frame_nearest"],"evidence":e["evidence"],
                    "corner_supported":e.get("corner_supported",False)})
            seen.add(e["node"])
        metric=xy/np.array([1.,aspect])
        for end,dist in (("start",path["start_nearest_distance"]),
                         ("end",path["end_nearest_distance"])):
            out["run_endpoint_checks"].append({"run":ri,"endpoint":end,
                "nearest_distance_grid_units":dist,
                "within_entry_radius":dist<=entry_ratio,
                "within_exit_radius":dist<=exit_ratio})
            if not events:
                continue
            boundary=(events[0]["frame_enter"] if end=="start" else events[-1]["frame_exit"])
            if end=="start":
                indices=np.where(times<=boundary)[0]
                frame_span=max(0.,boundary-float(times[0]))
            else:
                indices=np.where(times>=boundary)[0]
                frame_span=max(0.,float(times[-1])-boundary)
            points=metric[indices]
            travel=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()/spacing) if len(points)>1 else 0.
            if frame_span>=3 and travel>=.35:
                out["unassigned_moving_endpoints"].append({"run":ri,"endpoint":end,
                    "frame_span":round(frame_span,3),
                    "travel_grid_units":round(travel,4),
                    "nearest_distance_grid_units":dist})
    return out


def gap_connections(run_paths):
    """Visual hypothesis only: no actual trajectory samples bridge this gap."""
    nonempty=[p for p in run_paths if p['pattern']]
    out=[]
    for a,b in zip(nonempty,nonempty[1:]):
        if a['run']==b['run']:continue
        out.append({"from_node":a['pattern'][-1],"to_node":b['pattern'][0],
                    "from_run":a['run'],"to_run":b['run'],
                    "from_frame":a['last_frame'],"to_frame":b['first_frame'],
                    "evidence":"unobserved_gap_connection"})
    return out


def _draw_gap_links(ax,nodes,run_paths,shrink):
    from matplotlib.lines import Line2D
    links=gap_connections(run_paths)
    for x in links:
        a,b=x['from_node'],x['to_node']
        if a!=b:
            ax.annotate('',xy=nodes[b-1],xytext=nodes[a-1],
                arrowprops=dict(arrowstyle='->',color='#a149aa',lw=2.2,
                                linestyle='--',shrinkA=shrink,shrinkB=shrink),zorder=3)
    if links:
        return Line2D([0],[0],color='#a149aa',ls='--',lw=2,label='Gap link (unobserved)')
    return None

def _draw_sequence(ax, nodes, sequences, *, color, alpha=1., width=2.0, shrink=12):
    for seq in sequences:
        for a,b in zip(seq,seq[1:]):
            if a!=b:
                ax.annotate("",xy=nodes[b-1],xytext=nodes[a-1],
                            arrowprops=dict(arrowstyle="->",color=color,lw=width,
                                            alpha=alpha,shrinkA=shrink,shrinkB=shrink),
                            zorder=3)


def plot_overlay(path, runs, corrected_runs, nodes, run_paths, aspect, status, alignment):
    fig,ax=plt.subplots(figsize=(6,9))
    for i,(_,xy) in enumerate(runs):
        ax.plot(xy[:,0],xy[:,1],color="#2478b5",lw=1.7,
                label="Tracked fingertip" if i==0 else None,zorder=2)
        adj=corrected_runs[i][1]
        if not np.allclose(adj,xy):
            ax.plot(adj[:,0],adj[:,1],color="#27814c",lw=1.6,ls="--",
                    label="Aligned fingertip" if i==0 else None,zorder=2)
    _draw_sequence(ax,nodes,[p["pattern"] for p in run_paths],color="#e48b26",
                   alpha=.9,width=1.5,shrink=7)
    gap_handle=_draw_gap_links(ax,nodes,run_paths,7)
    ax.scatter(nodes[:,0],nodes[:,1],s=150,c="#e4e9ee",edgecolors="#496878",zorder=4)
    for i,(x,y) in enumerate(nodes,1):
        ax.text(x,y,str(i),ha="center",va="center",fontsize=9,zorder=5)
    if runs:
        a,b=runs[0][1][0],runs[-1][1][-1]
        ax.scatter(*a,color="green",s=55,label="First",zorder=6)
        ax.scatter(*b,color="red",marker="x",s=55,label="Last",zorder=6)
    ax.set(xlim=(-.06,1.06),ylim=(1.06,-.06),xlabel="Screen u",ylabel="Screen v",
           title=f"Calibrated grid | {status}\nscale={alignment['scale']:.3f}; shift={alignment['total_offset_uv'][0]:+.3f},{alignment['total_offset_uv'][1]:+.3f}")
    ax.set_aspect(1./aspect)
    ax.grid(alpha=.15)
    if runs:
        handles,labels=ax.get_legend_handles_labels()
        if gap_handle is not None: handles.append(gap_handle); labels.append(gap_handle.get_label())
        ax.legend(handles,labels,fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=145);plt.close(fig)


def plot_pattern(path, run_paths, status):
    fig,ax=plt.subplots(figsize=(6,6))
    nodes=np.array([(c,r) for r in range(3) for c in range(3)],float)
    _draw_sequence(ax,nodes,[p["pattern"] for p in run_paths],color="#1f68a6",width=3,shrink=24)
    gap_handle=_draw_gap_links(ax,nodes,run_paths,24)
    if gap_handle is not None: ax.legend(handles=[gap_handle],loc="lower center",fontsize=8)
    ax.scatter(nodes[:,0],nodes[:,1],s=1000,c="#e5edf5",edgecolors="#8195aa",zorder=4)
    for i,(x,y) in enumerate(nodes,1):
        ax.text(x,y,str(i),ha="center",va="center",fontsize=16,zorder=5)
    valid=[p["pattern"] for p in run_paths if p["pattern"]]
    if valid:
        ax.scatter(*nodes[valid[0][0]-1],s=1450,facecolors="none",edgecolors="green",lw=3,zorder=6)
        ax.scatter(*nodes[valid[-1][-1]-1],s=1450,facecolors="none",edgecolors="red",lw=3,zorder=6)
    txt=" | ".join("-".join(map(str,p["pattern"])) or "?" for p in run_paths)
    ax.set(xlim=(-.6,2.6),ylim=(2.6,-.6),title=f"{status}\n{txt}")
    ax.set_aspect("equal");ax.axis("off")
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Step 4 screen_trajectory.csv")
    p.add_argument("--out",type=Path,help="Output directory")
    p.add_argument("--grid-json",type=Path,required=True,help="Independent grid calibration JSON")
    p.add_argument("--calibrate-image",type=Path,help="Full-screen portrait screenshot; click nodes 1..9")
    p.add_argument("--grid-box",type=float,nargs=4,metavar=("U1","V1","U9","V9"),
                   help="Create calibration manually from confirmed normalized corner-node coordinates")
    p.add_argument("--overwrite-grid",action="store_true")
    p.add_argument("--aspect",type=float,default=None,help="Screen width divided by height; uses grid value")
    p.add_argument("--smooth",type=int,default=3)
    p.add_argument("--max-gap",type=int,default=2)
    p.add_argument("--bridge-gap",type=int,default=2)
    p.add_argument("--entry-radius",type=float,default=.35,help="Node entry radius, fraction of grid spacing")
    p.add_argument("--exit-radius",type=float,default=.49,help="Node exit radius, fraction of grid spacing")
    p.add_argument("--offset-u",type=float,default=0.,help="Independently calibrated fingertip x offset")
    p.add_argument("--offset-v",type=float,default=0.,help="Independently calibrated fingertip y offset")
    p.add_argument("--min-valid-ratio",type=float,default=.85)
    p.add_argument("--no-auto-align",action="store_true",help="Disable automatic bounded correction")
    p.add_argument("--max-shift-u",type=float,default=.10,help="Max automatic horizontal correction in normalized screen units")
    p.add_argument("--max-shift-v",type=float,default=.08,help="Max automatic vertical correction in normalized screen units")
    p.add_argument("--scale-range",type=float,default=.15,help="Max relative uniform scale deviation from 1.0")
    p.add_argument("--corner-radius",type=float,default=.45,help="Max corner-to-node distance in grid-spacing units")
    p.add_argument("--corner-angle",type=float,default=50.,help="Minimum observed direction change in degrees")
    p.add_argument("--middle-radius",type=float,default=.44,help="Maximum same-run path distance to a collinear middle node")
    a=p.parse_args()
    if a.calibrate_image or a.grid_box is not None:
        if a.calibrate_image and a.grid_box is not None:
            p.error("choose --calibrate-image OR --grid-box")
        if a.input or a.out:
            p.error("calibration is a separate operation; omit --input and --out")
        aspect=IPHONE15_ASPECT if a.aspect is None else a.aspect
        nodes=calibrate_image(a.calibrate_image,aspect) if a.calibrate_image else grid_from_box(a.grid_box)
        source=str(a.calibrate_image) if a.calibrate_image else "manual grid-box"
        save_grid(a.grid_json,nodes,aspect,source,a.overwrite_grid)
        return
    if not a.input or not a.out:
        p.error("--input and --out are required for inference")
    if not (0<a.entry_radius<a.exit_radius<.5):
        p.error("require 0 < entry-radius < exit-radius < .5")
    if a.smooth<1 or a.smooth%2==0 or min(a.max_gap,a.bridge_gap)<0:
        p.error("smooth must be positive odd; gap lengths nonnegative")
    if not 0<=a.min_valid_ratio<=1 or not all(math.isfinite(x) for x in (a.offset_u,a.offset_v)):
        p.error("invalid quality/offset settings")
    if not (0<=a.max_shift_u<=.20 and 0<=a.max_shift_v<=.20 and 0<=a.scale_range<=.30):
        p.error("max shifts must be within [0,.20], scale-range within [0,.30]")
    if not (.30<=a.corner_radius<=.70 and 15<=a.corner_angle<=90 and .25<=a.middle_radius<=.50):
        p.error("invalid corner or middle-node settings")
    nodes,metric,spacing,min_spacing,aspect,source=load_grid(a.grid_json,a.aspect)
    # Existing Step 4 CSV format is unchanged.
    rows,runs,gaps=load_trajectory(a.input,a.smooth,a.max_gap,a.bridge_gap)
    total_frames=rows[-1]["frame"]-rows[0]["frame"]+1
    ratio=sum(r["u"] is not None for r in rows)/total_frames
    offset=(a.offset_u,a.offset_v)
    corrected_runs,alignment=estimate_alignment(runs,nodes,metric,aspect,spacing,offset,
                              a.max_shift_u,a.max_shift_v,a.scale_range,not a.no_auto_align,
                              gaps["interpolated_frames"])
    visits,run_paths,entry,exit_radius=infer_visits(corrected_runs,metric,aspect,spacing,min_spacing,
                                                    a.entry_radius,a.exit_radius,(0.,0.),gaps["interpolated_frames"])
    visits,run_paths,corner_diagnostics=refine_corner_visits(corrected_runs,metric,aspect,spacing,visits,
        run_paths,a.corner_radius,a.corner_angle,a.middle_radius,gaps["interpolated_frames"])
    gap_links=gap_connections(run_paths)
    seq=[v["node"] for v in visits]
    quality=quality_review(corrected_runs,visits,run_paths,alignment,aspect,spacing,
                           entry/spacing,exit_radius/spacing)
    warnings=[]
    if quality["alignment_boundary_flags"]:
        warnings.append("Alignment reached a configured bound; inspect the original trajectory.")
    if quality["revisits"]:
        warnings.append("Nonconsecutive revisits retained as observed; inspect trajectory if unexpected.")
    if quality["unassigned_moving_endpoints"]:
        warnings.append("Moving unassigned endpoint segment; inspect contact timing and coordinate quality.")
    if alignment["ambiguous"]:
        warnings.append("Multiple geometrically plausible alignments; review calibrated grid and path.")
    if alignment["anchor_count"]<3:
        warnings.append("Fewer than three alignment anchors; automatic correction not applied.")
    if alignment["anchor_mean_distance_after_grid_units"] is not None and alignment["anchor_mean_distance_after_grid_units"]>.45:
        warnings.append("Large residual alignment error; review upstream tracking.")
    if len(runs)>1:
        warnings.append("Long tracking gap: dashed links are unobserved hypotheses; complete order is unverified.")
    if ratio<a.min_valid_ratio:
        warnings.append("Original valid-frame ratio is below configured threshold.")
    if len(seq)<4:
        warnings.append("Fewer than four node visits: insufficient evidence for a complete sequence.")
    if any(v["evidence"]=="segment_interpolation" for v in visits):
        warnings.append("One or more visits supported by interpolation only.")
    if any(x["start_nearest_distance"]>a.exit_radius or x["end_nearest_distance"]>a.exit_radius for x in run_paths):
        warnings.append("One or more run endpoints are outside the node exit radius.")
    if gaps["interpolated_frames"]:
        warnings.append("Short tracking gaps interpolated; not ground truth.")
    if corner_diagnostics["added_corners"]:
        warnings.append("Some node visits are inferred from observed direction changes outside the normal entry radius.")
    if corner_diagnostics["added_middle_nodes"]:
        warnings.append("Some intermediate nodes are inferred from a same-run observed passage.")
    if len(seq)<4:
        status="insufficient_evidence"
    elif quality["unassigned_moving_endpoints"] or alignment["ambiguous"] or alignment["anchor_count"]<3 or (alignment["anchor_mean_distance_after_grid_units"] is not None and alignment["anchor_mean_distance_after_grid_units"]>.45) or len(runs)>1 or ratio<a.min_valid_ratio or any(v["evidence"]=="segment_interpolation" for v in visits) or any(x["start_nearest_distance"]>a.exit_radius or x["end_nearest_distance"]>a.exit_radius for x in run_paths):
        status="partial_evidence"
    else:
        status="candidate"
    result={"status":status,"method":"calibrated_corner_aware_visits_v14", "version":"V14",
            "pattern":seq,"pattern_text":"-".join(map(str,seq)),
            "pattern_by_run":[r["pattern"] for r in run_paths],
            "pattern_is_flattened_for_compatibility_only":len(runs)>1,
            "node_visits":visits,"runs":run_paths,"alignment":alignment,
            "corner_diagnostics":corner_diagnostics,"gap_links":gap_links,
            "quality_diagnostics":quality,
            "frames_total":total_frames,"frames_valid_original":sum(r["u"] is not None for r in rows),
            "valid_ratio":round(ratio,6),"gap_diagnostics":gaps,
            "calibration":{"path":str(a.grid_json),"source":source,"aspect":aspect,
                           "nodes_uv":nodes.tolist(),"spacing_metric":spacing},
            "settings":{"smooth":a.smooth,"max_gap":a.max_gap,"bridge_gap":a.bridge_gap,
                        "entry_radius_ratio":a.entry_radius,"exit_radius_ratio":a.exit_radius,
                        "entry_radius_metric":entry,"exit_radius_metric":exit_radius,
                        "offset_uv":list(offset),"min_valid_ratio":a.min_valid_ratio, "corner_radius":a.corner_radius,"corner_angle":a.corner_angle,"middle_radius":a.middle_radius},
            "warnings":warnings+["Geometric node visits are tentative; validate against controlled ground truth."]}
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"node_visits.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["run","node","frame_enter","frame_nearest","frame_exit","min_distance_grid_units","observed_frame_hits","evidence","corner_supported","turn_angle_deg"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(visits)
    plot_overlay(a.out/"grid_overlay.png",runs,corrected_runs,nodes,run_paths,aspect,status,alignment)
    plot_pattern(a.out/"pattern_graph.png",run_paths,status)
    (a.out/"quality_diagnostics.json").write_text(json.dumps(quality,indent=2),encoding="utf-8")
    (a.out/"gap_diagnostics.json").write_text(json.dumps(gaps,indent=2),encoding="utf-8")
    (a.out/"final_prediction.txt").write_text("Tentative geometric visits: "+result["pattern_text"]+
          "\nStatus: "+status+"\nNot verified ground truth.\n",encoding="utf-8")
    # Write completion marker last so batch processing can resume safely.
    (a.out/"pattern_result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("[DONE] Step 5 V14 |",status,"|",len(visits),"visits |",len(runs),"runs")
    print("Tentative sequence:",result["pattern_text"] or "(none)")
    print("Results:",a.out.resolve())
    for w in result["warnings"]:
        print("[NOTE]",w)


if __name__=="__main__":
    main()
