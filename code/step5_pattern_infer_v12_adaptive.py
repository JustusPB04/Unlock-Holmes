"""UnlockHolmes Step 5 V12 — calibrated grid with bounded per-video alignment.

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
        ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=145);plt.close(fig)


def plot_pattern(path, run_paths, status):
    fig,ax=plt.subplots(figsize=(6,6))
    nodes=np.array([(c,r) for r in range(3) for c in range(3)],float)
    _draw_sequence(ax,nodes,[p["pattern"] for p in run_paths],color="#1f68a6",width=3,shrink=24)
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
    seq=[v["node"] for v in visits]
    warnings=[]
    if alignment["ambiguous"]:
        warnings.append("Multiple geometrically plausible alignments; review calibrated grid and path.")
    if alignment["anchor_count"]<3:
        warnings.append("Fewer than three alignment anchors; automatic correction not applied.")
    if alignment["anchor_mean_distance_after_grid_units"] is not None and alignment["anchor_mean_distance_after_grid_units"]>.45:
        warnings.append("Large residual alignment error; review upstream tracking.")
    if len(runs)>1:
        warnings.append("Long tracking gap: per-run sequences are not joined; complete order is unverified.")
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
    if len(seq)<4:
        status="insufficient_evidence"
    elif alignment["ambiguous"] or alignment["anchor_count"]<3 or (alignment["anchor_mean_distance_after_grid_units"] is not None and alignment["anchor_mean_distance_after_grid_units"]>.45) or len(runs)>1 or ratio<a.min_valid_ratio or any(v["evidence"]=="segment_interpolation" for v in visits) or any(x["start_nearest_distance"]>a.exit_radius or x["end_nearest_distance"]>a.exit_radius for x in run_paths):
        status="partial_evidence"
    else:
        status="candidate"
    result={"status":status,"method":"calibrated_bounded_alignment_time_ordered_visits",
            "pattern":seq,"pattern_text":"-".join(map(str,seq)),
            "pattern_by_run":[r["pattern"] for r in run_paths],
            "pattern_is_flattened_for_compatibility_only":len(runs)>1,
            "node_visits":visits,"runs":run_paths,"alignment":alignment,
            "frames_total":total_frames,"frames_valid_original":sum(r["u"] is not None for r in rows),
            "valid_ratio":round(ratio,6),"gap_diagnostics":gaps,
            "calibration":{"path":str(a.grid_json),"source":source,"aspect":aspect,
                           "nodes_uv":nodes.tolist(),"spacing_metric":spacing},
            "settings":{"smooth":a.smooth,"max_gap":a.max_gap,"bridge_gap":a.bridge_gap,
                        "entry_radius_ratio":a.entry_radius,"exit_radius_ratio":a.exit_radius,
                        "entry_radius_metric":entry,"exit_radius_metric":exit_radius,
                        "offset_uv":list(offset),"min_valid_ratio":a.min_valid_ratio},
            "warnings":warnings+["Geometric node visits are tentative; validate against controlled ground truth."]}
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"node_visits.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["run","node","frame_enter","frame_nearest","frame_exit","min_distance_grid_units","observed_frame_hits","evidence"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(visits)
    plot_overlay(a.out/"grid_overlay.png",runs,corrected_runs,nodes,run_paths,aspect,status,alignment)
    plot_pattern(a.out/"pattern_graph.png",run_paths,status)
    (a.out/"gap_diagnostics.json").write_text(json.dumps(gaps,indent=2),encoding="utf-8")
    (a.out/"final_prediction.txt").write_text("Tentative geometric visits: "+result["pattern_text"]+
          "\nStatus: "+status+"\nNot verified ground truth.\n",encoding="utf-8")
    # Write completion marker last so batch processing can resume safely.
    (a.out/"pattern_result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("[DONE] Step 5 V12 |",status,"|",len(visits),"visits |",len(runs),"runs")
    print("Tentative sequence:",result["pattern_text"] or "(none)")
    print("Results:",a.out.resolve())
    for w in result["warnings"]:
        print("[NOTE]",w)


if __name__=="__main__":
    main()
