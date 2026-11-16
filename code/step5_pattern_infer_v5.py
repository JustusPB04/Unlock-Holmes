"""UnlockHolmes Step 5 v5: diagnostic comparison of axis-aligned vs rotated grids.

Adapted from UnlockHolmes_Refactored's grid_matching.py and pattern_prediction.py.
Input is the *current* Step 4 screen_trajectory.csv (frame,status,u,v).
Only geometric heuristics are used; outputs are not verified unlock credentials.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

@dataclass
class Hypothesis:
    start_node: int
    cx: float
    cy: float
    sx: float
    sy: float
    visits: list[int]
    sequence: list[int]
    inserted: list[int]
    score: float
    path_cost: float
    prior_cost: float
    border_cost: float
    node_cost: float
    rotation_deg: float = 0.0

def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input', type=Path, required=True, help='Step 4 screen_trajectory.csv')
    p.add_argument('--out', type=Path, default=Path('results/step5'))
    p.add_argument('--grid-center-x', type=float, default=.5)
    p.add_argument('--grid-center-y', type=float, default=.60)
    p.add_argument('--spacing-x', type=float, default=.27, help='Distance between adjacent grid nodes in screen u')
    p.add_argument('--spacing-y', type=float, default=.25, help='Distance between adjacent grid nodes in screen v')
    p.add_argument('--hit-radius', type=float, default=.32, help='Tolerance in grid spacing units')
    p.add_argument('--smooth', type=int, default=3, help='Odd median filter window, 1 disables')
    p.add_argument('--max-gap', type=int, default=2, help='Number of missing frames allowed inside a continuous run')
    p.add_argument('--calibration', type=Path, default=None, help='JSON center_x,center_y,spacing_x,spacing_y; disables grid search')
    p.add_argument('--ground-truth', default=None, help='Optional pattern of your own video, e.g. 1-2-5-8')
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--spacing-factors', default='0.55,0.75,0.95,1.15,1.35',
                   help='Independent X and Y spacing multipliers, comma-separated')
    p.add_argument('--offset-factors', default='-0.35,0,0.35',
                   help='Offsets relative to the candidate grid spacing in both directions')
    p.add_argument('--endpoint-weight', type=float, default=0.6,
                   help='Weight for last trajectory point vs nearest ending node')
    p.add_argument('--start-weight', type=float, default=1.5, help='Penalty for distance between the first trace point and first inferred pattern node')
    p.add_argument('--start-direction-weight', type=float, default=0.75, help='Penalty for disagreement between first observed motion and first inferred pattern edge')
    p.add_argument('--bridge-gap', type=int, default=2, help='Interpolate up to this many consecutive missing samples solely for trajectory inference')
    p.add_argument('--rotation-angles', default='-12,-6,0,6,12',
                   help='Diagnostic grid angles in degrees; zero is always included')
    p.add_argument('--prior-weight', type=float, default=0.12,
                   help='Soft penalty for deviating from initial grid-center/spacing prior')
    return p.parse_args()

def load_trajectory(path, smooth, max_gap, bridge_gap=2):
    """Keep original CSV frame positions; short missing intervals interpolated only if bounded.

    Distinguish missing / outside / invalid statuses in diagnostics. Large gaps
    remain split. Do not silently connect unknown large motions.
    """
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'frame','u','v','status'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected Step 4 CSV columns: frame,status,u,v')
        rows=[]
        for r in reader:
            try:
                frame=int(r['frame'])
                status=str(r['status']).strip().lower()
                u=float(r['u']) if status=='ok' else None
                v=float(r['v']) if status=='ok' else None
                if u is not None and (not np.isfinite(u) or not np.isfinite(v) or not 0<=u<=1 or not 0<=v<=1):
                    u=v=None
                    reason='outside_screen_or_nonfinite'
                else:
                    reason=status if status!='ok' else ''
            except (ValueError, TypeError):
                continue
            rows.append({'frame':frame,'u':u,'v':v,'reason':reason})
    rows.sort(key=lambda r:r['frame'])
    if not rows:raise ValueError('Empty Step 4 trajectory')
    if len({r['frame'] for r in rows})!=len(rows):raise ValueError('Duplicate frame indices')
    diagnostics=[]
    for r in rows:
        if r['u'] is None:diagnostics.append({'frame':r['frame'],'reason':r['reason'] or 'invalid'})
    # Generate temporary integer timeline for gap bridging; never modify input CSV.
    lookup={r['frame']:r for r in rows}
    expanded=[]
    for idx in range(rows[0]['frame'],rows[-1]['frame']+1):
        expanded.append(dict(lookup.get(idx,{'frame':idx,'u':None,'v':None,'reason':'missing_row'})))
    for i,r in enumerate(expanded):
        if r['u'] is None and r['reason']=='missing_row':diagnostics.append({'frame':r['frame'],'reason':'missing_row'})
    i=0
    bridges=[]
    while i<len(expanded):
        if expanded[i]['u'] is not None:
            i+=1;continue
        j=i
        while j<len(expanded) and expanded[j]['u'] is None:j+=1
        if i>0 and j<len(expanded) and (j-i)<=bridge_gap:
            before=expanded[i-1]; after=expanded[j]
            for k in range(i,j):
                t=(expanded[k]['frame']-before['frame'])/(after['frame']-before['frame'])
                expanded[k]['u']=before['u']*(1-t)+after['u']*t
                expanded[k]['v']=before['v']*(1-t)+after['v']*t
                expanded[k]['interpolated']=True
                bridges.append(expanded[k]['frame'])
        i=j
    groups=[];group=[]
    for r in expanded:
        if r['u'] is None:
            if group:groups.append(group);group=[]
        else:
            if group and r['frame']-group[-1]['frame']>max_gap+1:
                groups.append(group);group=[]
            group.append(r)
    if group:groups.append(group)
    runs=[]
    for group in groups:
        xy=np.array([[r['u'],r['v']] for r in group],float)
        if smooth>1:
            xy=np.array([np.median(xy[max(0,i-smooth//2):min(len(xy),i+smooth//2+1)],axis=0) for i in range(len(xy))])
        runs.append((np.array([r['frame'] for r in group]),xy))
    if not runs:raise ValueError('No valid inside-screen coordinates; inspect Step 4 before running Step 5')
    return rows, runs, {'invalid_samples':sorted(diagnostics,key=lambda d:d['frame']),
                        'interpolated_frames':bridges,
                        'run_frame_ranges':[[int(t[0]),int(t[-1])] for t,_ in runs],
                        'first_observed_frame':int(runs[0][0][0]),
                        'last_observed_frame':int(runs[-1][0][-1])}

def grid_centers(h):
    return np.array([[h.cx+(c-1)*h.sx,h.cy+(r-1)*h.sy] for r in range(3) for c in range(3)])

def rotate_points(xy, angle_deg, center=(.5, .5)):
    """Rotate normalized 2D coordinates counterclockwise in numerical u,v axes."""
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c,-s],[s,c]], dtype=float)
    return (np.asarray(xy, dtype=float) - center) @ rot.T + center


def rotate_runs(runs, angle_deg):
    return [(times, rotate_points(xy, angle_deg)) for times,xy in runs]


def display_centers(h):
    """Map centers from grid-aligned coordinates back to original screen coordinates."""
    centers = grid_centers(h)
    return rotate_points(centers, h.rotation_deg) if h.rotation_deg else centers


def nearest_segment_events(runs,cx,cy,sx,sy,radius):
    """Closest approach to each grid point, using only within-run line segments."""
    best={i:(float('inf'),float('inf')) for i in range(1,10)}
    nodes=np.array([(i%3,i//3) for i in range(9)],float)
    for times,xy in runs:
        norm=(xy-np.array([cx-sx,cy-sy]))/np.array([sx,sy])
        if len(norm)==1:segments=[(norm[0],norm[0],float(times[0]),float(times[0]))]
        else:segments=[(norm[i],norm[i+1],float(times[i]),float(times[i+1])) for i in range(len(norm)-1)]
        for a,b,t1,t2 in segments:
            d=b-a;den=float(np.dot(d,d))
            f=np.clip(((nodes-a)@d)/den,0,1) if den>1e-12 else np.zeros(9)
            closest=a+f[:,None]*d
            distances=np.linalg.norm(nodes-closest,axis=1)
            for j,dist in enumerate(distances,1):
                t=t1+float(f[j-1])*(t2-t1)
                if float(dist)<best[j][0]:best[j]=(float(dist),t)
    events=sorted((t,node,d) for node,(d,t) in best.items() if d<=radius)
    return events

def intermediates(a,b):
    ra,ca=divmod(a-1,3); rb,cb=divmod(b-1,3)
    dr,dc=rb-ra,cb-ca; steps=math.gcd(abs(dr),abs(dc))
    return [(ra+k*dr//steps)*3+(ca+k*dc//steps)+1 for k in range(1,steps)] if steps>1 else []

def android_path(visits):
    sequence=[];inserted=[]
    for n in visits:
        if n in sequence:continue
        if sequence:
            for middle in intermediates(sequence[-1],n):
                if middle not in sequence:
                    sequence.append(middle);inserted.append(middle)
        if n not in sequence:sequence.append(n)
    return sequence, inserted

def path_cost(runs, h, seq):
    if not seq:return 4.0
    coords=np.array([((n-1)%3,(n-1)//3) for n in seq],float)
    distances=[]
    for _,xy in runs:
        norm=(xy-np.array([h.cx-h.sx,h.cy-h.sy]))/np.array([h.sx,h.sy])
        for p in norm:
            if len(coords)==1:distances.append(float(np.linalg.norm(p-coords[0])));continue
            local=[]
            for a,b in zip(coords,coords[1:]):
                d=b-a;den=float(d@d)
                f=float(np.clip((p-a)@d/den,0,1)) if den>1e-12 else 0
                local.append(float(np.linalg.norm(p-(a+f*d))))
            distances.append(min(local))
    return float(np.mean(np.clip(distances,0,4))) if distances else 4.0

def score_candidate(runs,cx,cy,sx,sy,start,prior,hit_radius,endpoint_weight=.6,prior_weight=.12,start_weight=1.5,start_direction_weight=.75):
    events=nearest_segment_events(runs,cx,cy,sx,sy,hit_radius)
    visits=[n for _,n,_ in events]
    seq,inserted=android_path(visits)
    node_cost=float(np.mean([d for _,_,d in events])) if events else 2.0
    pc=((cx-prior[0])/.18)**2+((cy-prior[1])/.20)**2+((sx-prior[2])/.08)**2+((sy-prior[3])/.08)**2
    h=Hypothesis(start,cx,cy,sx,sy,visits,seq,inserted,0,0,float(pc),0,node_cost)
    centers=grid_centers(h)
    outside=np.maximum(0,.025-centers)+np.maximum(0,centers-.975)
    h.border_cost=float(outside.sum())*30
    h.path_cost=path_cost(runs,h,seq)
    # Heuristic adapted from the earlier project. Not a probability.
    h.score=prior_weight*h.prior_cost+h.border_cost+1.4*h.path_cost+.6*h.node_cost+max(0,4-len(seq))*.8
    # Discourage start assumptions contradicted by the first available sample.
    start_xy=runs[0][1][0]
    start_center=centers[start-1]
    h.score+=.5*float(np.linalg.norm((start_xy-start_center)/[sx,sy]))
    # Cropped clips are expected to begin on a pattern node. A candidate's
    # FIRST inferred node must also fit this beginning of the trace.
    if seq:
        first_center=centers[seq[0]-1]
        h.score+=start_weight*float(np.linalg.norm((start_xy-first_center)/[sx,sy]))
        # Temporal direction is informative only when a reliable initial motion exists.
        if len(seq)>1:
            trace=runs[0][1]
            if len(trace)>3:
                n=min(6,len(trace)-1)
                motion=(trace[n]-trace[0])/[sx,sy]
                edge=(centers[seq[1]-1]-centers[seq[0]-1])/[sx,sy]
                mn=float(np.linalg.norm(motion));en=float(np.linalg.norm(edge))
                if mn>.12 and en>0:
                    cosine=float(np.clip((motion@edge)/(mn*en),-1,1))
                    h.score+=start_direction_weight*(1-cosine)
    else:
        h.score+=start_weight*3
    # A tightly cropped gesture should end near some node. No ground-truth node is assumed.
    last_xy=runs[-1][1][-1]
    if seq:
        final_center=centers[seq[-1]-1]
        h.score+=endpoint_weight*float(np.linalg.norm((last_xy-final_center)/[sx,sy]))
    else:
        h.score+=endpoint_weight*float(np.min(np.linalg.norm((centers-last_xy)/[sx,sy],axis=1)))
    return h

def _parse_floats(raw):
    vals=[float(x.strip()) for x in raw.split(',') if x.strip()]
    if not vals or not all(math.isfinite(v) for v in vals):
        raise ValueError('Invalid list of numeric search factors')
    return vals


def hypotheses(runs,prior,calibrated,hit_radius,spacing_factors,offset_factors,endpoint_weight,prior_weight,start_weight,start_direction_weight):
    cx0,cy0,sx0,sy0=prior
    def evaluate(cx,cy,sx,sy,start):
        return score_candidate(runs,cx,cy,sx,sy,start,prior,hit_radius,endpoint_weight,prior_weight,start_weight,start_direction_weight)
    if calibrated:
        first=runs[0][1][0]
        d=np.linalg.norm((first-grid_centers(Hypothesis(0,*prior,[],[],[],0,0,0,0,0)))/[sx0,sy0],axis=1)
        return [evaluate(*prior,int(np.argmin(d))+1)]
    out=[]
    first=runs[0][1][0]
    for fx in spacing_factors:
        sx=sx0*fx
        for fy in spacing_factors:
            sy=sy0*fy
            # Reject grid scales that cannot lie approximately within the screen.
            if sx>0.55 or sy>0.55 or sx<.025 or sy<.025:
                continue
            for start in range(1,10):
                r,c=divmod(start-1,3)
                base_x=float(first[0]-(c-1)*sx)
                base_y=float(first[1]-(r-1)*sy)
                for dx in offset_factors:
                    for dy in offset_factors:
                        out.append(evaluate(base_x+dx*sx,base_y+dy*sy,sx,sy,start))
    return sorted(out,key=lambda h:h.score)

def seq_from(s):
    try:seq=[int(x) for x in s.replace('→','-').replace(',','-').replace(' ','').split('-') if x]
    except ValueError as e:raise ValueError('Use --ground-truth 1-2-5-8') from e
    if len(seq)<4 or len(seq)>9 or len(set(seq))!=len(seq) or any(n<1 or n>9 for n in seq):
        raise ValueError('Ground truth must have 4..9 unique digits from 1 to 9')
    return seq

def edit_distance(a,b):
    dp=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]+[0]*len(b)
        for j,y in enumerate(b,1):nxt[j]=min(nxt[j-1]+1,dp[j]+1,dp[j-1]+(x!=y))
        dp=nxt
    return dp[-1]

def eval_pattern(pred,truth):
    a,b=set(pred),set(truth)
    pa=len(a&b)/len(a) if a else 0; ra=len(a&b)/len(b)
    ea=set(zip(pred,pred[1:]));eb=set(zip(truth,truth[1:]))
    pe=len(ea&eb)/len(ea) if ea else 0;re=len(ea&eb)/len(eb) if eb else 0
    return {'ground_truth':truth,'prediction':pred,'exact_match':pred==truth,'start_match':bool(pred) and pred[0]==truth[0],
            'edit_distance':edit_distance(pred,truth),'point_f1':2*pa*ra/(pa+ra) if pa+ra else 0,
            'edge_f1':2*pe*re/(pe+re) if pe+re else 0}

def plot_overlay(out,runs,h,title):
    fig,ax=plt.subplots(figsize=(6,8))
    for i,(_,xy) in enumerate(runs):
        ax.plot(xy[:,0],xy[:,1],color='#2676b5',lw=1.8,label='Tracked path' if i==0 else None)
    nodes=display_centers(h)
    ax.scatter(nodes[:,0],nodes[:,1],s=180,c='#d9e9e4',edgecolors='#42665d',zorder=4)
    for i,(x,y) in enumerate(nodes,1):ax.text(x,y,str(i),ha='center',va='center',fontsize=9,zorder=5)
    a,b=runs[0][1][0],runs[-1][1][-1]
    ax.scatter([a[0]],[a[1]],s=75,color='green',zorder=6,label='First')
    ax.scatter([b[0]],[b[1]],s=75,marker='x',color='red',zorder=6,label='Last')
    ax.set(xlim=(-.13,1.13),ylim=(1.13,-.13),xlabel='Screen u',ylabel='Screen v',title=title)
    ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out,dpi=165);plt.close(fig)

def plot_nine(out,runs,hyps):
    picked={}
    for h in hyps:picked.setdefault(h.start_node,h)
    fig,axs=plt.subplots(3,3,figsize=(12,13))
    for i,ax in enumerate(axs.flat,1):
        h=picked.get(i)
        if h is None:ax.axis('off');continue
        for _,xy in runs:ax.plot(xy[:,0],xy[:,1],color='#2279be',lw=1.1)
        nodes=display_centers(h);ax.scatter(nodes[:,0],nodes[:,1],s=35,color='#238f78')
        for j,(x,y) in enumerate(nodes,1):ax.text(x+.01,y-.01,str(j),fontsize=8)
        ax.set(xlim=(-.15,1.15),ylim=(1.15,-.15),title=f'Start {i} | angle {h.rotation_deg:+g} | score {h.score:.2f}\n'+('-'.join(map(str,h.sequence)) or 'no nodes'))
        ax.set_aspect('equal');ax.grid(alpha=.12)
    fig.suptitle('Nine start-position hypotheses (not ground truth)')
    fig.tight_layout();fig.savefig(out,dpi=140);plt.close(fig)

def plot_pattern(out,seq):
    fig,ax=plt.subplots(figsize=(6,6))
    pts={i:((i-1)%3,(i-1)//3) for i in range(1,10)}
    for i,(x,y) in pts.items():
        ax.scatter(x,y,s=1100,c='#e5edf5',edgecolors='#8195aa',zorder=2)
        ax.text(x,y,str(i),ha='center',va='center',fontsize=17,zorder=4)
    if seq:
        path=[pts[i] for i in seq]
        for a,b in zip(path,path[1:]):
            ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=3,color='#1f68a6',shrinkA=24,shrinkB=24),zorder=3)
        ax.scatter(*pts[seq[0]],s=1500,facecolors='none',edgecolors='green',lw=3,zorder=5)
        ax.scatter(*pts[seq[-1]],s=1500,facecolors='none',edgecolors='red',lw=3,zorder=5)
    ax.set(xlim=(-.6,2.6),ylim=(2.6,-.6),title='Top-ranked tentative pattern (start green / end red)')
    ax.set_aspect('equal');ax.axis('off');fig.tight_layout();fig.savefig(out,dpi=170);plt.close(fig)

def main():
    a=args_parser()
    if not (a.bridge_gap>=0 and a.start_weight>=0 and a.start_direction_weight>=0 and a.smooth>=1 and a.smooth%2==1 and a.max_gap>=0 and a.hit_radius>0 and a.spacing_x>0 and a.spacing_y>0 and a.top_k>=1):
        raise ValueError('Invalid smoothing, gap, radius, spacing or top-k')
    rows,runs,gaps=load_trajectory(a.input,a.smooth,a.max_gap,a.bridge_gap)
    prior=(a.grid_center_x,a.grid_center_y,a.spacing_x,a.spacing_y)
    calibrated=False
    if a.calibration:
        cal=json.loads(a.calibration.read_text(encoding='utf-8'))
        prior=tuple(float(cal[k]) for k in ('center_x','center_y','spacing_x','spacing_y'))
        if prior[2]<=0 or prior[3]<=0:raise ValueError('Invalid grid calibration spacing')
        calibrated=True
    spacing_factors=_parse_floats(a.spacing_factors)
    offset_factors=_parse_floats(a.offset_factors)
    if any(v<=0 for v in spacing_factors) or a.endpoint_weight<0 or a.prior_weight<0:
        raise ValueError('Spacing multipliers must be positive and score weights nonnegative')
    angles=_parse_floats(a.rotation_angles)
    angles=sorted(set(angles+[0.0]))
    if any(abs(angle)>45 for angle in angles):
        raise ValueError('Diagnostic rotation should be within +/-45 degrees')
    if calibrated and any(abs(angle)>1e-9 for angle in angles):
        raise ValueError('Rotation search requires an uncalibrated grid; omit --calibration')
    all_hypotheses=[]
    axis_hypotheses=None
    # Rotation is a coordinate transform for grid fitting only; the Step4 CSV
    # and plotted fingertip trajectory always remain in original u,v space.
    for angle in angles:
        aligned_runs=rotate_runs(runs,-angle)
        # Transform prior center too to avoid injecting orientation-dependent
        # location bias; spacing priors stay identical across angles.
        rotated_prior_center=rotate_points(np.array(prior[:2]),-angle)
        angle_prior=(float(rotated_prior_center[0]), float(rotated_prior_center[1]), prior[2], prior[3])
        candidates=hypotheses(aligned_runs,angle_prior,calibrated,a.hit_radius,spacing_factors,offset_factors,
                              a.endpoint_weight,a.prior_weight,a.start_weight,a.start_direction_weight)
        for h in candidates: h.rotation_deg=float(angle)
        if abs(angle)<1e-9:axis_hypotheses=candidates
        all_hypotheses.extend(candidates)
    hs=sorted(all_hypotheses,key=lambda h:h.score)
    if not hs or not axis_hypotheses:
        raise ValueError('No valid grid hypothesis')
    axis_best=axis_hypotheses[0]
    best=hs[0]
    rotated_best=min((h for h in hs if abs(h.rotation_deg)>1e-9),key=lambda h:h.score,default=None)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'grid_hypotheses.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['rank','start_node','rotation_deg','center_x','center_y','spacing_x','spacing_y','heuristic_score','observed_visits','candidate_pattern','inserted_midpoints'])
        for i,h in enumerate(hs,1):
            wr.writerow([i,h.start_node,round(h.rotation_deg,4),*[round(v,6) for v in (h.cx,h.cy,h.sx,h.sy,h.score)],'-'.join(map(str,h.visits)),'-'.join(map(str,h.sequence)),'-'.join(map(str,h.inserted))])
    plot_overlay(a.out/'grid_overlay.png',runs,best,'Best grid hypothesis | candidate '+'-'.join(map(str,best.sequence)))
    plot_pattern(a.out/'pattern_graph.png',best.sequence)
    plot_overlay(a.out/'axis_aligned_grid_overlay.png',runs,axis_best,'Axis-aligned grid (0 deg) | '+'-'.join(map(str,axis_best.sequence)))
    plot_pattern(a.out/'axis_aligned_pattern_graph.png',axis_best.sequence)
    if rotated_best:
        plot_overlay(a.out/'best_rotated_grid_overlay.png',runs,rotated_best,
                     f'Best nonzero rotation ({rotated_best.rotation_deg:+g} deg) | '+'-'.join(map(str,rotated_best.sequence)))
    else:
        (a.out/'best_rotated_grid_overlay.png').unlink(missing_ok=True)
    comparison={
        'axis_aligned':{'rotation_deg':0.0,'pattern':axis_best.sequence,'score':round(axis_best.score,6)},
        'best_rotated':({'rotation_deg':rotated_best.rotation_deg,'pattern':rotated_best.sequence,
                         'score':round(rotated_best.score,6)} if rotated_best else None),
        'overall_best':{'rotation_deg':best.rotation_deg,'pattern':best.sequence,'score':round(best.score,6)},
        'score_change_axis_to_overall':round(axis_best.score-best.score,6),
        'warning':'Diagnostic heuristic scores only; lower score does not prove rotation or physical grid tilt.'}
    (a.out/'rotation_comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf-8')
    if not calibrated:plot_nine(a.out/'nine_hypotheses.png',runs,hs)
    else:(a.out/'nine_hypotheses.png').unlink(missing_ok=True)
    distinct=[]
    for h in hs:
        if h.sequence not in [x['pattern'] for x in distinct]:
            distinct.append({'pattern':h.sequence,'score':round(h.score,6),'start_node':h.start_node,'rotation_deg':h.rotation_deg})
    valid=len(best.sequence)>=4 and len(best.sequence)==len(set(best.sequence))
    warnings=[]
    if not calibrated:warnings.append('Grid is uncalibrated. Start and spacing hypotheses are assumptions, not observed grid dots.')
    if len(runs)>1:warnings.append(f'Path contains {len(runs)} disconnected runs after short-gap bridging; no segments were drawn across longer gaps.')
    if gaps['interpolated_frames']:warnings.append(f'{len(gaps["interpolated_frames"])} missing/invalid frames were interpolated for inference (not ground truth).')
    if not valid:warnings.append('Top candidate has fewer than four distinct pattern nodes.')
    if best.inserted:warnings.append('Android skip-rule intermediate nodes were inferred, not directly observed.')
    if len(distinct)>1 and distinct[1]['score']-best.score<.15:warnings.append('Alternative pattern has similar heuristic score.')
    warnings.append('A real Android grid should be axis-aligned after correct screen homography. Nonzero rotation is diagnostic, NOT a corrected phone orientation.')
    warnings.append('Rotation search may favor overfit: axis-aligned and rotated scores are not equally constrained; test on held-out videos.')
    warnings.append('Heuristic score is NOT a probability; a flexible grid may overfit a trajectory, so validate on separate videos.')
    warnings.append('The fingertip may not equal the touchscreen contact point; cropped endpoints are approximations.')
    result={'status':'candidate' if valid else 'insufficient_evidence','pattern':best.sequence,'pattern_text':'-'.join(map(str,best.sequence)),
            'observed_nodes':best.visits,'inferred_intermediate_nodes':best.inserted,
            'heuristic_score_not_probability':round(best.score,6), 'grid_calibrated':calibrated,
            'grid':{'center_x':best.cx,'center_y':best.cy,'spacing_x':best.sx,'spacing_y':best.sy,'rotation_deg':best.rotation_deg,'centers_in_screen_uv':display_centers(best).round(6).tolist()},
            'num_candidates':len(hs),'ranked_distinct_patterns':distinct[:a.top_k],
            'frames_total':len(rows),'frames_valid_original':sum(r['u'] is not None for r in rows),'frames_inferred_after_bridging':sum(len(xy) for _,xy in runs),'valid_runs':len(runs), 'gap_diagnostics':gaps,
            'settings':{'smooth':a.smooth,'max_gap':a.max_gap,'hit_radius':a.hit_radius,'spacing_factors':spacing_factors,'offset_factors':offset_factors,'endpoint_weight':a.endpoint_weight,'prior_weight':a.prior_weight,'start_weight':a.start_weight,'start_direction_weight':a.start_direction_weight,'bridge_gap':a.bridge_gap,'rotation_angles':angles},'warnings':warnings}
    (a.out/'pattern_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.out/'final_prediction.txt').write_text('Top tentative pattern: '+(result['pattern_text'] or '(none)')+'\nNot verified ground truth.\n',encoding='utf-8')
    if a.ground_truth:
        metric=eval_pattern(best.sequence,seq_from(a.ground_truth))
        (a.out/'evaluation.json').write_text(json.dumps(metric,ensure_ascii=False,indent=2),encoding='utf-8')
    else:(a.out/'evaluation.json').unlink(missing_ok=True)
    print('[DONE] Step 5 v5 |',len(hs),'grid hypotheses |',len(runs),'valid runs')
    print('Axis aligned:', '-'.join(map(str,axis_best.sequence)) or '(none)', '| score:',round(axis_best.score,3))
    print('Best overall:',result['pattern_text'] or '(none)','| angle:',best.rotation_deg,'| score:',round(best.score,3),'|',result['status'])
    (a.out/'gap_diagnostics.json').write_text(json.dumps(gaps,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Gap diagnostics:',a.out/'gap_diagnostics.json')
    print('Results:',a.out.resolve())
    for w in warnings:print('[NOTE]',w)

if __name__=='__main__':main()
