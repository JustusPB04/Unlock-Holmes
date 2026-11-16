"""UnlockHolmes Step 5 v3: independent X/Y grid spacing + local position search.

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
    p.add_argument('--prior-weight', type=float, default=0.12,
                   help='Soft penalty for deviating from initial grid-center/spacing prior')
    return p.parse_args()

def load_trajectory(path, smooth, max_gap):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'frame','u','v','status'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected Step 4 CSV columns: frame,status,u,v')
        rows=[]
        for r in reader:
            try:
                frame=int(r['frame'])
                u=float(r['u']) if r['status'].strip().lower()=='ok' else None
                v=float(r['v']) if r['status'].strip().lower()=='ok' else None
                if u is not None and (not np.isfinite(u) or not np.isfinite(v) or not 0<=u<=1 or not 0<=v<=1):u=v=None
            except (ValueError, TypeError):continue
            rows.append({'frame':frame,'u':u,'v':v})
    rows.sort(key=lambda r:r['frame'])
    if not rows:raise ValueError('Empty Step 4 trajectory')
    if len({r['frame'] for r in rows})!=len(rows):raise ValueError('Duplicate frame indices')
    groups=[];group=[]
    for r in rows:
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
    return rows, runs

def grid_centers(h):
    return np.array([[h.cx+(c-1)*h.sx,h.cy+(r-1)*h.sy] for r in range(3) for c in range(3)])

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

def score_candidate(runs,cx,cy,sx,sy,start,prior,hit_radius,endpoint_weight=.6,prior_weight=.12):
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


def hypotheses(runs,prior,calibrated,hit_radius,spacing_factors,offset_factors,endpoint_weight,prior_weight):
    cx0,cy0,sx0,sy0=prior
    def evaluate(cx,cy,sx,sy,start):
        return score_candidate(runs,cx,cy,sx,sy,start,prior,hit_radius,endpoint_weight,prior_weight)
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
    nodes=grid_centers(h)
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
        nodes=grid_centers(h);ax.scatter(nodes[:,0],nodes[:,1],s=35,color='#238f78')
        for j,(x,y) in enumerate(nodes,1):ax.text(x+.01,y-.01,str(j),fontsize=8)
        ax.set(xlim=(-.15,1.15),ylim=(1.15,-.15),title=f'Start {i} | score {h.score:.2f}\n'+('-'.join(map(str,h.sequence)) or 'no nodes'))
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
    if not (a.smooth>=1 and a.smooth%2==1 and a.max_gap>=0 and a.hit_radius>0 and a.spacing_x>0 and a.spacing_y>0 and a.top_k>=1):
        raise ValueError('Invalid smoothing, gap, radius, spacing or top-k')
    rows,runs=load_trajectory(a.input,a.smooth,a.max_gap)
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
    hs=hypotheses(runs,prior,calibrated,a.hit_radius,spacing_factors,offset_factors,a.endpoint_weight,a.prior_weight)
    if not hs:
        raise ValueError('No valid grid hypothesis; check spacing factors')
    best=hs[0]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'grid_hypotheses.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['rank','start_node','center_x','center_y','spacing_x','spacing_y','heuristic_score','observed_visits','candidate_pattern','inserted_midpoints'])
        for i,h in enumerate(hs,1):
            wr.writerow([i,h.start_node,*[round(v,6) for v in (h.cx,h.cy,h.sx,h.sy,h.score)],'-'.join(map(str,h.visits)),'-'.join(map(str,h.sequence)),'-'.join(map(str,h.inserted))])
    plot_overlay(a.out/'grid_overlay.png',runs,best,'Best grid hypothesis | candidate '+'-'.join(map(str,best.sequence)))
    plot_pattern(a.out/'pattern_graph.png',best.sequence)
    if not calibrated:plot_nine(a.out/'nine_hypotheses.png',runs,hs)
    else:(a.out/'nine_hypotheses.png').unlink(missing_ok=True)
    distinct=[]
    for h in hs:
        if h.sequence not in [x['pattern'] for x in distinct]:
            distinct.append({'pattern':h.sequence,'score':round(h.score,6),'start_node':h.start_node})
    valid=len(best.sequence)>=4 and len(best.sequence)==len(set(best.sequence))
    warnings=[]
    if not calibrated:warnings.append('Grid is uncalibrated. Start and spacing hypotheses are assumptions, not observed grid dots.')
    if len(runs)>1:warnings.append(f'Path contains {len(runs)} disconnected runs; no segments were drawn across gaps.')
    if not valid:warnings.append('Top candidate has fewer than four distinct pattern nodes.')
    if best.inserted:warnings.append('Android skip-rule intermediate nodes were inferred, not directly observed.')
    if len(distinct)>1 and distinct[1]['score']-best.score<.15:warnings.append('Alternative pattern has similar heuristic score.')
    warnings.append('Heuristic score is NOT a probability; a flexible grid may overfit a trajectory, so validate on separate videos.')
    warnings.append('The fingertip may not equal the touchscreen contact point; cropped endpoints are approximations.')
    result={'status':'candidate' if valid else 'insufficient_evidence','pattern':best.sequence,'pattern_text':'-'.join(map(str,best.sequence)),
            'observed_nodes':best.visits,'inferred_intermediate_nodes':best.inserted,
            'heuristic_score_not_probability':round(best.score,6), 'grid_calibrated':calibrated,
            'grid':{'center_x':best.cx,'center_y':best.cy,'spacing_x':best.sx,'spacing_y':best.sy},
            'num_candidates':len(hs),'ranked_distinct_patterns':distinct[:a.top_k],
            'frames_total':len(rows),'frames_valid':sum(len(xy) for _,xy in runs),'valid_runs':len(runs),
            'settings':{'smooth':a.smooth,'max_gap':a.max_gap,'hit_radius':a.hit_radius,'spacing_factors':spacing_factors,'offset_factors':offset_factors,'endpoint_weight':a.endpoint_weight,'prior_weight':a.prior_weight},'warnings':warnings}
    (a.out/'pattern_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.out/'final_prediction.txt').write_text('Top tentative pattern: '+(result['pattern_text'] or '(none)')+'\nNot verified ground truth.\n',encoding='utf-8')
    if a.ground_truth:
        metric=eval_pattern(best.sequence,seq_from(a.ground_truth))
        (a.out/'evaluation.json').write_text(json.dumps(metric,ensure_ascii=False,indent=2),encoding='utf-8')
    else:(a.out/'evaluation.json').unlink(missing_ok=True)
    print('[DONE] Step 5 v3 |',len(hs),'grid hypotheses |',len(runs),'valid runs')
    print('Best candidate:',result['pattern_text'] or '(none)','| score:',round(best.score,3),'|',result['status'])
    print('Results:',a.out.resolve())
    for w in warnings:print('[NOTE]',w)

if __name__=='__main__':main()
