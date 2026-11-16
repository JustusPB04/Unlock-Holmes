"""UnlockHolmes Step 5 v7: RDP -> directional straightening -> 3x3 pattern hypotheses.

Unlike v6, this program actually *constructs* snapped 8-direction movement
sequences from RDP segments. It does not merely score a skeleton against a grid.
The original geometry is retained for diagnostic comparison and scoring.

Usage (from project root):
  python code/step5_pattern_infer_v7.py --input results/v22/step4/screen_trajectory.csv \
      --out results/v22/step5_v7 --ground-truth 1-4-5-6-9

Dependencies: numpy, matplotlib. Ground truth is ONLY used after inference.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIRECTIONS = [(0,-1),(1,-1),(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1)]


def argparser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ground-truth',type=str,default=None)
    p.add_argument('--smooth',type=int,default=3)
    p.add_argument('--rdp-epsilon',type=float,default=.022)
    p.add_argument('--min-turn-angle',type=float,default=22)
    p.add_argument('--min-segment-length',type=float,default=.025)
    p.add_argument('--bridge-gap',type=int,default=2)
    p.add_argument('--spacing-x',type=float,default=.27)
    p.add_argument('--spacing-y',type=float,default=.25)
    p.add_argument('--spacing-factors',default='.55,.75,.95,1.15,1.35')
    p.add_argument('--beam',type=int,default=120)
    p.add_argument('--top-k',type=int,default=8)
    p.add_argument('--min-points',type=int,default=4)
    p.add_argument('--allow-outside',action='store_true',help='Keep projected points slightly outside phone bounds for diagnosis')
    return p.parse_args()


def read_runs(path, smooth, bridge_gap, allow_outside):
    if not path.is_file():raise FileNotFoundError(path)
    with path.open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        if not {'frame','status','u','v'}.issubset(set(r.fieldnames or [])):
            raise ValueError('Step 4 CSV must contain frame, status, u and v')
        rows={}
        for x in r:
            try:
                fi=int(x['frame']);u=float(x['u']);v=float(x['v'])
                good=x['status'].lower().strip()=='ok' and math.isfinite(u) and math.isfinite(v)
                if good and not allow_outside:good=0<=u<=1 and 0<=v<=1
                rows[fi]=(u,v) if good else None
            except (ValueError,TypeError):
                if x.get('frame','').strip():rows[int(x['frame'])]=None
    if not rows:raise ValueError('No Step 4 rows')
    first,last=min(rows),max(rows)
    xy={i:rows.get(i) for i in range(first,last+1)}
    invalid=[i for i,v in xy.items() if v is None]
    interpolated=[]
    cursor=first
    while cursor<=last:
        if xy[cursor] is not None:cursor+=1;continue
        stop=cursor
        while stop<=last and xy[stop] is None:stop+=1
        if cursor>first and stop<=last and stop-cursor<=bridge_gap:
            a=np.asarray(xy[cursor-1],float);b=np.asarray(xy[stop],float)
            for i in range(cursor,stop):
                t=(i-(cursor-1))/(stop-(cursor-1));xy[i]=tuple(a*(1-t)+b*t)
                interpolated.append(i)
        cursor=stop
    groups=[];current=[]
    for i,p in xy.items():
        if p is None:
            if current:groups.append(current);current=[]
        else:current.append((i,p))
    if current:groups.append(current)
    runs=[]
    for g in groups:
        frames=np.array([i for i,_ in g],int)
        pts=np.asarray([p for _,p in g],float)
        if smooth>1:
            pts=np.asarray([np.median(pts[max(0,i-smooth//2):min(len(pts),i+smooth//2+1)],axis=0) for i in range(len(pts))])
        runs.append((frames,pts))
    if not runs:raise ValueError('No valid trajectory')
    return runs,{'invalid_frames':invalid,'interpolated_frames':interpolated,
                 'run_ranges':[[int(t[0]),int(t[-1])] for t,_ in runs],
                 'original_start':first,'original_end':last}


def rdp_indices(pts,epsilon):
    keep={0,len(pts)-1};stack=[(0,len(pts)-1)]
    while stack:
        a,b=stack.pop()
        if b-a<2:continue
        d=pts[b]-pts[a];den=float(d@d)
        middle=pts[a+1:b]
        f=np.clip((middle-pts[a])@d/den,0,1) if den>1e-12 else np.zeros(len(middle))
        foot=pts[a]+f[:,None]*d
        ds=np.linalg.norm(middle-foot,axis=1)
        k=int(np.argmax(ds))
        if ds[k]>epsilon:
            mid=a+k+1;keep.add(mid);stack.extend([(a,mid),(mid,b)])
    return sorted(keep)


def skeletonize(runs,epsilon,min_angle,min_length):
    out=[]
    for t,xy in runs:
        if len(xy)==1:indices=[0]
        else:
            indices=rdp_indices(xy,epsilon)
            changed=True
            while changed and len(indices)>2:
                changed=False
                for j in range(1,len(indices)-1):
                    a=xy[indices[j]]-xy[indices[j-1]]
                    b=xy[indices[j+1]]-xy[indices[j]]
                    la=np.linalg.norm(a);lb=np.linalg.norm(b)
                    angle=math.degrees(math.acos(float(np.clip(a@b/(la*lb),-1,1)))) if la>1e-10 and lb>1e-10 else 0.
                    if angle<min_angle or min(la,lb)<min_length:
                        indices.pop(j);changed=True;break
        out.append((t[indices],xy[indices]))
    return out


def frame_segments(skels):
    """Build chronological observed vectors, preserving long gaps as uncertain bridges."""
    anchors=[];segments=[]
    for t,p in skels:
        if len(p)==0:continue
        if not anchors:anchors.append((int(t[0]),p[0]))
        elif np.linalg.norm(p[0]-anchors[-1][1])>1e-8:
            segments.append((anchors[-1][0],int(t[0]),p[0]-anchors[-1][1],True))
            anchors.append((int(t[0]),p[0]))
        for i in range(1,len(p)):
            segments.append((int(t[i-1]),int(t[i]),p[i]-p[i-1],False))
            anchors.append((int(t[i]),p[i]))
    return anchors,segments


def node_xy(node):return ((node-1)%3,(node-1)//3)

def node_at(x,y):return int(y*3+x+1) if 0<=x<3 and 0<=y<3 else None

def intermediates(a,b):
    ax,ay=node_xy(a);bx,by=node_xy(b)
    dx,dy=bx-ax,by-ay;steps=math.gcd(abs(dx),abs(dy))
    if steps<=1:return []
    return [node_at(ax+(dx//steps)*i,ay+(dy//steps)*i) for i in range(1,steps)]


def direction_options(v,sx,sy,gap):
    """All 8 directions + optional double-hop + a no-node jitter candidate.

    Compare shape in *cell units* without imposing a preferred answer pattern.
    """
    obs=np.asarray(v)/[sx,sy]
    options=[]
    # Segment shape and magnitude both matter, but allow deformations.
    for dx,dy in DIRECTIONS:
        for count in (1,2):
            target=np.array([dx*count,dy*count],float)
            d=float(np.linalg.norm(obs-target))
            length=float(np.linalg.norm(obs));tl=float(np.linalg.norm(target))
            cosine=float(obs@target/(length*tl)) if length>1e-9 else 0
            cosine=np.clip(cosine,-1,1)
            cost=.65*abs(length-tl)+.85*(1-cosine)+.15*d
            if gap:cost+=.45 # long missing gap: weak evidence of intervening edge
            options.append((cost,dx*count,dy*count,False))
    # A tiny wiggle near a node is not a separate Android pattern node.
    size=float(np.linalg.norm(obs))
    options.append((.25+1.25*size,0,0,True))
    options.sort(key=lambda x:x[0])
    return options


@dataclass
class BeamState:
    pattern:tuple[int,...]
    node:int
    cost:float
    directions:tuple[tuple[int,int],...]
    step_costs:tuple[float,...]
    origins:tuple[str,...]


def beam_search(segments,sx,sy,beam_size):
    states=[BeamState((n,),n,0,(),(),()) for n in range(1,10)]
    per_step=[]
    for i,(t0,t1,delta,gap) in enumerate(segments):
        options=direction_options(delta,sx,sy,gap)
        new=[]
        for st in states:
            x,y=node_xy(st.node)
            for cost,dx,dy,jitter in options:
                if jitter:
                    # Track the short noisy segment without adding a new node.
                    new.append(BeamState(st.pattern,st.node,st.cost+cost,st.directions+((0,0),),st.step_costs+(cost,),st.origins+('jitter',)))
                    continue
                destination=node_at(x+dx,y+dy)
                if destination is None or destination in st.pattern:continue
                middle=intermediates(st.node,destination)
                if any(m in st.pattern for m in middle):
                    # Crossing previously visited center is allowed; don't add it twice.
                    pass
                added=tuple(m for m in middle if m not in st.pattern)
                next_path=st.pattern+added+(destination,)
                if len(next_path)>9:continue
                # Penalize long edges that infer additional nodes without direct observations.
                extra=.15*len(added)
                new.append(BeamState(next_path,destination,st.cost+cost+extra,
                                     st.directions+((dx,dy),),st.step_costs+(cost+extra,),
                                     st.origins+('gap' if gap else 'observed',)))
        if not new:break
        # Deduplicate states by current complete visited sequence, keeping best.
        unique={}
        for x in new:
            prev=unique.get(x.pattern)
            if prev is None or x.cost<prev.cost:unique[x.pattern]=x
        states=sorted(unique.values(),key=lambda x:x.cost)[:beam_size]
        per_step.append({'segment':i+1,'from_frame':t0,'to_frame':t1,'candidate_states':len(unique),'kept':len(states)})
    return states,per_step


def path_length_cost(anchors,segments,st,sx,sy):
    # Compare actual and snapped segment distances, not free-form grid position.
    if not segments:return 0.
    errors=[]
    for (_,_,v,gap),(dx,dy) in zip(segments,st.directions):
        obs=np.array(v)/[sx,sy]
        pred=np.array([dx,dy],float)
        errors.append(min(4.,float(np.linalg.norm(obs-pred)))*(0.5 if gap else 1.))
    return float(np.mean(errors))


def rescore(st,anchors,segments,sx,sy,prior_sx,prior_sy,min_points):
    cost=st.cost/max(1,len(segments))
    cost+=.28*path_length_cost(anchors,segments,st,sx,sy)
    cost+=.10*((sx/prior_sx-1)**2+(sy/prior_sy-1)**2)
    if len(st.pattern)<min_points:cost+=.9*(min_points-len(st.pattern))
    return cost


def parse_pattern(raw):
    if not raw:return None
    vals=[int(x) for x in raw.replace('→','-').replace(',','-').split('-') if x.strip()]
    if len(vals)<4 or len(vals)>9 or len(set(vals))!=len(vals) or any(not 1<=n<=9 for n in vals):
        raise ValueError('Ground truth must be 4..9 unique digits from 1..9')
    return vals


def evaluate(pred,gt):
    aa=set(pred);bb=set(gt)
    pa=len(aa&bb)/len(aa) if aa else 0;ra=len(aa&bb)/len(bb)
    ea=set(zip(pred,pred[1:]));eb=set(zip(gt,gt[1:]))
    pe=len(ea&eb)/len(ea) if ea else 0;re=len(ea&eb)/len(eb) if eb else 0
    return {'ground_truth':gt,'prediction':pred,'exact_match':pred==gt,
            'start_match':bool(pred) and pred[0]==gt[0],
            'node_f1':2*pa*ra/(pa+ra) if pa+ra else 0,
            'edge_f1':2*pe*re/(pe+re) if pe+re else 0}


def get_straightened(skels,segments,best):
    # Keep original trace in screen space; render reconstructed route in node units.
    if best is None:return np.empty((0,2),float)
    x,y=node_xy(best.pattern[0]);out=[(x,y)]
    for dx,dy in best.directions:
        x+=dx;y+=dy;out.append((x,y))
    return np.asarray(out,float)


def plot_turns(path,runs,skels):
    fig,ax=plt.subplots(figsize=(7,7))
    for k,((tt,xy),(st,pts)) in enumerate(zip(runs,skels)):
        ax.plot(xy[:,0],xy[:,1],lw=1.5,label='Smoothed trajectory' if k==0 else None)
        ax.plot(pts[:,0],pts[:,1],'-o',lw=1.7,label='RDP turning points' if k==0 else None)
        for f,p in zip(st,pts):ax.annotate(str(int(f)),p,xytext=(4,-7),textcoords='offset points',fontsize=8)
    ax.set(xlabel='u',ylabel='v',title='Observed trajectory and RDP anchors',xlim=(-.1,1.1),ylim=(1.1,-.1))
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def plot_straightened(path,best,skels,segments,sx,sy):
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    ax=axes[0]
    for i,(_,pts) in enumerate(skels):ax.plot(pts[:,0],pts[:,1],'-o',lw=2,ms=5,label='Observed RDP' if i==0 else None)
    ax.set(xlabel='u',ylabel='v',title='Before: observed RDP skeleton',ylim=(1.1,-.1),xlim=(-.1,1.1));ax.grid(alpha=.2);ax.set_aspect('equal')
    ax=axes[1]
    for n in range(1,10):
        x,y=node_xy(n);ax.scatter(x,y,s=380,c='#e8eff5',edgecolors='#7e8c9a',zorder=2);ax.text(x,y,str(n),ha='center',va='center',zorder=3)
    snapped=get_straightened(skels,segments,best)
    if len(snapped):
        ax.plot(snapped[:,0],snapped[:,1],'-o',lw=2.5,c='#206cb2',ms=4,label='Snapped route')
        ax.scatter(snapped[0,0],snapped[0,1],c='green',s=90,zorder=5)
        ax.scatter(snapped[-1,0],snapped[-1,1],c='red',marker='x',s=95,zorder=5)
    ax.set(title='After: snapped 8-direction segments',xlim=(-.5,2.5),ylim=(2.5,-.5),xlabel='grid column',ylabel='grid row')
    ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)


def plot_pattern(path,pattern):
    fig,ax=plt.subplots(figsize=(6,6));coords={i:node_xy(i) for i in range(1,10)}
    for n,(x,y) in coords.items():
        ax.scatter(x,y,s=1100,c='#e4ebf1',edgecolors='#90a2b2',zorder=2)
        ax.text(x,y,str(n),ha='center',va='center',fontsize=17,zorder=4)
    for n,m in zip(pattern,pattern[1:]):
        ax.annotate('',xy=coords[m],xytext=coords[n],arrowprops={'arrowstyle':'->','lw':2.6,'color':'#2873ad','shrinkA':24,'shrinkB':24})
    if pattern:
        ax.scatter(*coords[pattern[0]],s=1500,facecolors='none',edgecolors='green',linewidths=3,zorder=5)
        ax.scatter(*coords[pattern[-1]],s=1500,facecolors='none',edgecolors='red',linewidths=3,zorder=5)
    ax.set(xlim=(-.6,2.6),ylim=(2.6,-.6),title='Tentative 3x3 pattern (not verified)');ax.set_aspect('equal');ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)


def main():
    a=argparser()
    if a.smooth<1 or a.smooth%2!=1 or a.rdp_epsilon<=0 or a.bridge_gap<0 or a.spacing_x<=0 or a.spacing_y<=0 or a.beam<1:
        raise ValueError('Invalid arguments; smooth must be positive odd; spacings/epsilon/beam must be positive')
    factors=[float(x) for x in a.spacing_factors.split(',') if x.strip()]
    if not factors or any(x<=0 for x in factors):raise ValueError('spacing factors must be positive')
    runs,gaps=read_runs(a.input,a.smooth,a.bridge_gap,a.allow_outside)
    skels=skeletonize(runs,a.rdp_epsilon,a.min_turn_angle,a.min_segment_length)
    anchors,segments=frame_segments(skels)
    if not segments:raise ValueError('No RDP segments to straighten')
    candidates=[]
    for fx in factors:
        for fy in factors:
            sx,sy=a.spacing_x*fx,a.spacing_y*fy
            states,details=beam_search(segments,sx,sy,a.beam)
            for st in states:
                score=rescore(st,anchors,segments,sx,sy,a.spacing_x,a.spacing_y,a.min_points)
                candidates.append((score,sx,sy,st))
    candidates.sort(key=lambda x:x[0])
    # Keep distinct patterns only; candidate scores are heuristic, not calibrated probabilities.
    distinct=[];seen=set()
    for score,sx,sy,st in candidates:
        if st.pattern in seen:continue
        seen.add(st.pattern);distinct.append((score,sx,sy,st))
    if not distinct:raise ValueError('Could not produce a geometric candidate')
    best_score,best_sx,best_sy,best=distinct[0]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'turning_points.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['run','frame','u','v','type'])
        for run,(ts,pts) in enumerate(skels,1):
            for j,(t,p) in enumerate(zip(ts,pts)):
                w.writerow([run,int(t),round(float(p[0]),6),round(float(p[1]),6),'start' if j==0 else 'end' if j==len(pts)-1 else 'turn'])
    with (a.out/'segments.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['segment','from_frame','to_frame','observed_du','observed_dv','gap_bridge','snapped_dc','snapped_dr','step_score'])
        for i,((f0,f1,d,gap),delta,cost) in enumerate(zip(segments,best.directions,best.step_costs),1):
            w.writerow([i,f0,f1,round(float(d[0]),6),round(float(d[1]),6),int(gap),*delta,round(float(cost),5)])
    with (a.out/'candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['rank','pattern','score','spacing_x','spacing_y','segments'])
        for rank,(score,sx,sy,st) in enumerate(distinct[:max(30,a.top_k)],1):
            w.writerow([rank,'-'.join(map(str,st.pattern)),round(score,6),round(sx,6),round(sy,6),len(segments)])
    plot_turns(a.out/'turning_points.png',runs,skels)
    plot_straightened(a.out/'straightening_comparison.png',best,skels,segments,best_sx,best_sy)
    plot_pattern(a.out/'pattern_graph.png',best.pattern)
    warnings=['This is candidate inference from projected fingertip motion, not a verified touchscreen contact path.',
              'Snapping to 8 directions is a hypothesis; do not force oblique strokes to horizontal or vertical.',
              'Geometry alone may not identify a unique lock pattern. Compare alternatives and independently annotated videos.']
    if len(runs)>1:warnings.append('Disconnected valid runs exist; longer gaps are weakly linked for diagnostics and must be reviewed.')
    if best.pattern and len(best.pattern)<4:warnings.append('Fewer than 4 pattern nodes inferred; not a valid normal Android unlock pattern.')
    result={'status':'candidate' if len(best.pattern)>=4 else 'insufficient_nodes',
            'pattern':list(best.pattern),'pattern_text':'-'.join(map(str,best.pattern)),
            'heuristic_score_not_probability':round(best_score,6),
            'method':'RDP turning points -> 8-direction segment straightening -> beam-search Android patterns',
            'snapped_spacing':{'u':best_sx,'v':best_sy},
            'segments_count':len(segments),'rdp_anchors':len(anchors),
            'ranked_distinct_patterns':[{'pattern':list(st.pattern),'score':round(sc,6),'spacing_x':sx,'spacing_y':sy}
                                        for sc,sx,sy,st in distinct[:a.top_k]],
            'gap_diagnostics':gaps,'warnings':warnings,
            'settings':{'rdp_epsilon':a.rdp_epsilon,'smooth':a.smooth,'beam':a.beam,'spacing_factors':factors,'bridge_gap':a.bridge_gap}}
    (a.out/'pattern_result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    (a.out/'gap_diagnostics.json').write_text(json.dumps(gaps,indent=2),encoding='utf-8')
    if a.ground_truth:
        (a.out/'evaluation.json').write_text(json.dumps(evaluate(list(best.pattern),parse_pattern(a.ground_truth)),indent=2,ensure_ascii=False),encoding='utf-8')
    print('[DONE] Step 5 v7 | segments:',len(segments),'| candidate:',result['pattern_text'])
    print('Results:',a.out.resolve())

if __name__=='__main__':main()
