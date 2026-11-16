"""UnlockHolmes Step5 candidate-start experiment (v5).

Uses v4's *unchanged* hit detection and Android intermediate rule, but does
not irreversibly discard plausible start nodes missing the hit radius. For a
fixed, independently measured grid, compare baseline and up to K candidate
start nodes against the entire trajectory. No ground-truth is used to rank.

This is a diagnostic heuristic, NOT a verified pattern-unlocking system.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math
from pathlib import Path
import numpy as np


def load_v4(path: Path):
    spec=importlib.util.spec_from_file_location('unlockholmes_step5_v4',str(path.resolve()))
    if spec is None or spec.loader is None:raise ValueError(f'Cannot import Step5 v4: {path}')
    import sys
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True,help='Independent wallpaper-grid calibration')
    p.add_argument('--step5-code',type=Path,default=Path('code/step5_pattern_infer_v4.py'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--top-starts',type=int,default=4)
    p.add_argument('--start-window',type=int,default=7,help='Count of early frames for movement direction')
    p.add_argument('--max-start-distance',type=float,default=.9,help='Max initial center offset in grid spacing units')
    p.add_argument('--hit-radius',type=float,default=.32)
    p.add_argument('--smooth',type=int,default=3)
    p.add_argument('--direction-weight',type=float,default=.5)
    p.add_argument('--position-weight',type=float,default=.65)
    p.add_argument('--path-weight',type=float,default=1.4)
    p.add_argument('--extra-node-penalty',type=float,default=.35,help='Penalty for adding an unobserved start')
    p.add_argument('--missing-node-penalty',type=float,default=.8,help='Penalty per missing node below 4')
    p.add_argument('--endpoint-weight',type=float,default=.6)
    p.add_argument('--ground-truth',default=None,help='Evaluation only; NEVER used for candidate scoring')
    return p.parse_args()


def main():
    a=parse_args()
    if a.top_starts<1 or a.start_window<2 or a.max_start_distance<=0 or a.hit_radius<=0 or a.smooth<1 or a.smooth%2==0:raise ValueError('Invalid settings')
    v4=load_v4(a.step5_code)
    cal=json.loads(a.calibration.read_text(encoding='utf-8-sig'))
    cx,cy,sx,sy=(float(cal[k]) for k in ('center_x','center_y','spacing_x','spacing_y'))
    if sx<=0 or sy<=0:raise ValueError('Grid spacing must be positive')
    rows,runs,gaps=v4.load_trajectory(a.input,a.smooth,2,2)
    centers=np.array([[cx+(c-1)*sx,cy+(r-1)*sy] for r in range(3) for c in range(3)],float)
    events=v4.nearest_segment_events(runs,cx,cy,sx,sy,a.hit_radius)
    baseline_visits=[node for _,node,_ in events]
    baseline,baseline_inserted=v4.android_path(baseline_visits)
    first=runs[0][1][0]
    trace=runs[0][1]
    last=trace[min(len(trace)-1,a.start_window-1)]
    motion=(last-first)/np.array([sx,sy]);motion_size=float(np.linalg.norm(motion))
    h=v4.Hypothesis(0,cx,cy,sx,sy,[],[],[],0,0,0,0,0)
    endpoint=runs[-1][1][-1]
    proposals=[]
    distances=np.linalg.norm((centers-first)/[sx,sy],axis=1)
    def outbound_direction(seq):
        if len(seq)<2 or motion_size<=.12:return 0.0
        edge=(centers[seq[1]-1]-centers[seq[0]-1])/[sx,sy]
        en=float(np.linalg.norm(edge))
        return 1-float(np.clip(np.dot(motion,edge)/(motion_size*en),-1,1)) if en>1e-12 else 0.0
    # Score the baseline with the SAME start-position and direction terms.
    baseline_dist=float(distances[baseline[0]-1]) if baseline else 0.0
    proposals.append(('baseline',None,baseline,baseline_inserted,baseline_dist,outbound_direction(baseline)))
    near=sorted(range(1,10),key=lambda i:(distances[i-1],i))[:a.top_starts]
    for start in near:
        pos=float(distances[start-1])
        if pos>a.max_start_distance or (baseline and start==baseline[0]):continue
        # Only add an initial node. Never insert a missing interior node based on truth.
        proposed_visits=[start]+[n for n in baseline_visits if n!=start]
        seq,inserted=v4.android_path(proposed_visits)
        if not seq or seq[0]!=start:continue
        direction=outbound_direction(seq)
        proposals.append(('start_'+str(start),start,seq,inserted,pos,direction))
    result=[]
    for name,start,seq,inserted,pos,direction in proposals:
        pc=v4.path_cost(runs,h,seq)
        ec=float(np.linalg.norm((endpoint-centers[seq[-1]-1])/[sx,sy])) if seq else 4.
        extra=(start is not None)
        total=(a.path_weight*pc+a.endpoint_weight*ec+
               a.position_weight*pos+a.direction_weight*direction+
               (a.extra_node_penalty if extra else 0)+
               a.missing_node_penalty*max(0,4-len(seq)))
        result.append({'candidate':name,'start':start,'sequence':seq,'inserted_intermediates':inserted,
                       'initial_distance':round(pos,6),'direction_penalty':round(direction,6),
                       'whole_path_cost':round(pc,6),'endpoint_distance':round(ec,6),
                       'unobserved_start_added':extra,'score':round(total,6)})
    result.sort(key=lambda z:(z['score'],z['candidate']))
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'candidate_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['rank','candidate','start','sequence','initial_distance','direction_penalty','whole_path_cost','endpoint_distance','unobserved_start_added','score']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rank,r in enumerate(result,1):
            w.writerow({'rank':rank,**{k:('-'.join(map(str,r[k])) if k=='sequence' else r[k]) for k in fields if k not in ('rank',)}})
    best=result[0]
    report={'status':'diagnostic_only','baseline_pattern':baseline,'baseline_observed_nodes':baseline_visits,
            'best_candidate':best,'ranked_candidates':result,'grid':cal,'frames':gaps,
            'notes':['No ground truth used to select a candidate.','An added start node is a hypothesis, NOT a directly observed contact.',
                     'Soft candidate scoring can add false positives on other videos; test with diverse independent patterns.',
                     'A small score gap does not imply confidence.']}
    (a.out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.ground_truth:
        truth=v4.seq_from(a.ground_truth)
        ev={'baseline':v4.eval_pattern(baseline,truth),'v5_best':v4.eval_pattern(best['sequence'],truth)}
        (a.out/'evaluation.json').write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[DONE] Start candidates diagnostic | baseline:', '-'.join(map(str,baseline)))
    for i,r in enumerate(result,1):print(f" {i}. {r['candidate']:>9} | {'-'.join(map(str,r['sequence'])):12} | score {r['score']:.3f} | start offset {r['initial_distance']:.3f}")
    print('WARNING: ranked patterns are tentative; node(s) not observed within hit radius may be added.')
    print('Saved:',a.out.resolve())

if __name__=='__main__':main()
