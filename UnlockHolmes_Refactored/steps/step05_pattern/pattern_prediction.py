"""STEP 5 — Choose one top-ranked candidate, render it, optionally evaluate it.

Known test labels are ONLY used after candidate selection, for metrics.
"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path

def seq_from(value) -> list[int]:
    if isinstance(value, list):
        values = value
    elif value is None or str(value).strip().lower() in ('', 'none', 'nan'):
        return []
    else:
        values = str(value).replace(' ', '').replace('→', '-').replace(',', '-').split('-')
    try:
        seq = [int(x) for x in values if str(x).strip()]
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid candidate sequence: {value!r}') from exc
    if any((x not in range(1, 10) for x in seq)):
        raise ValueError(f'Pattern must use numbers 1..9, got {seq}')
    return seq

def read_candidates(folder: Path, summary: dict) -> list[dict]:
    path = folder / 'grid_hypotheses.csv'
    candidates = []
    if path.is_file():
        with path.open('r', newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                seq = seq_from(row.get('candidate_visits'))
                try:
                    score = float(row.get('heuristic_score', 'nan'))
                except ValueError:
                    score = math.inf
                if not math.isfinite(score):
                    score = math.inf
                candidates.append({'sequence': seq, 'score': score, 'rank': row.get('rank'), 'grid': {k: row.get(k) for k in ('center_x', 'center_y', 'spacing_x', 'spacing_y')}})
    if candidates:
        candidates.sort(key=lambda c: c['score'])
        return candidates
    grid = summary.get('candidate_grid') or {}
    if grid:
        return [{'sequence': seq_from(grid.get('tentative_visit_sequence')), 'score': grid.get('heuristic_score'), 'rank': 1, 'grid': {'center_x': grid.get('center', [None, None])[0], 'center_y': grid.get('center', [None, None])[1], 'spacing_x': grid.get('spacing', [None, None])[0], 'spacing_y': grid.get('spacing', [None, None])[1]}}]
    raise ValueError('No candidate sequence found in grid_hypotheses.csv or summary.json')

def draw_pattern(sequence: list[int], dest: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'matplotlib missing: skipped drawing final_pattern.png'
    fig, ax = plt.subplots(figsize=(5.3, 5.3))
    coords = {i: ((i - 1) % 3, (i - 1) // 3) for i in range(1, 10)}
    for i, (x, y) in coords.items():
        ax.scatter(x, y, s=1150, c='#E6EEF5', edgecolors='#8B9BAC', linewidths=1.6, zorder=2)
        ax.text(x, y, str(i), va='center', ha='center', fontsize=17, color='#374151', weight='bold', zorder=4)
    if sequence:
        path = [coords[n] for n in sequence]
        if len(path) > 1:
            ax.plot([p[0] for p in path], [p[1] for p in path], lw=4, color='#1664B4', alpha=0.82, zorder=3)
            for a, b in zip(path, path[1:]):
                ax.annotate('', xy=(a[0] * 0.23 + b[0] * 0.77, a[1] * 0.23 + b[1] * 0.77), xytext=(a[0] * 0.52 + b[0] * 0.48, a[1] * 0.52 + b[1] * 0.48), arrowprops={'arrowstyle': '->', 'lw': 1.6, 'color': '#064686'}, zorder=5)
        x, y = path[0]
        ax.scatter([x], [y], s=1650, facecolors='none', edgecolors='#16A34A', linewidths=3, zorder=6)
        x, y = path[-1]
        ax.scatter([x], [y], s=1650, facecolors='none', edgecolors='#DC2626', linewidths=3, zorder=6)
    ax.set_xlim(-0.58, 2.58)
    ax.set_ylim(2.58, -0.58)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Final predicted test pattern (start: green / end: red)', fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=160)
    plt.close(fig)
    return None

def parse_known_pattern(s):
    values=seq_from(s)
    if not 4<=len(values)<=9 or len(set(values))!=len(values):
        raise ValueError('Known test sequence needs 4..9 distinct nodes in range 1..9')
    return values


def edit_distance(a,b):
    dp=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]+[0]*len(b)
        for j,y in enumerate(b,1):
            nxt[j]=min(nxt[j-1]+1,dp[j]+1,dp[j-1]+int(x!=y))
        dp=nxt
    return dp[-1]


def evaluate(pred,true):
    a,b=set(pred),set(true)
    precision=len(a&b)/len(a) if a else 0.
    recall=len(a&b)/len(b) if b else 0.
    edges_a=set(zip(pred,pred[1:]));edges_b=set(zip(true,true[1:]))
    ep=len(edges_a&edges_b)/len(edges_a) if edges_a else 0.
    er=len(edges_a&edges_b)/len(edges_b) if edges_b else 0.
    d=edit_distance(pred,true)
    return {'ground_truth':true,'prediction':pred,'exact_match':pred==true,
            'start_match':bool(pred) and pred[0]==true[0],
            'edit_distance':d,'normalized_edit_distance':d/max(len(pred),len(true),1),
            'point_f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'edge_f1':2*ep*er/(ep+er) if ep+er else 0.}


def run(step4:Path,out:Path,ground_truth:str|None=None):
    out.mkdir(parents=True,exist_ok=True)
    folder=step4
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    candidates=read_candidates(folder,summary)
    best=candidates[0]
    seq=best['sequence']
    valid=4<=len(seq)<=9 and len(set(seq))==len(seq)
    warnings=[]
    if not valid:warnings.append('Incomplete/invalid pattern: showing best tentative candidate only')
    if not summary.get('grid_calibrated',False):warnings.append('Grid size and location were not calibrated')
    if summary.get('num_selected_frames',0)<15:warnings.append('Selected segment shorter than 15 frames')
    warnings.extend(summary.get('warning_messages',[]))
    alt=next((c for c in candidates[1:] if c['sequence']!=seq),None)
    margin=float(alt['score'])-float(best['score']) if alt else None
    if margin is not None and margin<.15:warnings.append('Similar score for a different candidate')
    label=' → '.join(map(str,seq)) if seq else '(none)'
    status='predicted' if valid else 'insufficient_evidence'
    heading=f'최종 추정 패턴: {label}' if valid else f'판정 보류 · 최상위 후보: {label}'
    result={'status':status,'predicted_pattern':seq,'predicted_pattern_text':label,
            'heuristic_score_not_probability':best['score'], 'grid_calibrated':bool(summary.get('grid_calibrated')),
            'next_distinct_candidate':alt['sequence'] if alt else None,
            'score_margin_to_next_distinct':margin,'selected_frames':summary.get('selected_frames'),
            'warnings':list(dict.fromkeys(warnings)),
            'note':'A heuristic prediction on user-consented test video; not a verified unlock secret.'}
    (out/'final_prediction.txt').write_text(heading+'\n주의: 실제 정답이 아닌 영상 기반 추정 결과입니다.\n',encoding='utf-8-sig')
    (out/'final_prediction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    draw_pattern(seq,out/'final_pattern.png')
    if not ground_truth:
        (out/'evaluation.json').unlink(missing_ok=True)
    if ground_truth:
        metric=evaluate(seq,parse_known_pattern(ground_truth))
        (out/'evaluation.json').write_text(json.dumps(metric,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[EVAL] exact_match={metric["exact_match"]}, edit_distance={metric["edit_distance"]}')
    print(f'[STEP 5] {heading}')
    return result

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True,help='Step 4 result folder')
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--ground-truth',default=None)
    args=ap.parse_args()
    run(args.results,args.out or args.results,args.ground_truth)
