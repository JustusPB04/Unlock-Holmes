"""STEP 3 — Select one continuous test gesture, median smoothing, RDP turning points.

The RDP points are diagnostics; Step 4 uses the complete smoothed trajectory.
Never connect tracking gaps to fabricate a gesture.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def valid_segments(rows,max_jump):
    segments=[];cur=[];prev=None
    for row in rows:
        if not row['valid']:
            if cur:segments.append(cur)
            cur=[];prev=None;continue
        if prev is not None:
            step=float(np.linalg.norm(row['raw']-prev['raw']))
            if row['frame']-prev['frame']!=1 or step>max_jump:
                if cur: segments.append(cur)
                cur=[]
        cur.append(row)
        prev=row
    if cur:segments.append(cur)
    return segments


def smooth_points(points,window):
    if window==1 or len(points)<window:return points.copy()
    radius=window//2
    return np.array([np.median(points[max(0,i-radius):min(len(points),i+radius+1)],axis=0)
                     for i in range(len(points))])


def rdp_indices(points,epsilon,screen_aspect):
    if len(points)<3:return list(range(len(points)))
    adjusted=np.column_stack([points[:,0],points[:,1]/screen_aspect])
    keep={0,len(points)-1};stack=[(0,len(points)-1)]
    while stack:
        a,b=stack.pop()
        if b-a<=1:continue
        p=adjusted[a+1:b];v=adjusted[b]-adjusted[a]
        den=float(v@v)
        if den<1e-12:dist=np.linalg.norm(p-adjusted[a],axis=1)
        else:
            t=np.clip(((p-adjusted[a])@v)/den,0,1)
            dist=np.linalg.norm(p-(adjusted[a]+t[:,None]*v),axis=1)
        ix=int(np.argmax(dist))+a+1
        if dist[ix-a-1]>epsilon:
            keep.add(ix);stack.extend([(a,ix),(ix,b)])
    return sorted(keep)


def read_normalized(path):
    out=[]
    with path.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            try:
                p=np.array([float(r['u_motion']),float(r['v_motion'])])
                raw=np.array([float(r['x_px']),float(r['y_px'])])
                valid=bool(np.isfinite(p).all() and np.isfinite(raw).all() and r['detected']=='1')
            except (TypeError,ValueError):
                p=np.array([np.nan,np.nan]);raw=np.array([np.nan,np.nan]);valid=False
            out.append({'frame':int(r['frame']),'time_s':float(r['time_s'] or 0),
                        'uv':p,'raw':raw,'valid':valid,
                        'in_requested_range':r.get('in_requested_range','1')=='1'})
    return out


def run(normalized_csv:Path,out:Path,start=None,end=None,max_jump=75.,min_segment_frames=5,
        median_window=3,rdp_epsilon=.015,screen_aspect=.46):
    out.mkdir(parents=True,exist_ok=True)
    if median_window not in (1,3,5,7):raise ValueError('median_window must be 1,3,5,7')
    if rdp_epsilon<=0 or screen_aspect<=0:raise ValueError('Invalid RDP epsilon / screen aspect')
    rows=read_normalized(normalized_csv)
    if not rows:raise ValueError('No normalized rows')
    requested=[r for r in rows if (start is None or r['frame']>=start) and (end is None or r['frame']<=end)]
    chunks=[s for s in valid_segments(requested,max_jump) if len(s)>=min_segment_frames]
    if not chunks:raise RuntimeError('No contiguous fingertip segment long enough for Step 3')
    best=max(chunks,key=len)
    pts=np.array([r['uv'] for r in best])
    filtered=smooth_points(pts,median_window)
    turns=rdp_indices(filtered,rdp_epsilon,screen_aspect)
    with (out/'trajectory_smoothed.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['frame','time_s','u','v','x_px','y_px'])
        for r,p in zip(best,filtered):
            wr.writerow([r['frame'],r['time_s'],round(float(p[0]),7),round(float(p[1]),7),
                         *[round(float(z),4) for z in r['raw']]])
    with (out/'turning_points.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['frame','time_s','u','v','note'])
        for ix in turns:
            r=best[ix];p=filtered[ix]
            wr.writerow([r['frame'],r['time_s'],round(float(p[0]),7),round(float(p[1]),7),'RDP; not necessarily lock node'])
    fig,ax=plt.subplots(figsize=(6,9))
    ax.plot(filtered[:,0],filtered[:,1],'.-',lw=1.3,markersize=2,label='Median-smoothed fingertip')
    ax.plot(filtered[turns,0],filtered[turns,1],'-o',lw=1.5,markersize=6,label='RDP turning points')
    ax.add_patch(plt.Rectangle((0,0),1,1,fill=False,ec='gray'))
    ax.set(xlim=(-.2,1.2),ylim=(1.2,-.2),xlabel='screen u',ylabel='screen v',title='Step 3: trajectory diagnostic')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'turning_points.png',dpi=160);plt.close(fig)
    manifest={'selected_frames':[best[0]['frame'],best[-1]['frame']], 'num_selected_frames':len(best),
              'num_segments':len(chunks),'segment_lengths':[len(s) for s in chunks],
              'turning_points_count':len(turns),'warning_messages':[]}
    if len(chunks)>1:manifest['warning_messages'].append('Multiple disconnected traces; using only longest segment')
    if start is None or end is None:
        manifest['warning_messages'].append('No explicit gesture start/end; first/last tracked frame may include non-input motion')
    if np.any((filtered<-.10)|(filtered>1.10)):
        manifest['warning_messages'].append('Trajectory outside screen: possible drift, parallax, or inaccurate corners')
    (out/'trajectory_summary.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'[STEP 3] selected {len(best)} frames; {len(turns)} RDP points (diagnostic only)')
    return manifest
