"""Re-run Step 5 for the controlled 48-video experiment using a single fixed grid.

Step 4 trajectories and all earlier results are read-only. The existing
step5_pattern_infer_v6.py already supports --calibration; no inference engine
changes are needed. Supply an independently measured normalized calibration JSON
or explicitly choose the provisional diagnostic grid (--trial-grid).
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

GROUPS = ('3001','3002','6001','6002')
IDS = [f'{g}{i:02d}' for g in GROUPS for i in range(1,13)]
LABELS = {'3001':'30 deg / Ver1','3002':'30 deg / Ver2',
          '6001':'60 deg / Ver1','6002':'60 deg / Ver2'}
KEYS = ('center_x','center_y','spacing_x','spacing_y')
TRIAL = {'center_x':0.47,'center_y':0.675,'spacing_x':0.28,'spacing_y':0.135}

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--ids', nargs='+', choices=IDS, default=IDS)
    p.add_argument('--source-tag', default='preview_recovery')
    p.add_argument('--tag', default='preview_calibrated')
    p.add_argument('--step5-script', default='step5_pattern_infer_v6.py')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--calibration', type=Path, help='Independently measured normalized grid JSON')
    g.add_argument('--trial-grid', action='store_true', help='Use provisional grid from the four diagnostic samples; not final calibration')
    p.add_argument('--overwrite', action='store_true', help='Replace prior outputs with the same target tag')
    a=p.parse_args()
    for tag in (a.source_tag,a.tag):
        if not tag.replace('_','').replace('-','').isalnum():
            p.error('Tags may contain only letters, numbers, underscores and hyphens')
    if a.source_tag.lower()==a.tag.lower():
        p.error('Output tag must differ from source tag to protect existing outputs')
    return a

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def validated_grid(raw):
    g={k:float(raw[k]) for k in KEYS}
    if not all(math.isfinite(v) for v in g.values()):
        raise ValueError('Grid values must be finite')
    for c,s in [('center_x','spacing_x'),('center_y','spacing_y')]:
        if g[s]<=0 or not 0<=g[c]-g[s]<=g[c]+g[s]<=1:
            raise ValueError('All grid centers must lie within normalized screen bounds')
    return g

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def json_write(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+chr(10),encoding="utf-8")

def one(root, vid, a, grid, source, calpath, engine):
    base=root/'results'/vid
    traj=base/f'step4_{a.source_tag}'/'screen_trajectory.csv'
    old=base/f'step5_{a.source_tag}'/'preview_source.json'
    out=base/f'step5_{a.tag}'
    r=dict(id=vid,step3_source='',step3_valid='',status='',figure='',note='',calibration_source=source)
    if old.exists():
        try:
            metadata=read_json(old)
            for k in ('step3_source','step3_valid'):
                r[k]=str(metadata.get(k,''))
        except (OSError,ValueError,TypeError):
            pass
    if not traj.is_file():
        r.update(status='missing_step4',note=str(traj))
        return r
    expected=dict(step3_source=r['step3_source'],step3_valid=r['step3_valid'],
                  source_tag=a.source_tag,trajectory_sha256=digest(traj),
                  step5_script=engine.name,step5_sha256=digest(engine),
                  calibration_source=source,grid=grid)
    stamp=out/'preview_source.json'
    fig=out/'pattern_graph.png'
    result=out/'pattern_result.json'
    def verified():
        try:
            data=read_json(result)
            return (data.get('grid_calibrated') is True and data.get('num_candidates')==1
                    and validated_grid(data['grid'])==grid and fig.is_file())
        except (OSError,ValueError,KeyError,TypeError):
            return False
    if out.exists() and not a.overwrite:
        try:
            if read_json(stamp)==expected and verified():
                r.update(status='ok',figure=str(fig),note='reused matching output')
                return r
        except (OSError,ValueError):
            pass
        r.update(status='needs_overwrite',note='Choose a new --tag or use --overwrite')
        return r
    out.mkdir(parents=True,exist_ok=True)
    if stamp.exists(): stamp.unlink()
    cmd=[sys.executable,str(engine),'--input',str(traj),'--out',str(out),'--calibration',str(calpath)]
    print('  >',subprocess.list2cmdline(cmd),flush=True)
    env=dict(os.environ, MPLBACKEND='Agg')
    code=subprocess.run(cmd,env=env).returncode
    if code or not verified():
        r.update(status='step5_failed',note=f'exit={code}; fixed-grid verification failed or outputs missing')
        return r
    json_write(out/'grid_calibration_used.json',dict(grid=grid,source=source,
        warning='Provisional diagnostic calibration; not an independent measurement' if a.trial_grid else
        'User-supplied calibration; measurement accuracy is not verified by this script'))
    json_write(stamp,expected)
    r.update(status='ok',figure=str(fig))
    return r

def draw_montage(rows,out):
    try:
        from PIL import Image,ImageDraw,ImageFont
    except ImportError as e:
        raise SystemExit('Install Pillow first: python -m pip install pillow') from e
    rows_by_id={r['id']:r for r in rows}
    groups=[g for g in GROUPS if any(vid.startswith(g) for vid in rows_by_id)]
    cols=6;tw,th=360,385;pad=20;header=64;band=45
    group_rows={g:[r for r in rows if r['id'].startswith(g)] for g in groups}
    height=header+pad+sum(band+((len(group_rows[g])+cols-1)//cols)*th+pad for g in groups)
    width=cols*tw+2*pad
    canvas=Image.new('RGB',(width,height),'#f1f3f5');d=ImageDraw.Draw(canvas)
    def font(size,bold=False):
        for name in (('arialbd.ttf','DejaVuSans-Bold.ttf') if bold else ('arial.ttf','DejaVuSans.ttf')):
            try:return ImageFont.truetype(name,size)
            except OSError:pass
        return ImageFont.load_default()
    title=font(29,True);label=font(20,True);small=font(15);note=font(14)
    ok=sum(r['status']=='ok' for r in rows)
    d.text((pad,16),f'Step 5 fixed grid | {ok}/{len(rows)} images | {rows[0]["calibration_source"]}',font=title,fill='#20242a')
    y=header
    for g in groups:
        d.text((pad,y+7),LABELS[g],font=label,fill='#20242a')
        y+=band
        for i,r in enumerate(group_rows[g]):
            x=pad+(i%cols)*tw;ty=y+(i//cols)*th
            d.rounded_rectangle((x+4,ty+4,x+tw-4,ty+th-4),radius=8,fill='white',outline='#d5d9de')
            d.text((x+15,ty+13),r['id'],font=label,fill='#20242a')
            version=r['step3_source'].replace('step3_v3_anchor_recovery','Recovery').replace('step3_v3_anchor','Anchor').replace('step3_v3','V3')
            d.text((x+15,ty+39),f"{version or 'Unknown'}  |  Step3 {r['step3_valid'] or 'N/A'}",font=note,fill='#626a73')
            if r['status']=='ok' and r['figure']:
                try:
                    with Image.open(r['figure']) as im:
                        im=im.convert('RGB');im.thumbnail((tw-30,th-79),Image.Resampling.LANCZOS)
                        canvas.paste(im,(x+(tw-im.width)//2,ty+65+(th-79-im.height)//2))
                except (OSError,ValueError):
                    d.text((x+15,ty+120),'Image unreadable',font=small,fill='#9b3f35')
            else:
                d.text((x+15,ty+120),r['status'].replace('_',' ').upper(),font=small,fill='#9b3f35')
                if r['note']:d.text((x+15,ty+148),r['note'][:39],font=note,fill='#626a73')
        y+=((len(group_rows[g])+cols-1)//cols)*th+pad
    canvas.save(out,format='PNG',optimize=True)

def main():
    a=arguments()
    root=a.root.resolve()
    engine=root/'code'/a.step5_script
    if not engine.is_file():
        raise SystemExit(f'Missing existing Step 5 script: {engine}')
    try:
        grid=validated_grid(TRIAL if a.trial_grid else read_json(a.calibration))
    except (ValueError,KeyError,TypeError,OSError) as e:
        raise SystemExit(f'Invalid calibration: {e}') from e
    source='provisional_trial' if a.trial_grid else 'user_supplied'
    print('[FIXED GRID]',grid,'|',source,flush=True)
    if a.trial_grid:
        print('[WARNING] Trial grid derived from four diagnostic trajectories; not an independent calibration.',flush=True)
    rows=[]
    with tempfile.TemporaryDirectory(prefix='step5_fixed_grid_') as temp:
        path=Path(temp)/'calibration.json'
        json_write(path,grid)
        for vid in sorted(set(a.ids)):
            print(f'[{vid}]',flush=True)
            try:
                r=one(root,vid,a,grid,source,path,engine)
            except (OSError,ValueError) as e:
                r=dict(id=vid,step3_source='',step3_valid='',status='error',figure='',note=str(e),calibration_source=source)
            rows.append(r)
            print(r['status'],r['note'],flush=True)
    out=root/'results'/f'step5_{a.tag}_overview.png'
    out.parent.mkdir(parents=True,exist_ok=True)
    report=out.with_suffix('.csv')
    with report.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    draw_montage(rows,out)
    n=sum(r['status']=='ok' for r in rows)
    print(f'[DONE] {n}/{len(rows)} images | {source}')
    print(out);print(report)
    return 0 if n==len(rows) else 1

if __name__=='__main__':
    raise SystemExit(main())
