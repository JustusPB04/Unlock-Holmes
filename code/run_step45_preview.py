"""Run existing Step 4/5 on the recorded experimental dataset and make a contact sheet.

Run from unlock-fin root: python code/run_step45_preview.py
No Step 1/2/3 manual annotations are changed. Results are written to separate
preview folders; each tile records the Step 3 source actually used.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

GROUPS = ('3001','3002','6001','6002')
IDS = [f'{g}{i:02d}' for g in GROUPS for i in range(1,13)]
PREFERRED = ('step3_v3_anchor_recovery_v2','step3_v3_anchor_recovery',
             'step3_v3_anchor','step3_v3')
LABELS = {'3001':'30 deg / Ver1','3002':'30 deg / Ver2',
          '6001':'60 deg / Ver1','6002':'60 deg / Ver2'}

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--ids',nargs='+',default=IDS)
    p.add_argument('--step5-script',default='step5_pattern_infer_v6.py')
    p.add_argument('--step3-dir',default=None,help='Require one Step 3 version for all videos')
    p.add_argument('--tag',default='preview_recovery',help='Separate output suffix')
    p.add_argument('--image-name',default=None,help='Exact Step 5 PNG filename (optional)')
    p.add_argument('--montage-only',action='store_true')
    p.add_argument('--overwrite',action='store_true',help='Rerun existing preview outputs')
    return p.parse_args()

def figure_for(folder, requested=None):
    if requested:
        p=folder/requested
        return p if p.is_file() else None
    for name in ('pattern_graph.png','predicted_pattern.png','pattern.png','pattern_result.png',
                 'inferred_pattern.png','best_pattern.png','pattern_inference.png'):
        p=folder/name
        if p.is_file():return p
    candidates=[p for p in folder.glob('*.png') if 'pattern' in p.stem.lower()
                and not any(w in p.stem.lower() for w in ('turn','compare','comparison','candidate','trajectory','debug'))]
    if len(candidates)==1:return candidates[0]
    return None

def find_video(root,vid):
    for folder in ('input','video'):
        d=root/folder
        if not d.is_dir():continue
        for p in sorted(d.glob(vid+'.*')):
            if p.suffix.lower() in ('.mov','.mp4','.avi'):return p
    return None

def run(cmd):
    print('  >',subprocess.list2cmdline([str(v) for v in cmd]),flush=True)
    return subprocess.run([str(v) for v in cmd]).returncode

def count_valid(p):
    if not p or not p.is_file():return ''
    try:
        with p.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        if not rows:return ''
        n=sum(x.get('status','').lower() in ('anchor','tracked','ok','recovered') for x in rows)
        return f'{n}/{len(rows)}'
    except (OSError,ValueError):
        return ''

def one(root,vid,args):
    base=root/'results'/vid
    s4=base/f'step4_{args.tag}';s5=base/f'step5_{args.tag}'
    result=dict(id=vid,step3_source='',step3_valid='',status='',figure='',note='')
    stamp=s5/'preview_source.json'
    choices=(args.step3_dir,) if args.step3_dir else PREFERRED
    phone=next((base/n/'phone_corners.csv' for n in choices if (base/n/'phone_corners.csv').is_file()),None)
    if phone:
        result.update(step3_source=phone.parent.name,step3_valid=count_valid(phone))
    fig=figure_for(s5,args.image_name)
    if args.montage_only:
        if stamp.is_file():
            try:result.update({k:v for k,v in json.loads(stamp.read_text(encoding='utf-8')).items() if k in ('step3_source','step3_valid')})
            except (ValueError,OSError):pass
        result.update(status='ok' if fig else 'missing_image',figure=str(fig) if fig else '')
        return result
    video=find_video(root,vid)
    meta=base/'step1'/'video_info.json';finger=base/'step2'/'fingertip.csv'
    if not finger.is_file() and (base/'step2'/'finger.csv').is_file():finger=base/'step2'/'finger.csv'
    absent=[name for name,path in [('video',video),('step1',meta),('step2',finger),('step3',phone)] if path is None or not path.is_file()]
    if absent:
        result.update(status='missing_input',note=', '.join(absent));return result
    src=dict(step3_source=phone.parent.name,step3_valid=count_valid(phone),
             step5_script=args.step5_script,phone_mtime_ns=phone.stat().st_mtime_ns,
             finger_mtime_ns=finger.stat().st_mtime_ns,meta_mtime_ns=meta.stat().st_mtime_ns,
             video_mtime_ns=video.stat().st_mtime_ns)
    existing=None
    if stamp.is_file():
        try:existing=json.loads(stamp.read_text(encoding='utf-8'))
        except (OSError,ValueError):pass
    if fig and existing==src and not args.overwrite:
        result.update(status='ok',figure=str(fig),note='reused matching preview');return result
    if (s4.exists() or s5.exists()) and not args.overwrite:
        result.update(status='needs_overwrite',note='preview folder exists without matching completed source; rerun with --overwrite or another --tag');return result
    s4.mkdir(parents=True,exist_ok=True);s5.mkdir(parents=True,exist_ok=True)
    # Existing outputs in preview folders can be regenerated only with explicit --overwrite.
    traj=s4/'screen_trajectory.csv'
    code=root/'code'
    status=run([sys.executable,code/'step4.py','--video',video,'--meta',meta,'--finger',finger,'--phone',phone,'--out',s4])
    if status!=0 or not traj.is_file():
        result.update(status='step4_failed',note=f'exit={status}');return result
    status=run([sys.executable,code/args.step5_script,'--input',traj,'--out',s5])
    if status!=0:
        result.update(status='step5_failed',note=f'exit={status}');return result
    fig=figure_for(s5,args.image_name)
    if fig is None:
        result.update(status='missing_image',note='PNG files: '+', '.join(p.name for p in s5.glob('*.png')));return result
    stamp.write_text(json.dumps(src,indent=2),encoding='utf-8')
    result.update(status='ok',figure=str(fig));return result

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
    d.text((pad,16),f'Step 5 experiment overview | {ok}/{len(rows)} images available',font=title,fill='#20242a')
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
    a=arguments();root=a.root.resolve()
    if any(vid not in IDS for vid in a.ids):raise SystemExit('Use numeric video IDs from the 48-video experiment.')
    if not a.tag.replace('_','').replace('-','').isalnum():raise SystemExit('Tag must be alphanumeric with underscore/hyphen only')
    if not a.montage_only:
        for script in ('step4.py',a.step5_script):
            if not (root/'code'/script).is_file():raise SystemExit(f'Missing: {root/"code"/script}')
    rows=[]
    for vid in sorted(set(a.ids)):
        print(f'[{vid}]',flush=True)
        result=one(root,vid,a);rows.append(result);print(result['status'],result['note'],flush=True)
    out=root/'results'/f'step5_{a.tag}_overview.png'
    out.parent.mkdir(parents=True,exist_ok=True)
    report=out.with_suffix('.csv')
    with report.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    draw_montage(rows,out)
    print(f'\n[DONE] {sum(r["status"]=="ok" for r in rows)}/{len(rows)} images')
    print(out); print(report)
if __name__=='__main__':
    main()
