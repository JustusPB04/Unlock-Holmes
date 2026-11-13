#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the five independent stages on your own, consented test gesture video.

Example:
    python run_pipeline.py --video inputs/input.mp4 --anchor-frame 7 --start-frame 0 --end-frame 55

Reuse tracked fingertip CSV:
    python run_pipeline.py --video inputs/input.mp4 --existing-tracking "D:\\...\\input_results_v4" --start-frame 0 --end-frame 55

Re-output final prediction without reprocessing:
    python run_pipeline.py --video inputs/input.mp4 --reuse-analysis
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from steps.step02_homography.homography import run as run_homography
from steps.step03_trajectory.trajectory import run as run_trajectory
from steps.step04_grid_matching.grid_matching import run as run_grid
from steps.step05_pattern.pattern_prediction import run as run_pattern

ROOT=Path(__file__).resolve().parent
TRACKER=ROOT/'steps'/'step01_tracking'/'tracking.py'


def stage_dirs(root,stem):
    base=root/stem
    dirs=[base/f'step{i:02d}_{name}' for i,name in enumerate(
        ['tracking','homography','trajectory','grid_matching','pattern'],start=1)]
    for d in dirs:d.mkdir(parents=True,exist_ok=True)
    return dirs


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video',type=Path,required=True,help='original test video')
    ap.add_argument('--out-root',type=Path,default=ROOT/'outputs')
    ap.add_argument('--anchor-frame',type=int,default=7,help='Step 1 manual fingertip seed frame')
    ap.add_argument('--seed',nargs=2,type=float,metavar=('X','Y'),help='Step 1 manual seed without GUI')
    ap.add_argument('--existing-tracking',type=Path,help='v4 result folder or fingertip.csv')
    ap.add_argument('--reuse-tracking',action='store_true',help='reuse outputs/VIDEO/step01_tracking/fingertip.csv')
    ap.add_argument('--reuse-analysis',action='store_true',help='only rerun Step 5 from prior Step 4 results')
    ap.add_argument('--start-frame',type=int,default=None,help='first actual gesture frame, inclusive')
    ap.add_argument('--end-frame',type=int,default=None,help='last actual gesture frame, inclusive')
    ap.add_argument('--keyframes',type=str,default=None,help='phone corner frame indices e.g. 0,15,35,55')
    ap.add_argument('--corners-json',type=Path,help='reuse annotated phone corners from the same video')
    ap.add_argument('--calibrate-grid',action='store_true',help='click four outer pattern dot centers (requires visible dots)')
    ap.add_argument('--grid-calibration',type=Path,help='reuse actual grid calibration from same device/UI')
    ap.add_argument('--calibration-frame',type=int,default=None,help='frame containing visible grid dots')
    ap.add_argument('--screen-aspect',type=float,default=.46,help='screen width/height for smoothing and geometric prior')
    ap.add_argument('--grid-center-x',type=float,default=.5)
    ap.add_argument('--grid-center-y',type=float,default=.58)
    ap.add_argument('--spacing-x',type=float,default=.27)
    ap.add_argument('--hit-radius',type=float,default=.32)
    ap.add_argument('--max-jump',type=float,default=75.,help='cut raw tracking gaps (pixels/frame)')
    ap.add_argument('--median-window',type=int,choices=[1,3,5,7],default=3)
    ap.add_argument('--rdp-epsilon',type=float,default=.015)
    ap.add_argument('--ground-truth',type=str,default=None,help='optional known test sequence, evaluation only')
    ap.add_argument('--no-render-video',action='store_true',help='skip Step 2 framewise_overlay.mp4')
    a=ap.parse_args()
    video=a.video.expanduser().resolve()
    if not video.is_file():ap.error(f'Video not found: {video}')
    if a.start_frame is not None and a.end_frame is not None and a.start_frame>a.end_frame:
        ap.error('start-frame must be <= end-frame')
    if a.calibrate_grid and a.grid_calibration:ap.error('Cannot combine --calibrate-grid and --grid-calibration')
    if a.existing_tracking and a.reuse_tracking:ap.error('Choose --existing-tracking or --reuse-tracking')
    if a.screen_aspect<=0:ap.error('screen-aspect must be positive')

    s1,s2,s3,s4,s5=stage_dirs(a.out_root.expanduser().resolve(),video.stem)
    if not a.reuse_analysis:
        if a.existing_tracking:
            source=a.existing_tracking.expanduser().resolve()
            source=source/'fingertip.csv' if source.is_dir() else source
            if not source.is_file():ap.error(f'Tracking CSV not found: {source}')
            if source.resolve()!=(s1/'fingertip.csv').resolve():shutil.copy2(source,s1/'fingertip.csv')
            for name in ('tracked.mp4','trajectory.png'):
                companion=source.parent/name
                if companion.is_file() and companion.resolve()!=(s1/name).resolve():
                    shutil.copy2(companion,s1/name)
            print('[STEP 1] reused existing fingertip.csv',flush=True)
        elif a.reuse_tracking:
            if not (s1/'fingertip.csv').is_file():ap.error('No existing Step 1 output to reuse')
            print('[STEP 1] reused previous Step 1 data',flush=True)
        else:
            cmd=[sys.executable,str(TRACKER),str(video),'--anchor-frame',str(a.anchor_frame),'--out',str(s1)]
            cmd += ['--seed',*map(str,a.seed)] if a.seed else ['--pick-tip']
            print('[STEP 1] executing optical-flow tracker',flush=True)
            subprocess.run(cmd,check=True,cwd=ROOT)
        run_homography(s1/'fingertip.csv',video,s2,start=a.start_frame,end=a.end_frame,
                       keyframes=a.keyframes,
                       corners_json=a.corners_json.expanduser().resolve() if a.corners_json else None,
                       no_render_video=a.no_render_video,screen_aspect=a.screen_aspect)
        run_trajectory(s2/'normalized_trajectory.csv',s3,start=a.start_frame,end=a.end_frame,
                       max_jump=a.max_jump,median_window=a.median_window,rdp_epsilon=a.rdp_epsilon,
                       screen_aspect=a.screen_aspect)
        run_grid(s3,s2,s4,video=video,
                 grid_calibration=a.grid_calibration.expanduser().resolve() if a.grid_calibration else None,
                 calibrate_grid=a.calibrate_grid,calibration_frame=a.calibration_frame,
                 screen_aspect=a.screen_aspect,grid_center_x=a.grid_center_x,
                 grid_center_y=a.grid_center_y,spacing_x=a.spacing_x,hit_radius=a.hit_radius)
    else:
        if not (s4/'summary.json').is_file() or not (s4/'grid_hypotheses.csv').is_file():
            ap.error('--reuse-analysis needs prior outputs/VIDEO/step04_grid_matching/ results')
        print('[REUSE] Steps 1-4 unchanged, running final step only',flush=True)
    final=run_pattern(s4,s5,ground_truth=a.ground_truth)
    print('\nDone. Step outputs:',s1.parent,flush=True)
    print('Final pattern:',s5/'final_prediction.txt',flush=True)
    if final['warnings']:print('Interpret with caution: tracking/parallax/calibration uncertainty remains.')


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,FileNotFoundError,subprocess.CalledProcessError) as exc:
        raise SystemExit(f'ERROR: {exc}')
