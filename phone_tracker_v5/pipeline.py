#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""영상 1개를 annotation(json) 기반으로 추적. GUI 없음.

사용:
  python pipeline.py inputs/30_hand_01.mp4
결과: outputs/30_hand_01/ 에 fingertip.csv, trajectory.png, tracked.mp4
annotation 이 없으면 먼저 annotate.py 로 클릭해 두어야 함.

* 여기서 끝나는 건 손끝의 '화면 기준 좌표'까지. 그 뒤 격자 매칭/패턴 예측(기존 step03~05)은
  fingertip.csv 의 finger_x_screen_ratio, finger_y_screen_ratio 를 입력으로 이어 붙이면 됨.
"""
import argparse
import json
from pathlib import Path

from config import Config
from steps.tracking import run as run_tracking

ROOT = Path(__file__).resolve().parent
ANNOT = ROOT / 'annotations'
OUT = ROOT / 'outputs'


def process(video, cfg=None, force=False):
    video = Path(video)
    stem = video.stem
    out_dir = OUT / stem
    if (out_dir / 'fingertip.csv').is_file() and not force:
        print(f'[건너뜀] {stem} (결과 있음, 다시 하려면 --force)')
        return None
    ann_path = ANNOT / f'{stem}.json'
    if not ann_path.is_file():
        print(f'[경고] annotation 없음: {ann_path}  (annotate.py 먼저)')
        return None
    ann = json.loads(ann_path.read_text(encoding='utf-8'))
    summary = run_tracking(video, ann['seed'], ann['corners'], out_dir,
                           cfg=cfg or Config(),
                           start=ann.get('start'), end=ann.get('end'))
    print(f"[완료] {stem}: phone {summary['phone_ok']}/{summary['frames']} "
          f"({summary['phone_ok_ratio']*100:.0f}%), hold {summary['hold']}, "
          f"가려짐모드 {summary['affine']}, 평균cc {summary['mean_cc']}, finger {summary['finger_ok']}/{summary['frames']}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', type=Path)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-video', action='store_true', help='tracked.mp4 저장 안 함 (속도)')
    a = ap.parse_args()
    cfg = Config()
    if a.no_video:
        cfg.render_video = False
    process(a.video, cfg, a.force)


if __name__ == '__main__':
    main()
