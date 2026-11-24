#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inputs/ 의 모든 영상을 자동 처리하고 outputs/summary.csv 로 성능표를 만든다.
이미 결과가 있는 영상은 건너뛴다(이어하기). GUI 없음 -> 60개도 한 번에.

사용:
  python annotate.py inputs/*.mp4     # (먼저) 각 영상 클릭해서 json 만들기
  python batch.py                     # 전부 처리
  python batch.py --no-video          # tracked.mp4 생략 (빠름)
  python batch.py --force             # 결과 있어도 다시

파일명 규칙 {각도}_{거치}_{번호}.mp4 (예: 60_hand_03.mp4) 이면 요약표가 각도/거치별로 묶임.
"""
import argparse
import csv
import glob
from pathlib import Path

from config import Config
from pipeline import process

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'inputs'
OUT = ROOT / 'outputs'


def parse_name(stem):
    """'60_hand_03' -> (angle='60', support='hand'). 규칙 안 맞으면 빈값."""
    parts = stem.split('_')
    angle = parts[0] if parts and parts[0].isdigit() else ''
    support = parts[1] if len(parts) > 1 else ''
    return angle, support


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', type=Path, default=INPUTS)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()

    cfg = Config()
    if a.no_video:
        cfg.render_video = False

    videos = sorted(p for ext in ('*.mp4', '*.mov', '*.avi', '*.MP4', '*.MOV')
                    for p in glob.glob(str(a.inputs / ext)))
    if not videos:
        raise SystemExit(f'영상이 없음: {a.inputs}')

    OUT.mkdir(exist_ok=True)
    rows = []
    for i, v in enumerate(videos, 1):
        stem = Path(v).stem
        print(f'\n=== [{i}/{len(videos)}] {stem} ===')
        try:
            s = process(v, cfg, a.force)
        except Exception as exc:  # 한 영상 실패해도 나머지는 계속
            print(f'[에러] {stem}: {exc}')
            s = None
        angle, support = parse_name(stem)
        if s:
            rows.append([stem, angle, support, s['frames'], s['phone_ok'],
                         s['phone_ok_ratio'], s['finger_ok'], s['hold'], s['affine'], s['mean_cc']])

    # 요약표 저장 (angle, support 순 정렬)
    rows.sort(key=lambda r: (r[1], r[2], r[0]))
    with (OUT / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['video', 'angle', 'support', 'frames', 'phone_ok',
                    'phone_ok_ratio', 'finger_ok', 'hold', 'occluded_mode', 'mean_cc'])
        w.writerows(rows)

    # 각도별 평균 추적 성공률 (화면 출력)
    print('\n=== 각도별 폰 추적 성공률 ===')
    by_angle = {}
    for r in rows:
        by_angle.setdefault(r[1], []).append(r[5])
    for angle in sorted(by_angle):
        vals = by_angle[angle]
        print(f'  {angle or "?"}도: 평균 {sum(vals)/len(vals)*100:.1f}%  ({len(vals)}개)')
    print(f'\n요약표: {OUT / "summary.csv"}')


if __name__ == '__main__':
    main()
