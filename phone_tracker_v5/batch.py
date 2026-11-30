#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inputs/ 의 모든 영상을 자동 처리하고 outputs/summary.csv 로 성능표를 만든다.
이미 결과가 있는 영상은 건너뛴다(이어하기). GUI 없음 -> 60개도 한 번에.

사용:
  python annotate.py inputs/*.mp4     # (먼저) 각 영상 클릭해서 json 만들기
  python batch.py                     # 전부 처리
  python batch.py --force             # 결과 있어도 다시

파일명 규칙 {각도}_{거치}({번호}).MOV (예: 60_hand(3).MOV) 이면 요약표가 각도/거치별로 묶임.
"""
import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import re
from pathlib import Path

from config import Config
from pipeline import process

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'inputs'
OUT = ROOT / 'outputs'


def parse_name(stem):
    """'60_hand(3)' -> (angle='60', support='hand'). 규칙 안 맞으면 빈값."""
    m = re.match(r'^(\d+)_([A-Za-z]+)', stem)
    return (m.group(1), m.group(2)) if m else ('', '')


def _work(args):
    """워커 프로세스 1개 = 영상 1개. (OpenCV 내부 스레드는 끄고 프로세스 병렬로 돌림)"""
    import cv2
    cv2.setNumThreads(1)
    v, cfg, force = args
    try:
        return v, process(v, cfg, force), None
    except Exception as exc:  # 한 영상 실패해도 나머지는 계속
        return v, None, str(exc)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', type=Path, default=INPUTS)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help='동시에 처리할 영상 수 (기본: CPU코어-1)')
    a = ap.parse_args()

    cfg = Config()

    # Windows는 대소문자 구분이 없어 *.mov 와 *.MOV 가 같은 파일을 두 번 잡음 -> set 으로 중복 제거
    videos = sorted({p for ext in ('*.mp4', '*.mov', '*.avi')
                     for p in glob.glob(str(a.inputs / ext))})
    if not videos:
        raise SystemExit(f'영상이 없음: {a.inputs}')

    OUT.mkdir(exist_ok=True)
    from steps.tracking import _fix_mediapipe_nonascii_path
    _fix_mediapipe_nonascii_path()   # junction 은 워커들이 동시에 만들지 않게 미리 1번만
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_work, (v, cfg, a.force)) for v in videos]
        for i, fut in enumerate(as_completed(futs), 1):
            v, s, err = fut.result()
            stem = Path(v).stem
            print(f'[{i}/{len(videos)}] {stem}' + (f'  [에러] {err}' if err else ''), flush=True)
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

