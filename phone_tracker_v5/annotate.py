#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""사람이 클릭하는 유일한 단계. 영상 첫 프레임에서 손끝 1점 + 폰 모서리 4점(TL,TR,BR,BL)을
클릭해서 annotations/<영상이름>.json 에 저장한다. 그러면 batch.py가 클릭 없이 전부 처리.

사용:
  python annotate.py inputs/30_hand_01.mp4            # 이 영상 클릭
  python annotate.py inputs/60_chair_02.mp4 --same-as 60_chair_01   # 폰 고정이면 모서리 재사용
  python annotate.py inputs/*.mp4                      # 여러 개 연속으로 (이미 있으면 건너뜀)
클릭 중: ENTER=확정, R=리셋, ESC=취소
"""
import argparse
import glob
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
ANNOT = ROOT / 'annotations'


def click_points(frame, title, count):
    h, w = frame.shape[:2]
    scale = min(3.0, 1400.0 / max(h, w))
    size = (round(w * scale), round(h * scale))
    pts = []

    def on_click(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < count:
            pts.append((x / scale, y / scale))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_click)
    while True:
        shown = cv2.resize(frame, size)
        for i, (x, y) in enumerate(pts):
            p = (round(x * scale), round(y * scale))
            cv2.circle(shown, p, 4, (255, 0, 255), -1)
            cv2.putText(shown, str(i + 1), (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2)
        cv2.putText(shown, f'{title}  {len(pts)}/{count}  ENTER/R/ESC',
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(title, shown)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10, 32) and len(pts) == count:
            cv2.destroyWindow(title)
            return pts
        if k in (ord('r'), ord('R')):
            pts.clear()
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit('취소됨')


def read_frame(video, idx):
    cap = cv2.VideoCapture(str(video))
    if idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f'프레임을 읽을 수 없음: {video}')
    return frame


def annotate_one(video, frame_idx, same_as, overwrite):
    ANNOT.mkdir(exist_ok=True)
    stem = Path(video).stem
    out = ANNOT / f'{stem}.json'
    if out.is_file() and not overwrite:
        print(f'[건너뜀] {stem} (이미 있음, 다시 하려면 --overwrite)')
        return
    frame = read_frame(video, frame_idx)
    finger = click_points(frame, 'click FINGERTIP', 1)[0]
    if same_as:
        src = ANNOT / f'{same_as}.json'
        if not src.is_file():
            raise SystemExit(f'--same-as 원본 없음: {src}')
        corners = json.loads(src.read_text(encoding='utf-8'))['corners']
        print(f'[재사용] 모서리를 {same_as} 에서 가져옴')
    else:
        corners = click_points(frame, 'SCREEN corners TL,TR,BR,BL', 4)
    out.write_text(json.dumps(
        {'video': Path(video).name, 'seed_frame': frame_idx,
         'seed': finger, 'corners': corners}, indent=2), encoding='utf-8')
    print(f'[저장] {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+', help='영상 경로 (와일드카드 가능)')
    ap.add_argument('--frame', type=int, default=0, help='클릭할 프레임 번호 (기본 0)')
    ap.add_argument('--same-as', help='모서리를 재사용할 다른 영상의 stem (폰 고정일 때)')
    ap.add_argument('--overwrite', action='store_true', help='이미 있어도 다시 클릭')
    a = ap.parse_args()
    paths = [p for pat in a.videos for p in glob.glob(pat)]
    if not paths:
        raise SystemExit('영상을 찾을 수 없음')
    for v in sorted(paths):
        annotate_one(v, a.frame, a.same_as, a.overwrite)


if __name__ == '__main__':
    main()
