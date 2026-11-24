# -*- coding: utf-8 -*-
"""
run.py — 영상 하나를 처리해 패턴을 복원하고 3x3 그림을 저장한다.

사용법 (Windows, 파이썬 3.11):
  py -3.11 run.py "30도 가만히두고 (8).MOV"
  py -3.11 run.py "30도 손에들고 (9).MOV" --mode handheld
  py -3.11 run.py "30도 손에들고 (3).MOV" --mode handheld --manual
  py -3.11 run.py "영상.MOV" --mode stationary --finger index --gt 1,2,3,6,9,8,7,4

옵션:
  --mode    stationary(가만히두고, 기본) | handheld(손에들고)
  --finger  index(검지) | thumb(엄지). 생략 시 모드에 맞춰 자동
  --manual  첫 프레임에서 손끝을 클릭해 지정(MediaPipe가 손끝 못 잡을 때)
  --gt      정답 순서(쉼표구분). 주면 일치 여부까지 표시
  --no-180  180도 회전 보정 끄기
  --debug   펴진 궤적+격자 디버그 그림도 저장

결과:  <영상이름>_result.png  (복원된 3×3 패턴 그림)
"""
import argparse, os, sys
import core, visualize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["stationary", "handheld"], default="stationary")
    ap.add_argument("--finger", choices=["index", "thumb"], default=None)
    ap.add_argument("--manual", action="store_true", help="첫 프레임에서 손끝 클릭 지정")
    ap.add_argument("--gt", default=None, help="정답 순서, 예: 1,2,3")
    ap.add_argument("--no-180", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"파일 없음: {args.video}")

    # 수동 지정: 첫 프레임에서 손끝 클릭
    seed = None
    if args.manual:
        import overlay
        frames = core.read_frames(args.video)
        seed = overlay.pick_point(frames[0])
        if seed is None:
            sys.exit("손끝을 클릭하지 않았습니다.")

    res = core.process_video(args.video, mode=args.mode,
                             finger=args.finger, rotate180=not args.no_180,
                             manual_finger=seed)
    seq = res["sequence"]
    print("모드     :", args.mode, "/ 손가락:",
          "수동클릭" if seed else res["finger"])
    print("복원 패턴:", " → ".join(map(str, seq)))

    gt = [int(x) for x in args.gt.split(",")] if args.gt else None
    if gt:
        print("정답     :", " → ".join(map(str, gt)), "→", "일치" if seq == gt else "불일치")

    base = os.path.splitext(os.path.basename(args.video))[0]
    out = base + "_result.png"
    visualize.draw_pattern(seq, out, gt=gt)
    print("그림 저장:", out)
    if args.debug:
        d = base + "_debug.png"
        visualize.draw_debug(res, d)
        print("디버그   :", d)


if __name__ == "__main__":
    main()
