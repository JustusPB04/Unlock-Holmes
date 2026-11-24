# -*- coding: utf-8 -*-
"""
overlay.py — 원본 영상 위에 '추적 과정'을 그려서
  (1) 궤적 이미지 1장  (<영상>_track.png)
  (2) 궤적 영상 mp4    (<영상>_track.mp4)
를 만든다.  발표/보고서에서 "이렇게 추적한다"를 보여줄 때 사용.

그리는 것:
  - 노란 사각형 + 꼭짓점 : 검출/추적된 폰 화면 (손에들고면 안쪽 특징점 기반 추적)
  - 초록 점              : 현재 손가락 끝 위치
  - 파란 선              : 지금까지 지나온 궤적

사용법 (윈도우, 파이썬 3.11):
  py -3.11 overlay.py "30도 가만히두고 (8).MOV"
  py -3.11 overlay.py "30도 손에들고 (9).MOV" --mode handheld
  py -3.11 overlay.py "30도 손에들고 (9).MOV" --mode handheld --manual
옵션:
  --mode   stationary(기본) | handheld
  --finger index | thumb  (생략 시 가만히=검지, 손에들고=엄지)
  --manual 첫 프레임에서 손끝을 '클릭'해서 지정 → 그 점을 추적 (MediaPipe 대신)
"""
import argparse, os, sys
import cv2, numpy as np
import core


def _per_frame_quads(frames, mode):
    """프레임별 화면 꼭짓점(이미지 좌표)."""
    if mode == "handheld":
        quads, _ = core.track_phone_quads(frames)
        return quads if quads is not None else [None] * len(frames)
    med = np.median(np.array(frames), axis=0).astype(np.uint8)
    q = core.detect_screen(med)
    return [q] * len(frames)


def pick_point(frame, title="손끝을 클릭하세요 (클릭 후 아무 키)"):
    """첫 프레임을 띄워 사용자가 손끝을 클릭하게 한다. 반환: (x,y)."""
    pt = {}
    disp = frame.copy()
    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt["xy"] = (x, y)
            d = frame.copy()
            cv2.circle(d, (x, y), 8, (0, 255, 0), -1)
            cv2.imshow(title, d)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, disp)
    cv2.setMouseCallback(title, on_mouse)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return pt.get("xy")


def make_overlay(video, mode="stationary", finger=None, manual=False):
    if finger is None:
        finger = "thumb" if mode == "handheld" else "index"
    frames = core.read_frames(video)
    h, w = frames[0].shape[:2]
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30.0

    quads = _per_frame_quads(frames, mode)

    # 손가락 끝(이미지 좌표)
    if manual:
        seed = pick_point(frames[0])
        if seed is None:
            sys.exit("손끝을 클릭하지 않았습니다.")
        fpts = core.track_point_image(frames, seed)
    else:
        fpts = core.finger_image_points_hybrid(frames, finger)   # MediaPipe+광학 하이브리드
    fpts = [(int(p[0]), int(p[1])) if p is not None else None for p in fpts]

    base = os.path.splitext(os.path.basename(video))[0]
    out_mp4, out_png = base + "_track.mp4", base + "_track.png"
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    path, last = [], None
    for i, fr in enumerate(frames):
        vis = fr.copy()
        if quads[i] is not None:
            q = quads[i].astype(int)
            cv2.polylines(vis, [q], True, (0, 220, 220), 2)
            for (x, y) in q:
                cv2.circle(vis, (x, y), 6, (0, 220, 220), -1)
        if fpts[i] is not None:
            path.append(fpts[i])
        for a, b in zip(path, path[1:]):
            cv2.line(vis, a, b, (255, 120, 0), 2)
        if fpts[i] is not None:
            cv2.circle(vis, fpts[i], 8, (0, 255, 0), -1)
            cv2.circle(vis, fpts[i], 8, (0, 120, 0), 2)
        writer.write(vis)
        last = vis
    writer.release()
    if last is not None:
        cv2.imwrite(out_png, last)
    return out_mp4, out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--mode", choices=["stationary", "handheld"], default="stationary")
    ap.add_argument("--finger", choices=["index", "thumb"], default=None)
    ap.add_argument("--manual", action="store_true", help="첫 프레임에서 손끝 클릭 지정")
    args = ap.parse_args()
    if not os.path.exists(args.video):
        sys.exit(f"파일 없음: {args.video}")
    mp4, png = make_overlay(args.video, args.mode, args.finger, args.manual)
    print("궤적 영상 저장:", mp4)
    print("궤적 이미지 저장:", png)


if __name__ == "__main__":
    main()
