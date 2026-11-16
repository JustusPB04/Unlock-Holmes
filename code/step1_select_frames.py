"""UnlockHolmes Step 1: choose an independent anchor frame and clip range, no tracking.

Only dependency: opencv-python. Run --help for all options.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2


WINDOW = "UnlockHolmes Step1 - frame selector"


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect an MP4 and save an anchor frame and analysis interval.")
    parser.add_argument("--video", required=True, type=Path, help="Input video, e.g. 110901.mp4")
    parser.add_argument("--out", type=Path, default=Path("results") / "step1", help="Output directory")
    parser.add_argument("--no-gui", action="store_true", help="Select frames without an OpenCV window")
    parser.add_argument("--anchor", type=int, default=None, help="Anchor frame index, zero-based")
    parser.add_argument("--start", type=int, default=None, help="First frame of analysis, inclusive")
    parser.add_argument("--end", type=int, default=None, help="Last frame of analysis, inclusive")
    parser.add_argument("--max-width", type=int, default=1100, help="Maximum preview width")
    return parser.parse_args()


def read_frame(cap: cv2.VideoCapture, index: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Cannot read frame {index}. Check video integrity and indexing.")
    return frame


def fmt_time(frame: int, fps: float) -> str:
    seconds = frame / fps
    return f"{int(seconds // 60):02d}:{seconds % 60:06.3f}"


def choose_gui(cap, total, fps, width, max_width, anchor, start, end):
    selected = {"index": anchor, "start": start, "end": end, "anchor": anchor}
    latest = {"frame": None, "index": -1}
    max_index = total - 1
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    # Trackbar callback is deliberately passive; main loop reads the position.
    cv2.createTrackbar("Frame", WINDOW, anchor, max_index, lambda _value: None)
    print("\n[Keys] A=anchor, S=start, E=end, Left/Right(or J/L)=+-1, [ / ]=+-10, Enter/W=save, Q=quit")
    print("Drag the 'Frame' slider to preview another frame.")
    while True:
        index = cv2.getTrackbarPos("Frame", WINDOW)
        if latest["index"] != index:
            latest["frame"] = read_frame(cap, index)
            latest["index"] = index
        frame = latest["frame"].copy()
        scale = min(1.0, max_width / width)
        if scale < 1:
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
        panel = cv2.copyMakeBorder(frame, 0, 122, 0, 0, cv2.BORDER_CONSTANT, value=(27, 27, 27))
        lines = [
            f"FRAME {index}/{max_index}  ({fmt_time(index, fps)}) | FPS {fps:.3f}",
            f"A anchor: {selected['anchor']}   S start: {selected['start']}   E end: {selected['end']}",
            "A / S / E: mark  |  J/L: 1 frame  |  [ / ]: 10 frames  |  ENTER or W: save  |  Q: quit",
            "Anchor may be OUTSIDE S-E range; only S <= E is required.",
        ]
        y0 = panel.shape[0] - 96
        for n, line in enumerate(lines):
            cv2.putText(panel, line, (12, y0 + 27 * n), cv2.FONT_HERSHEY_SIMPLEX,
                        0.53, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, panel)
        key = cv2.waitKeyEx(45)
        if key in (ord('a'), ord('A')):
            selected['anchor'] = index
            print(f"Anchor -> {index} ({fmt_time(index, fps)})")
        elif key in (ord('s'), ord('S')):
            selected['start'] = index
            print(f"Start  -> {index} ({fmt_time(index, fps)})")
        elif key in (ord('e'), ord('E')):
            selected['end'] = index
            print(f"End    -> {index} ({fmt_time(index, fps)})")
        elif key in (ord('j'), ord('J'), 2424832, 81):  # left arrow, Windows/Linux
            cv2.setTrackbarPos("Frame", WINDOW, max(0, index-1))
        elif key in (ord('l'), ord('L'), 2555904, 83):  # right arrow
            cv2.setTrackbarPos("Frame", WINDOW, min(max_index, index+1))
        elif key == ord('['):
            cv2.setTrackbarPos("Frame", WINDOW, max(0, index-10))
        elif key == ord(']'):
            cv2.setTrackbarPos("Frame", WINDOW, min(max_index, index+10))
        elif key in (13, 10, ord('w'), ord('W')):
            if selected['start'] > selected['end']:
                print("[WARN] Start must be <= end. Set S and E again.")
                continue
            return selected['anchor'], selected['start'], selected['end']
        elif key in (27, ord('q'), ord('Q')):
            raise KeyboardInterrupt("Selection cancelled; nothing saved")
        # On X button closure, gracefully stop.
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt("Window closed; nothing saved")
        except cv2.error:
            raise KeyboardInterrupt("Window closed; nothing saved")


def main():
    args = parse_args()
    if not args.video.is_file():
        raise SystemExit(f"[ERROR] Video file not found: {args.video.resolve()}")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open video: {args.video.resolve()}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or total < 1 or width < 1 or height < 1:
            raise RuntimeError("Invalid video metadata (fps, frame count, width or height).")
        anchor = args.anchor if args.anchor is not None else 0
        start = args.start if args.start is not None else 0
        end = args.end if args.end is not None else total-1
        print(f"VIDEO: {args.video.resolve()}")
        print(f"FPS={fps:.3f}, frames={total}, resolution={width}x{height}, duration~{total/fps:.2f}s")
        if not (0 <= start <= end < total):
            raise ValueError(f"Bad range: start={start}, end={end}. Must be 0 <= start <= end < {total}.")
        if not (0 <= anchor < total):
            raise ValueError(f"Bad anchor: {anchor}; must be within [0, {total-1}].")
        if not args.no_gui:
            try:
                anchor, start, end = choose_gui(cap, total, fps, width, args.max_width, anchor, start, end)
            finally:
                cv2.destroyAllWindows()
        frame = read_frame(cap, anchor)
        args.out.mkdir(parents=True, exist_ok=True)
        anchor_path = args.out / "anchor.jpg"
        json_path = args.out / "video_info.json"
        if not cv2.imwrite(str(anchor_path), frame):
            raise RuntimeError(f"Cannot write anchor image: {anchor_path}")
        info = {
            "source_video": str(args.video.resolve()),
            "fps": fps,
            "frame_count": total,
            "width": width,
            "height": height,
            "frame_index_base": 0,
            "end_inclusive": True,
            "anchor_frame": anchor,
            "start_frame": start,
            "end_frame": end,
            "anchor_time_sec": round(anchor / fps, 4),
            "start_time_sec": round(start / fps, 4),
            "end_time_sec": round(end / fps, 4),
        }
        json_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[SAVED]")
        print(f"  {anchor_path.resolve()}")
        print(f"  {json_path.resolve()}")
        print(f"  Anchor={anchor}, Start={start}, End={end} (all 0-based)")
    except KeyboardInterrupt as exc:
        print(f"\n[CANCELLED] {exc}")
        return 1
    except cv2.error as exc:
        print(f"[ERROR] OpenCV window unavailable: {exc}", file=sys.stderr)
        print("Try --no-gui --anchor 10 --start 0 --end 60", file=sys.stderr)
        return 1
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
