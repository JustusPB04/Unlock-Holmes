"""Launch the existing Step3 V4 with frame previews (no original file edits).

Put this file alongside step3_v3_anchor_recovery_v4.py.
Pass the original command-line arguments, including --choose-frame.
"""
from pathlib import Path
import sys



def preview_anchor(src, lo, hi, default, excluded, title):
    """Select an absolute frame; return None when cancelled."""
    import cv2
    lo, hi, default = int(lo), int(hi), int(default)
    forbidden = set(excluded)
    if lo > hi or not any(n not in forbidden for n in range(lo, hi + 1)):
        raise ValueError("No available anchor frame in this interval")
    default = min(hi, max(lo, default))
    if default in forbidden:
        default = min((n for n in range(lo, hi + 1) if n not in forbidden),
                      key=lambda n: abs(n - default))
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")
    # V4 works in stored-pixel coordinates rather than rotation metadata.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    win = "Step3 " + title
    slider = "Frame offset"
    current = None
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1000, 650)
        cv2.createTrackbar(slider, win, default - lo, max(1, hi - lo), lambda _: None)
        shown = None
        while True:
            try:
                if shown is not None and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return None
                pos = min(hi - lo, cv2.getTrackbarPos(slider, win))
                if pos < 0:
                    return None
            except cv2.error:
                return None
            n = lo + pos
            if shown != n:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                ok, frame = cap.read()
                current = n if ok and n not in forbidden else None
                if not ok:
                    import numpy as np
                    frame = np.zeros((350, 900, 3), dtype=np.uint8)
                h, w = frame.shape[:2]
                scale = min(1.0, 1000 / w, 550 / h)
                display = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
                label = f"Frame {n} | range {lo}..{hi} | default {default}"
                help_line = "Enter/Space confirm | A/D +/-1 | Esc/Q cancel"
                if current is None:
                    help_line = "Frame unavailable or already used - choose another"
                cv2.putText(display, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(display, help_line, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, display)
                cv2.setWindowTitle(win, label)
                shown = n
            key = cv2.waitKey(30) & 255
            if key in (27, ord("q"), ord("Q")):
                return None
            if key in (13, 10, 32) and current is not None:
                if min(hi - lo, cv2.getTrackbarPos(slider, win)) == pos:
                    return current
            if key in (ord("a"), ord("A")):
                cv2.setTrackbarPos(slider, win, max(0, pos - 1))
            if key in (ord("d"), ord("D")):
                cv2.setTrackbarPos(slider, win, min(hi - lo, pos + 1))
    finally:
        cap.release()
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass


def patch_source(source):
    """Apply only the two selection changes to the exact shared V4 source."""
    old_initial = (
        "        try:\n"
        "            q,samples,frame=read_anchor(src,fi,path,cfg,w,h)\n"
    )
    new_initial = (
        "        try:\n"
        "            if path is None:\n"
        "                lo=max(start,fi-3,anchor+1 if index==2 else start)\n"
        "                hi=min(end,fi+3,late_anchor-1 if index==1 else end)\n"
        "                fi=_slider_preview(src,lo,hi,fi,anchors,f'Initial anchor {index}/2')\n"
        "                if fi is None: raise KeyboardInterrupt('frame selection cancelled')\n"
        "                if index==1: anchor=fi\n"
        "                else: late_anchor=fi\n"
        "                print(f'[SELECTED INITIAL ANCHOR {index}/2] FRAME {fi}')\n"
        "            q,samples,frame=read_anchor(src,fi,path,cfg,w,h)\n"
    )
    old_additional = (
        "            fi=choose_frame_in_interval(suggested,interval,anchors) if cfg.choose_frame else suggested"
    )
    new_additional = (
        "            fi=(_slider_preview(src,interval[0],interval[1],suggested,anchors,'Additional anchor')\n"
        "                if cfg.choose_frame and suggested is not None and interval is not None\n"
        "                else (choose_frame_in_interval(suggested,interval,anchors) if cfg.choose_frame else suggested))"
    )
    for before, after in ((old_initial, new_initial), (old_additional, new_additional)):
        if source.count(before) != 1:
            raise RuntimeError("V4 source differs from supplied excerpt. Original file was not changed.")
        source = source.replace(before, after, 1)
    return source


def main():
    original = Path(__file__).resolve().with_name("step3_v3_anchor_recovery_v4.py")
    if not original.is_file():
        raise FileNotFoundError(f"Place this launcher beside {original.name}")
    source = patch_source(original.read_text(encoding="utf-8-sig"))
    sys.argv[0] = str(original)
    namespace = globals()
    namespace.update(__file__=str(original), _slider_preview=preview_anchor)
    exec(compile(source, str(original), "exec"), namespace)


if __name__ == "__main__":
    main()
