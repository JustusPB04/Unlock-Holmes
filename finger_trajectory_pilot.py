"""MediaPipe fingertip tracking pilot (video -> annotated MP4, CSV, trajectory PNG).

Usage:
    python finger_trajectory_pilot.py input.mp4

Use only videos recorded with participants' permission and test gestures.
This script extracts trajectories; it does not infer unlock patterns.
"""

import argparse
import csv
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
TIP_INDEX = 8  # index fingertip landmark
MIN_MODEL_SIZE = 1_000_000


def get_model(model_path: Path) -> bytes:
    """Read/download model bytes to avoid non-ASCII model paths on Windows."""
    if not model_path.exists() or model_path.stat().st_size < MIN_MODEL_SIZE:
        print("Downloading MediaPipe Hand Landmarker model...")
        tmp = model_path.with_suffix(".download")
        try:
            urlretrieve(MODEL_URL, tmp)
            if tmp.stat().st_size < MIN_MODEL_SIZE:
                raise RuntimeError("The download looks incomplete or is not a model file")
            tmp.replace(model_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Model download failed. Download manually:\n{MODEL_URL}")
    data = model_path.read_bytes()
    print(f"Model loaded: {len(data):,} bytes")
    return data


def open_video(video_path: Path, tmpdir: Path):
    """Try original path, then ASCII temp copy for OpenCV Windows path issues."""
    cap = cv2.VideoCapture(str(video_path))
    cap.release()
    safe_input = tmpdir / f"input{video_path.suffix.lower()}"
    print("Copying source video to an ASCII-only temporary path for Windows compatibility...")
    shutil.copy2(video_path, safe_input)
    cap = cv2.VideoCapture(str(safe_input))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open input video: {video_path}")
    return cap


def save_plot(rows, output: Path):
    xs = np.array([r[3] if r[3] is not None else np.nan for r in rows])
    ys = np.array([r[4] if r[4] is not None else np.nan for r in rows])
    fig, ax = plt.subplots(figsize=(7, 6))
    valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if len(valid):
        ax.plot(xs, ys, "-o", linewidth=1.2, markersize=2, label="Index fingertip")
        ax.scatter(xs[valid[0]], ys[valid[0]], s=75, label="Start")
        ax.scatter(xs[valid[-1]], ys[valid[-1]], s=80, marker="x", label="End")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No fingertip detected", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_title("Raw fingertip trajectory")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.invert_yaxis()  # match the image's top-left origin
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path, help="MP4/AVI video path")
    args = parser.parse_args()
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Input video does not exist: {video_path}")

    model_path = Path(__file__).resolve().with_name("hand_landmarker.task")
    model_data = get_model(model_path)

    output_dir = video_path.parent / f"{video_path.stem}_results"
    output_dir.mkdir(exist_ok=True)
    out_video = output_dir / "tracked.mp4"
    out_csv = output_dir / "fingertip.csv"
    out_plot = output_dir / "trajectory.png"

    # Use bytes instead of model_asset_path to avoid Korean-folder issues.
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_data),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows = []
    trails = []
    previous = None
    detected_count = 0
    frame_count = 0
    last_timestamp = -1

    # VideoWriter may not handle non-ASCII output paths on some Windows builds.
    with tempfile.TemporaryDirectory(prefix="fingertip_") as temporary:
        temp_dir = Path(temporary)
        temp_video = temp_dir / "tracked.mp4"
        cap = open_video(video_path, temp_dir)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Could not get input video dimensions")

        writer = None
        try:
            # Initialize MediaPipe first: do not create an empty, broken MP4.
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
                print("MediaPipe initialized. Processing video frames...")
                writer = cv2.VideoWriter(
                    str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError("MP4 writer failed. Check OpenCV codec support")

                while True:
                    success, frame = cap.read()
                    if not success:
                        break
                    time_ms = max(round(frame_count * 1000 / fps), last_timestamp + 1)
                    last_timestamp = time_ms
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb)
                    )
                    detection = detector.detect_for_video(image, time_ms)

                    x_px = y_px = x_norm = y_norm = None
                    if detection.hand_landmarks:
                        tip = detection.hand_landmarks[0][TIP_INDEX]
                        x_norm, y_norm = float(tip.x), float(tip.y)
                        x_px = round(x_norm * width, 2)
                        y_px = round(y_norm * height, 2)
                        current = (round(x_px), round(y_px))
                        if previous is None:
                            trails.append([current])
                        else:
                            trails[-1].append(current)
                        previous = current
                        detected_count += 1
                    else:
                        previous = None

                    rows.append([frame_count, round(frame_count / fps, 4),
                                 int(x_px is not None), x_px, y_px, x_norm, y_norm])

                    for stroke in trails:
                        if len(stroke) > 1:
                            cv2.polylines(frame, [np.asarray(stroke, dtype=np.int32)],
                                          False, (0, 255, 0), 2, cv2.LINE_AA)
                    if previous is not None:
                        cv2.circle(frame, previous, 6, (0, 0, 255), -1)
                    cv2.putText(frame, f"Frame {frame_count} | Tip: "
                                f"{'YES' if previous is not None else 'NO'}",
                                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2, cv2.LINE_AA)
                    writer.write(frame)
                    frame_count += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if frame_count == 0:
            raise RuntimeError("No readable frames in input.mp4")
        if not temp_video.exists() or temp_video.stat().st_size == 0:
            raise RuntimeError("Annotated video could not be saved")
        shutil.copy2(temp_video, out_video)

    with out_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
        table = csv.writer(csv_file)
        table.writerow(["frame", "time_s", "detected", "x_px", "y_px", "x_norm", "y_norm"])
        table.writerows(rows)
    save_plot(rows, out_plot)

    print(f"\nProcessed: {frame_count} frames ({width}x{height}, {fps:.2f} FPS)")
    print(f"Fingertip detected: {detected_count}/{frame_count} "
          f"({100 * detected_count / frame_count:.1f}%)")
    print(f"Output folder: {output_dir}")
    for path in (out_video, out_csv, out_plot):
        print(f"  {path.name} ({path.stat().st_size:,} bytes)")
    print("Tip: trim the video to only the gesture for a cleaner trajectory.")


if __name__ == "__main__":
    main()
