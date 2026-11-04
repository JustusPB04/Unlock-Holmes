import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd
import matplotlib.pyplot as plt
import sys, os
import numpy as np

video_path = sys.argv[1] if len(sys.argv) > 1 else "extract_example.mp4"
model_path = "hand_landmarker.task"
out_csv = video_path.rsplit(".", 1)[0] + "_fingertip.csv"
out_png = video_path.rsplit(".", 1)[0] + "_trajectory.png"

if not os.path.exists(model_path):
    print("hand_landmarker.task 파일이 없어요. 링크에서 받아 같은 폴더에 두세요.")
    sys.exit(1)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
rows = []
frame_no = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int(frame_no / fps * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        tip = result.hand_landmarks[0][8]      # 8번 = 검지 끝
        h, w = frame.shape[:2]
        rows.append({"frame": frame_no, "time_s": frame_no / fps,
                     "x_norm": tip.x, "y_norm": tip.y,
                     "x_px": tip.x * w, "y_px": tip.y * h, "detected": 1})
    else:
        rows.append({"frame": frame_no, "time_s": frame_no / fps,
                     "x_norm": None, "y_norm": None,
                     "x_px": None, "y_px": None, "detected": 0})
    frame_no += 1

cap.release()

df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)

got = df[df["detected"] == 1]
rate = len(got) / len(df) * 100 if len(df) else 0
print(f"총 {len(df)}프레임 중 손 검출 {len(got)}프레임 ({rate:.0f}%)")
print(f"좌표 저장: {out_csv}")

plt.figure(figsize=(5, 8))
pts = got.reset_index(drop=True)
n = len(pts)
for i in range(n - 1):
    plt.plot(pts["x_px"][i:i+2], pts["y_px"][i:i+2],
             color=plt.cm.jet(i / n), linewidth=1)
plt.gca().invert_yaxis()
plt.title(f"Fingertip trajectory ({rate:.0f}% detected)")
plt.xlabel("x (px)"); plt.ylabel("y (px)")
plt.savefig(out_png, dpi=120, bbox_inches="tight")