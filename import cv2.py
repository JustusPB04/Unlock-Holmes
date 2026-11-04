import cv2 #책상에 고정한 폰 영상에서 검지 끝(landmark 8) 좌표를 뽑아 trajectory.csv로 저장하는 코드 (첫 테스트용, 한 손만 추적)
import mediapipe as mp
import csv

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture("test2.mp4")   # 영상 파일 이름

rows = []
frame_idx = 0
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        tip = hand.landmark[8]            # 검지 끝
        h, w, _ = frame.shape
        x, y = tip.x * w, tip.y * h
        rows.append([frame_idx, round(x, 1), round(y, 1)])

    frame_idx += 1

cap.release()

# CSV로 저장
with open("trajectory.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "x", "y"])   # 헤더
    writer.writerows(rows)

print(f"총 {len(rows)}개 프레임 저장 완료 → trajectory.csv")
