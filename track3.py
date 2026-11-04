import cv2, mediapipe as mp, csv #손에 든 폰 영상(두 손 등장)에서 이전 점과 가장 가까운 손끝을 이어가며 그리는 손 하나만 추적해 traj3.csv로 저장하는 코드, 자동으로 찍어주는 거
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5)

cap = cv2.VideoCapture("test3.mp4")
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 프레임마다 검지 끝 후보를 전부 모은다
per_frame = []
while True:
    ok, fr = cap.read()
    if not ok: break
    res = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    tips = []
    if res.multi_hand_landmarks:
        for lm in res.multi_hand_landmarks:
            t = lm.landmark[8]
            tips.append((t.x*w, t.y*h))
    per_frame.append(tips)
cap.release()

# 이전 점과 가장 가까운 손끝을 이어가며 한 손가락만 추적
rows = []
prev = None
for fi, tips in enumerate(per_frame):
    if not tips: continue
    if prev is None:
        # 시작점: 가장 위(y 작은) = 그리는 손가락으로 가정
        cur = min(tips, key=lambda p: p[1])
    else:
        # 직전 점과 가장 가까운 손끝 선택
        cur = min(tips, key=lambda p: (p[0]-prev[0])**2 + (p[1]-prev[1])**2)
    rows.append([fi, round(cur[0],1), round(cur[1],1)])
    prev = cur

with open("traj3.csv","w",newline="") as f:
    wr = csv.writer(f); wr.writerow(["frame","x","y"])
    wr.writerows(rows)
print("저장 완료:", len(rows), "프레임 (프레임당 1점)")