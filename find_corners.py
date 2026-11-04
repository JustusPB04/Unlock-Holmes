import cv2 #영상 첫 프레임을 띄워 폰 화면 네 꼭짓점을 마우스로 클릭해 좌표를 얻는 코드 (homography 준비용), 수동으로 직접 찍는 거

cap = cv2.VideoCapture("test2.mp4")
ok, frame = cap.read()
cap.release()

points = []
def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"{len(points)}번째 점: ({x}, {y})")
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("click 4 corners", frame)

cv2.imshow("click 4 corners", frame)
cv2.setMouseCallback("click 4 corners", on_click)
print("폰 화면 네 꼭짓점을 순서대로 클릭하세요: 좌상 → 우상 → 우하 → 좌하")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("네 점:", points)