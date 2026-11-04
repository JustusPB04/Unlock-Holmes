import csv #trajectory.csv를 읽어 손끝 궤적을 그래프로 그려 보는 코드
import matplotlib.pyplot as plt

xs, ys = [], []
with open("trajectory.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        xs.append(float(row["x"]))
        ys.append(float(row["y"]))

plt.plot(xs, ys, marker="o", markersize=3)
plt.gca().invert_yaxis()   # 영상 좌표는 y가 아래로 커져서 뒤집음
plt.title("fingertip trajectory")
plt.xlabel("x")
plt.ylabel("y")
plt.show()