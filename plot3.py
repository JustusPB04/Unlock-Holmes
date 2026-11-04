import csv #traj3.csv를 읽어 손끝 궤적을 그래프로 그려 보는 코드
import matplotlib.pyplot as plt

xs, ys = [], []
with open("traj3.csv") as f:
    for row in csv.DictReader(f):
        xs.append(float(row["x"]))
        ys.append(float(row["y"]))

plt.plot(xs, ys, marker="o", markersize=3)
plt.gca().invert_yaxis()   # 영상 좌표는 y가 아래로 커져서 뒤집음
plt.title("fingertip trajectory (test3)")
plt.xlabel("x"); plt.ylabel("y")
plt.show()