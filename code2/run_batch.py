# -*- coding: utf-8 -*-
"""
run_batch.py — 폴더 안의 40개 영상을 모두 처리해
  (1) 정확도 표(batch_results.csv)
  (2) 각 영상의 패턴 그림을  결과이미지/  폴더에 저장
  (3) 40개를 한 장에 모은  전체결과.png
를 만든다.

파일 이름 규칙:  "<조건> (<패턴번호>).MOV"
  조건: 30도 가만히두고 / 30도 손에들고 / 60도 가만히두고 / 60도 손에들고
  번호: 1~10

사용법:
  py -3.11 run_batch.py "C:\\Users\\gyu20\\Downloads\\정관기 영상"
"""
import os, sys, csv, glob
import core, visualize

GT = {1: [1, 2, 3], 2: [3, 6, 9], 3: [1, 4, 7, 8], 4: [1, 5, 9], 5: [1, 2, 3, 5, 7],
      6: [3, 6, 9, 8, 7], 7: [1, 5, 3], 8: [1, 2, 3, 6, 9, 8, 7, 4],
      9: [1, 2, 3, 6, 5, 4, 7, 8], 10: [1, 2, 5, 7, 8, 9]}
NAME = {1: "E1 가로", 2: "E2 세로", 3: "E3 L", 4: "M1 대각", 5: "M2 Z",
        6: "M3 역L", 7: "M4 V", 8: "H1 외곽", 9: "H2 S", 10: "H3 중앙"}
CONDS = ["30도 가만히두고", "30도 손에들고", "60도 가만히두고", "60도 손에들고"]
SHORT = {"30도 가만히두고": "30°고정", "30도 손에들고": "30°손",
         "60도 가만히두고": "60°고정", "60도 손에들고": "60°손"}


def edit_distance(a, b):
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1,
                          d[i-1][j-1] + (a[i-1] != b[j-1]))
    return d[n][m]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    img_dir = "결과이미지"
    os.makedirs(img_dir, exist_ok=True)

    rows, items = [], []
    for ci, cond in enumerate(CONDS):
        mode = "handheld" if "손에들고" in cond else "stationary"
        for n in range(1, 11):
            path = os.path.join(folder, f"{cond} ({n}).MOV")
            if not os.path.exists(path):
                alt = glob.glob(os.path.join(folder, f"{cond} ({n}).*"))
                path = alt[0] if alt else path
            gt = GT[n]
            try:
                res = core.process_video(path, mode=mode)
                rec = res["sequence"]
                ed = edit_distance(rec, gt)
                exact = (rec == gt)
                # 개별 그림 저장
                out_png = os.path.join(img_dir, f"{cond} ({n}).png")
                visualize.draw_pattern(rec, out_png, gt=gt,
                                       title=f"{cond} ({n}) {NAME[n]}")
            except Exception as e:
                rec, ed, exact = None, 99, False
                print("ERR", cond, n, e)
            rows.append(dict(cond=cond, n=n, name=NAME[n], gt=gt, rec=rec,
                             ed=ed, exact=exact))
            # 모아보기용: 1열엔 조건 약자도 표기
            prefix = (SHORT[cond] + "  ") if n == 1 else ""
            label = prefix + NAME[n] + ("" if rec else " ERR")   # 맞음/틀림은 제목 색으로 구분
            items.append(dict(seq=rec or [], gt=gt, label=label))
            print(f"{cond} ({n}) {NAME[n]:7s} GT={gt} REC={rec} ed={ed}")

    # 조건별 요약
    print("\n==== 조건별 요약 ====")
    for cond in CONDS:
        sub = [r for r in rows if r["cond"] == cond]
        exact = sum(r["exact"] for r in sub)
        near = sum(1 for r in sub if r["ed"] <= 1)
        print(f"{cond:16s}  정확 {exact}/10,  거의정확(ed<=1) {near}/10")

    # CSV
    with open("batch_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["조건", "번호", "패턴", "정답", "복원", "편집거리", "정확"])
        for r in rows:
            wr.writerow([r["cond"], r["n"], r["name"],
                         "-".join(map(str, r["gt"])),
                         "-".join(map(str, r["rec"])) if r["rec"] else "ERR",
                         r["ed"], "O" if r["exact"] else ""])

    # 40개 한 장 모아보기 (4조건 x 10패턴)
    visualize.draw_montage(items, "전체결과.png", ncols=10,
                           title="패턴 복원 결과 (행=조건, 열=패턴 / 초록=시작, 빨강화살표=순서)")

    print("\n저장 완료:")
    print("  - batch_results.csv      (정확도 표)")
    print(f"  - {img_dir}/             (개별 그림 40장)")
    print("  - 전체결과.png            (한 장 모아보기)")


if __name__ == "__main__":
    main()
