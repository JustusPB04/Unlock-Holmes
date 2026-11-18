# -*- coding: utf-8 -*-
"""
visualize.py — 복원한 패턴을 3x3 격자 그림으로 그린다.
  draw_pattern(seq) : 안드로이드 패턴 화면처럼 점 9개 + 순서 화살표
  draw_debug(result): 펴진 궤적 + 맞춰진 격자(디버그용)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 한글 폰트 자동 설정 (윈도우=맑은 고딕, 맥=AppleGothic, 리눅스=나눔)
from matplotlib import font_manager
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
    if _f in _installed:
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False


# 3x3 격자에서 점번호(1~9) → (열,행) 좌표. 1=좌상 ... 9=우하
def _node_xy(n):
    i = (n - 1) % 3          # 열 0,1,2
    j = (n - 1) // 3         # 행 0,1,2
    return i, j


def draw_pattern(seq, out_path, title=None, gt=None):
    """
    seq : 복원된 점 순서 리스트 (예: [1,2,3,6,9,8,7,4])
    gt  : 정답 순서(있으면 함께 표시, 비교용)
    """
    fig, ax = plt.subplots(figsize=(4.2, 4.6))

    # 점 9개
    for n in range(1, 10):
        i, j = _node_xy(n)
        used = n in seq
        ax.plot(i, j, "o", ms=42,
                color="#4a90d9" if used else "#d9d9d9",
                mec="#2c3e50", mew=1.2, zorder=2)
        ax.text(i, j, str(n), ha="center", va="center",
                color="white" if used else "#888",
                fontsize=13, fontweight="bold", zorder=3)

    # 순서대로 화살표 연결
    for a, b in zip(seq, seq[1:]):
        ia, ja = _node_xy(a)
        ib, jb = _node_xy(b)
        ax.annotate("", xy=(ib, jb), xytext=(ia, ja),
                    arrowprops=dict(arrowstyle="-|>", color="#e74c3c",
                                    lw=2.4, shrinkA=20, shrinkB=20), zorder=4)
    # 시작/끝 표시
    if seq:
        i0, j0 = _node_xy(seq[0]); ie, je = _node_xy(seq[-1])
        ax.plot(i0, j0, "o", ms=52, mfc="none", mec="#27ae60", mew=3, zorder=5)
        ax.text(i0, j0 - 0.32, "start", color="#27ae60", ha="center", fontsize=9, zorder=5)
        ax.text(ie, je + 0.32, "end", color="#c0392b", ha="center", fontsize=9, zorder=5)

    t = title or ("복원 패턴: " + " → ".join(map(str, seq)))
    if gt is not None:
        ok = "일치" if seq == gt else "불일치"
        t += f"\n정답: {' → '.join(map(str, gt))}  ({ok})"
    ax.set_title(t, fontsize=11)
    ax.set_xlim(-0.7, 2.7); ax.set_ylim(2.7, -0.7)   # y 뒤집어 1을 위로
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()
    return out_path


def draw_debug(result, out_path):
    """펴진 궤적 + 맞춰진 3x3 격자(점 위치 확인용)."""
    P = np.asarray(result["points"], float)
    nodes = result["nodes"]
    fig, ax = plt.subplots(figsize=(4, 7))
    for n in range(9):
        ax.plot(nodes[n, 0], nodes[n, 1], "o", ms=26, color="#ffdede", zorder=1)
        ax.text(nodes[n, 0], nodes[n, 1], str(n + 1), ha="center", va="center", zorder=2)
    ax.plot(P[:, 0], P[:, 1], "-", color="royalblue", lw=1.4, alpha=0.8, zorder=3)
    ax.scatter(P[0, 0], P[0, 1], c="g", s=60, zorder=4)
    ax.scatter(P[-1, 0], P[-1, 1], c="r", s=60, zorder=4)
    ax.set_title("펴진 궤적 + 격자 (debug)")
    ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(out_path, dpi=100, bbox_inches="tight"); plt.close()
    return out_path
