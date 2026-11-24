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


def _edit_distance(a, b):
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(a[i-1] != b[j-1]))
    return d[n][m]


def _mini_pattern(ax, seq, gt=None, title=None):
    """작은 3x3 패턴 하나를 주어진 ax에 그린다(모아보기용).
    제목 색: 초록=정답일치, 주황=1점만 틀림(ed≤1), 빨강=많이 틀림."""
    for n in range(1, 10):
        i, j = _node_xy(n)
        used = n in seq
        ax.plot(i, j, "o", ms=16,
                color="#4a90d9" if used else "#dddddd",
                mec="#2c3e50", mew=0.8, zorder=2)
    for a, b in zip(seq, seq[1:]):
        ia, ja = _node_xy(a); ib, jb = _node_xy(b)
        ax.annotate("", xy=(ib, jb), xytext=(ia, ja),
                    arrowprops=dict(arrowstyle="-|>", color="#e74c3c",
                                    lw=1.6, shrinkA=8, shrinkB=8), zorder=3)
    if seq:
        i0, j0 = _node_xy(seq[0])
        ax.plot(i0, j0, "o", ms=20, mfc="none", mec="#27ae60", mew=1.6, zorder=4)
    if gt is not None:
        ed = _edit_distance(seq, gt)
        color = "#1a7a34" if ed == 0 else ("#e08a00" if ed <= 1 else "#c0392b")
    else:
        color = "black"
    if title:
        ax.set_title(title, fontsize=8.5, color=color, pad=2)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(2.6, -0.6)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)


def draw_montage(items, out_path, ncols=10, title=None):
    """
    여러 결과를 한 장에 모아 그린다.
      items: [dict(seq, gt, label, ok), ...]  (순서대로 배치)
      ncols: 가로 칸 수 (패턴 10종이면 10)
    """
    n = len(items)
    nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.7))
    axs = np.array(axs).reshape(nrows, ncols)
    for idx in range(nrows * ncols):
        r, c = idx // ncols, idx % ncols
        ax = axs[r, c]
        if idx < n:
            it = items[idx]
            _mini_pattern(ax, it["seq"], it.get("gt"), it.get("label"))
        else:
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.98] if title else None)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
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
