"""为 PPT 生成核心汇总图(数据取自已归档实验结果 docs/03)。输出到 data/。
1) 信号源净夏普对比(强 6.4y 数据)  2) 个股赢家成本-容量前沿
3) EWMA 换手控制(换手 vs 净夏普)   4) E 生成增强因果对照(1000天)"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")


def fig_signal_compare():
    items = [
        ("Kronos-only (probe)", 0.49, "#e6550d"),
        ("Industry+vol-neutral stock TF", 1.62, "#9ecae1"),
        ("Sector-level TF (prev. best)", 1.58, "#6baed6"),
        ("Deep ensemble (equal)", 1.99, "#4292c6"),
        ("Industry-neutral stock TF", 1.92, "#3182bd"),
        ("Cost-aware GP (stock)", 2.11, "#2171b5"),
        ("Stock TF + EWMA (WINNER)", 2.29, "#08519c"),
    ]
    items.sort(key=lambda x: x[1])
    labels = [i[0] for i in items]; vals = [i[1] for i in items]; cols = [i[2] for i in items]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    y = np.arange(len(items))
    ax.barh(y, vals, color=cols, edgecolor="k", linewidth=.5)
    for yi, v in zip(y, vals):
        ax.text(v + .03, yi, f"{v:.2f}", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Long-Short Net Sharpe @ 5bps (6.4y strong data)", fontsize=11)
    ax.set_title("Signal-source comparison: task-specific stock TF wins; Kronos-only is weak",
                 fontsize=12.5)
    ax.axvline(0, color="k", lw=.8)
    ax.grid(axis="x", ls=":", alpha=.4)
    fig.tight_layout(); p = os.path.join(D, "fig_signal_compare.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); print("saved", p)


def fig_cost_frontier():
    cost = [0, 1.5, 3, 5, 8, 10]; ns = [3.37, 3.05, 2.72, 2.29, 1.64, 1.20]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cost, ns, "-o", color="#08519c", lw=2.2, ms=8, mec="k")
    for c, v in zip(cost, ns):
        ax.text(c, v + .08, f"{v:.2f}", ha="center", fontsize=9)
    ax.scatter([5], [2.29], s=260, facecolor="none", edgecolor="#e6550d", lw=2.5, zorder=5)
    ax.annotate("operating point\n5bps → 2.29 (P>0=100%)", (5, 2.29), (6.0, 2.75),
                fontsize=10, color="#e6550d", arrowprops=dict(arrowstyle="->", color="#e6550d"))
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("Transaction cost (bps, one-way)", fontsize=11)
    ax.set_ylabel("Long-Short Net Sharpe", fontsize=11)
    ax.set_title("Stock winner cost-capacity frontier: still positive even at 10bps",
                 fontsize=12.5)
    ax.grid(ls=":", alpha=.4)
    fig.tight_layout(); p = os.path.join(D, "fig_cost_frontier.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); print("saved", p)


def fig_ewma():
    labels = ["raw\n(no smooth)", "EWMA\nspan10", "EWMA\nspan20", "EWMA\nspan30"]
    turn = [0.88, 0.32, 0.21, 0.16]; ns = [-1.67, 1.76, 2.04, 2.29]
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(8.5, 5))
    b = ax1.bar(x, turn, .5, color="#bdbdbd", edgecolor="k", label="Daily turnover")
    ax1.set_ylabel("Daily turnover", fontsize=11); ax1.set_ylim(0, 1)
    for xi, t in zip(x, turn):
        ax1.text(xi, t + .02, f"{t:.2f}", ha="center", fontsize=9, color="#555")
    ax2 = ax1.twinx()
    ax2.plot(x, ns, "-o", color="#08519c", lw=2.4, ms=9, mec="k", label="LS Net Sharpe @5bps")
    for xi, v in zip(x, ns):
        ax2.text(xi, v + (.12 if v >= 0 else -.28), f"{v:+.2f}", ha="center", fontsize=10,
                 fontweight="bold", color="#08519c")
    ax2.axhline(0, color="k", lw=.8); ax2.set_ylabel("Net Sharpe @5bps", fontsize=11)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_title("EWMA turnover control turns raw −1.67 into +2.29 (real 5bps cost)", fontsize=12)
    l1, la1 = ax1.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper right", fontsize=9)
    fig.tight_layout(); p = os.path.join(D, "fig_ewma_turnover.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); print("saved", p)


def fig_e_causal():
    groups = ["real_only", "real+synth\n(Kronos)", "real+synth\nSHUFFLED", "real+noise"]
    rank = [0.51, 2.88, -0.52, 0.92]; ret = [0.31, 1.95, 0.83, -0.50]
    x = np.arange(len(groups)); w = .38
    fig, ax = plt.subplots(figsize=(9, 5))
    cr = ["#bdbdbd", "#08519c", "#cb181d", "#fdae6b"]
    ax.bar(x - w / 2, rank, w, color=cr, edgecolor="k", label="rank label")
    ax.bar(x + w / 2, ret, w, color=cr, edgecolor="k", alpha=.55, hatch="//", label="ret label")
    for xi, (a, b) in enumerate(zip(rank, ret)):
        ax.text(xi - w / 2, a + (.05 if a >= 0 else -.18), f"{a:+.2f}", ha="center",
                va="bottom" if a >= 0 else "top", fontsize=9, fontweight="bold")
        ax.text(xi + w / 2, b + (.05 if b >= 0 else -.18), f"{b:+.2f}", ha="center",
                va="bottom" if b >= 0 else "top", fontsize=8, color="#333")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel("Long-Short Net Sharpe (1000-day test)", fontsize=11)
    ax.set_title("E: Kronos augmentation is causal — shuffling synth labels collapses the gain",
                 fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#08519c", ec="k", label="rank label (solid)"),
                       Patch(fc="#08519c", ec="k", alpha=.55, hatch="//", label="ret label (hatched)")],
              fontsize=9, loc="upper right")
    fig.tight_layout(); p = os.path.join(D, "fig_e_causal.png")
    fig.savefig(p, dpi=140, bbox_inches="tight"); print("saved", p)


if __name__ == "__main__":
    fig_signal_compare(); fig_cost_frontier(); fig_ewma(); fig_e_causal()
