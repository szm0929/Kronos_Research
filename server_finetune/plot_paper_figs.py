"""论文补充图: 3 张。
  fig_headline_roles : Kronos 三种角色总览(直接预测器弱 / 任务TF基线 / 生成增强+置信门控正贡献)——含最新结果;
  fig_scaling        : Kronos 作预测器的缩放曲线(净夏普 & RankIC vs 参数量), 证伪"越大越好";
  fig_evolve_traj    : LLM 成本感知因子演化轨迹(含/不含 Kronos 特征), 展示自动搜索 + Kronos 抬升上限。
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")


def fig_headline():
    # (label, net_sharpe, role)  role: predictor/baseline/helper
    rows = [
        ("Kronos risk-overlay (timing)", -0.66, "predictor"),
        ("Kronos-only (feature probe)", 0.49, "predictor"),
        ("Sector-level TF (prev best)", 1.58, "baseline"),
        ("Stock TF + EWMA (winner)", 2.29, "baseline"),
        ("Stock TF + Kronos gate", 2.43, "helper"),
        ("Kronos aug. (small-sample)", 2.68, "helper"),
    ]
    color = {"predictor": "#d62728", "baseline": "#4c78a8", "helper": "#2ca02c"}
    rows = sorted(rows, key=lambda r: r[1])
    labels = [r[0] for r in rows]; vals = [r[1] for r in rows]; cols = [color[r[2]] for r in rows]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y = np.arange(len(rows))
    ax.barh(y, vals, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + (0.04 if v >= 0 else -0.04), yi, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=10, weight="bold")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Long-Short net Sharpe @5bps (6.4y strong data)", fontsize=11)
    ax.set_title("Kronos helps as generative augmenter & uncertainty gate, not as a direct predictor",
                 fontsize=12, weight="bold")
    from matplotlib.patches import Patch
    leg = [Patch(color=color["predictor"], label="Kronos as direct signal (weak / fails)"),
           Patch(color=color["baseline"], label="Task-specific TF (no Kronos)"),
           Patch(color=color["helper"], label="Kronos as helper (positive)")]
    ax.legend(handles=leg, fontsize=9, loc="lower right")
    ax.set_xlim(-1.1, 3.1); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(D, "fig_headline_roles.png"); fig.savefig(p, dpi=140, bbox_inches="tight")
    print("saved", p)


def fig_scaling():
    d = json.load(open(os.path.join(D, "scaling_market_big.json")))
    order = ["mini", "small", "base", "base_domainft"]
    names = {"mini": "mini\n4.1M", "small": "small\n24.7M", "base": "base\n102M",
             "base_domainft": "base+FT\n102M"}
    m = d["models"]
    x = np.arange(len(order))
    ns = [m[k]["net_sharpe"] for k in order]; ic = [m[k]["rank_ic"] for k in order]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    b = ax1.bar(x, ns, 0.5, color="#4c78a8", label="Net Sharpe")
    for xi, v in zip(x, ns):
        ax1.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=9)
    ax1.set_ylabel("Net Sharpe (weak pool, 1.5bps)", color="#4c78a8")
    ax1.set_ylim(0, 0.6); ax1.set_xticks(x); ax1.set_xticklabels([names[k] for k in order])
    ax2 = ax1.twinx()
    ax2.plot(x, ic, "o-", color="#d62728", label="RankIC")
    for xi, v in zip(x, ic):
        ax2.text(xi, v - 0.004, f"{v:.3f}", ha="center", fontsize=8, color="#d62728")
    ax2.axhline(0, color="#d62728", ls=":", lw=0.8)
    ax2.set_ylabel("RankIC", color="#d62728"); ax2.set_ylim(-0.045, 0.01)
    ax1.set_title("Kronos as predictor: scaling up gives no benefit (RankIC even worsens)",
                  fontsize=12, weight="bold")
    fig.tight_layout()
    p = os.path.join(D, "fig_scaling.png"); fig.savefig(p, dpi=140, bbox_inches="tight")
    print("saved", p)


def _traj(path):
    d = json.load(open(path))
    base = d["baseline_tf"]["ls_net_sharpe"]
    cand = [c for c in d["candidates"] if "error" not in c["res"]]
    cand.sort(key=lambda c: c["round"])
    rounds = [c["round"] for c in cand]; ls = [c["res"]["ls_net_sharpe"] for c in cand]
    best = np.maximum.accumulate(ls)
    return base, rounds, ls, best


def fig_evolve():
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {"llm_factor_evolve_bs.json": ("no Kronos feats", "#ff7f0e"),
              "llm_factor_evolve_bs_kro.json": ("with Kronos uncertainty feats", "#2ca02c")}
    base_ref = None
    for fn, (lab, col) in styles.items():
        base, rounds, ls, best = _traj(os.path.join(D, fn))
        base_ref = base
        ax.plot(rounds, ls, "o", color=col, alpha=0.35, ms=4)
        ax.plot(rounds, best, "-", color=col, lw=2.2, label=f"best-so-far ({lab})")
    ax.axhline(base_ref, ls="--", color="k", lw=1)
    ax.text(1, base_ref + 0.01, f"baseline TF signal = {base_ref:.2f}", fontsize=9)
    ax.set_xlabel("LLM search round"); ax.set_ylabel("Long-Short net Sharpe @5bps")
    ax.set_title("Cost-aware LLM factor evolution: Kronos uncertainty feats raise the ceiling",
                 fontsize=12, weight="bold")
    ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(D, "fig_evolve_traj.png"); fig.savefig(p, dpi=140, bbox_inches="tight")
    print("saved", p)


if __name__ == "__main__":
    fig_headline(); fig_scaling(); fig_evolve()
