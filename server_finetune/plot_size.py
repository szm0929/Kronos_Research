"""Kronos 模型尺寸 × 微调 对门控价值的消融图。
左: 稳健版净夏普(gated/ens/best) 按 small-PT / base-PT / base-FT 分组, 虚线为基线;
右: 池 PBO(过拟合, 越低越稳) 按变体。结论: 尺寸非杠杆(small≥base 且更稳), 微调才是。"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = [("bs_kro_small", "small-PT\n(25M)"), ("bs_kro_basePT", "base-PT\n(102M)"),
            ("bs_kro_baseFT", "base-FT\n(102M)")]
METRICS = [("gated_tf", "Kronos-gated (prod)", "#d62728"),
           ("ens_topK", "Top-8 ensemble", "#1f77b4"),
           ("best_single", "Best single (overfit-prone)", "#bdbdbd")]


def main():
    S = {}
    for t, _ in VARIANTS:
        S[t] = json.load(open(os.path.join(HERE, "data", f"robust_gate_{t}.json")))["summary"]
    baseline = S[VARIANTS[0][0]]["baseline"]["net_sharpe_ann"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    x = np.arange(len(VARIANTS)); w = 0.26
    for i, (mk, ml, mc) in enumerate(METRICS):
        vals = [S[t][mk]["net_sharpe_ann"] for t, _ in VARIANTS]
        ax.bar(x + (i - 1) * w, vals, w, color=mc, label=ml)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(baseline, ls="--", color="k", lw=1)
    ax.text(2.3, baseline + 0.02, f"baseline TF {baseline:.2f}", fontsize=8, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in VARIANTS])
    ax.set_ylabel("Annualized net Sharpe (LS, 5bps)")
    ax.set_title("A. Gating value: size doesn't help, finetuning does", fontsize=12, weight="bold")
    ax.legend(fontsize=9, loc="lower right"); ax.grid(axis="y", alpha=0.3); ax.set_ylim(1.6, 2.6)

    ax = axes[1]
    pbo = [S[t]["pool_PBO"] for t, _ in VARIANTS]
    colors = ["#2ca02c" if p < 0.5 else "#ff7f0e" if p < 0.75 else "#d62728" for p in pbo]
    ax.bar(x, pbo, 0.5, color=colors)
    for xi, p in zip(x, pbo):
        ax.text(xi, p + 0.01, f"{p:.2f}", ha="center", fontsize=9)
    ax.axhline(0.5, ls="--", color="k", lw=1); ax.text(2.3, 0.52, "PBO=0.5", fontsize=8, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in VARIANTS])
    ax.set_ylabel("Pool PBO (overfit prob., lower=better)")
    ax.set_title("B. Robustness: smaller model = less overfit", fontsize=12, weight="bold")
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 1.0)

    fig.suptitle("Kronos size x finetuning ablation for the confidence-gating use case",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(HERE, "data", "kronos_size_ablation.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    main()
