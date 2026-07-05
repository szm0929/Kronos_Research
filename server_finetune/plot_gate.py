"""论文主图: Kronos 置信度门控如何在不确定 regime 削减回撤。
三面板(数据来自 robust_gate_bs_kro.json):
  A 累计净值曲线(baseline / Kronos-gated / top-K ensemble), 阴影标注最差年(2020);
  B 逐年多空净夏普分组柱(基线 vs 门控 vs 集成), 显示最差年反转;
  C 机制: 按 Kronos 不确定性(日均熵)四分位的日均收益(基线 vs 门控), 高不确定日门控优势最大。
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = {"baseline": "#7f7f7f", "gated_tf": "#d62728", "ens_topK": "#1f77b4"}
LB = {"baseline": "Baseline (TF winner)", "gated_tf": "Kronos-gated TF",
      "ens_topK": "Top-8 shrinkage ensemble"}


def main():
    d = json.load(open(os.path.join(HERE, "data", "robust_gate_bs_kro.json")))
    ser = d["series"]
    dates = np.array(ser["dates"], dtype="datetime64[D]")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # A 累计净值
    ax = axes[0]
    for k in ["baseline", "gated_tf", "ens_topK"]:
        eq = np.cumprod(1.0 + np.array(ser[k]))
        ax.plot(dates, eq, color=C[k], lw=1.6, label=LB[k])
    y0 = np.datetime64("2020-01-01"); y1 = np.datetime64("2021-01-01")
    ax.axvspan(y0, y1, color="orange", alpha=0.12)
    ax.text(np.datetime64("2020-02-01"), ax.get_ylim()[1] * 0.98, "2020\n(worst regime)",
            fontsize=9, va="top", color="#b35900")
    ax.set_title("A. Cumulative net equity (LS, 5bps)", fontsize=12, weight="bold")
    ax.set_ylabel("Cumulative net value"); ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)

    # B 逐年净夏普
    ax = axes[1]
    py = d["per_year"]; years = [str(r["year"]) for r in py]
    x = np.arange(len(years)); w = 0.26
    for i, k in enumerate(["baseline", "gated_tf", "ens_topK"]):
        ax.bar(x + (i - 1) * w, [r[k] for r in py], w, color=C[k], label=LB[k])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(years)
    ax.set_title("B. Per-year net Sharpe (worst year rescued)", fontsize=12, weight="bold")
    ax.set_ylabel("Annualized net Sharpe"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    # 标注 2020 反转
    i2020 = years.index("2020") if "2020" in years else None
    if i2020 is not None:
        ax.annotate("-0.15 -> +1.92", xy=(i2020, 1.9), xytext=(i2020 - 0.3, 3.0), fontsize=9,
                    color="#1f77b4", arrowprops=dict(arrowstyle="->", color="#1f77b4"))

    # C 机制: 不确定性分箱
    ax = axes[2]
    eb = d["entropy_bins"]; bins = [b["bin"].replace("低不确定", " (low)").replace("高不确定", " (high)")
                                    for b in eb]
    bins = ["Q1 (low unc.)", "Q2", "Q3", "Q4 (high unc.)"]
    xb = np.arange(len(bins)); wb = 0.38
    ax.bar(xb - wb / 2, [b["baseline_mean_bp"] for b in eb], wb, color=C["baseline"], label="Baseline")
    ax.bar(xb + wb / 2, [b["gated_mean_bp"] for b in eb], wb, color=C["gated_tf"], label="Kronos-gated")
    ax.set_xticks(xb); ax.set_xticklabels(bins)
    ax.set_title("C. Mechanism: daily return by Kronos uncertainty", fontsize=12, weight="bold")
    ax.set_ylabel("Mean daily LS return (bp)"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    q4 = eb[-1]
    ax.annotate(f"+{q4['gated_mean_bp']-q4['baseline_mean_bp']:.1f}bp\non uncertain days",
                xy=(3 + wb / 2, q4["gated_mean_bp"]), xytext=(2.1, q4["gated_mean_bp"] + 2.5),
                fontsize=9, color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728"))

    fig.suptitle("Kronos confidence gating: defensive in uncertain regimes, rescues worst-year drawdown",
                 fontsize=13, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(HERE, "data", "kronos_gate_regime.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    main()
