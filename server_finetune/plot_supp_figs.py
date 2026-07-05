"""补充论文图：严谨性与稳健性。
fig_capacity_horizon.png (2 面板)：
  A. 撮合级容量前沿(ETF v2 z-中性)：AUM 1e6→1e9 vs 净夏普/日成本，有效容量≈3 亿；
  B. 多日 horizon 证伪：h=1/2/3/5 净/毛夏普 + CI，跨 horizon 均弱且 CI 含 0。
fig_regime_ic.png：
  跨 regime RankIC 稳健性(个股 6.4 年)：三标签 × (全样本/涨/跌/高波/低波) 的年化 IC_IR。
数据来源: data/execution_etfv2_neutral.json, horizon_etfv2_hz.json, ic_market_bs.json。
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def load(name):
    return json.load(open(os.path.join(DATA, name)))


def plot_capacity_horizon():
    cap = load("execution_etfv2_neutral.json")["capacity_sweep"]
    hz = load("horizon_etfv2_hz.json")["horizons"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- A. capacity frontier ----
    ax = axes[0]
    aum = np.array([r["aum"] for r in cap])
    nsh = np.array([r["net_sharpe"] for r in cap])
    cost = np.array([r["avg_daily_cost_bps"] for r in cap])
    ax.plot(aum, nsh, "o-", color="#1f77b4", lw=2, label="Net Sharpe (LS, ann.)")
    ax.set_xscale("log")
    ax.axhline(0, ls=":", color="k", lw=1)
    for x, y in zip(aum, nsh):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color="#1f77b4")
    # effective-capacity marker (~3e8, last positive)
    ax.axvline(3e8, ls="--", color="#2ca02c", lw=1.2)
    ax.text(3e8, ax.get_ylim()[1] * 0.55, "  effective capacity\n  ~3e8 (net Sharpe>0)", color="#2ca02c",
            fontsize=9, va="top")
    ax.set_xlabel("Portfolio AUM (CNY, log scale)")
    ax.set_ylabel("Annualized net Sharpe", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(aum, cost, "s--", color="#d62728", lw=1.5, alpha=0.7, label="Avg daily cost (bps)")
    ax2.set_ylabel("Avg daily cost (bps)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("A. Execution-level capacity frontier (ETF v2, z-neutral)\nspread+impact+commission, AUM 1e6 to 1e9", fontsize=11, weight="bold")
    ax.grid(alpha=0.3)

    # ---- B. horizon falsification ----
    ax = axes[1]
    hs = ["1", "2", "3", "5"]
    xs = np.arange(len(hs))
    net = [hz[h]["net_sharpe"] for h in hs]
    gross = [hz[h]["gross_sharpe"] for h in hs]
    turn = [hz[h]["avg_turnover"] for h in hs]
    w = 0.38
    ax.bar(xs - w / 2, gross, w, color="#9ecae1", label="Gross Sharpe")
    ax.bar(xs + w / 2, net, w, color="#d62728", label="Net Sharpe (after cost)")
    for i, h in enumerate(hs):
        ci = hz[h]["net_ci"]
        # convert boot ann CI to a rough sharpe-scale marker via net_boot_ann sign; annotate p
        ax.text(xs[i] + w / 2, net[i] + (0.03 if net[i] >= 0 else -0.09),
                f"p={hz[h]['net_p_gt0']:.2f}", ha="center", fontsize=7.5, color="#d62728")
        ax.text(xs[i] - w / 2, gross[i] + 0.03, f"to{turn[i]*100:.0f}%", ha="center",
                fontsize=7, color="#3182bd")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"h={h}d" for h in hs])
    ax.set_ylabel("Annualized Sharpe")
    ax.set_title("B. Multi-day horizon falsification (ETF v2)\nlonger target window: signal weak / not significant (p~0.15-0.49)",
                 fontsize=11, weight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Cost-capacity frontier & horizon falsification: edge is confined to the "
                 "morning->same-day window within tradable capacity",
                 fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(DATA, "fig_capacity_horizon.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


def plot_regime_ic():
    ic = load("ic_market_bs.json")["tasks"]
    tasks = [("ret_pm", "ret_pm (PM return)", "#1f77b4"),
             ("style_mom", "style_mom", "#ff7f0e"),
             ("sector_rot", "sector_rot", "#2ca02c")]
    regs = [("full", "Full"), ("trend_up", "Trend up"), ("trend_down", "Trend down"),
            ("vol_high", "High vol"), ("vol_low", "Low vol")]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(regs))
    w = 0.26
    for i, (tk, tl, tc) in enumerate(tasks):
        vals, ts = [], []
        for rk, _ in regs:
            node = ic[tk]["full"] if rk == "full" else ic[tk]["regimes"][rk]
            vals.append(node["ic_ir_ann"])
            ts.append(node["t_stat"])
        bars = ax.bar(x + (i - 1) * w, vals, w, color=tc, label=tl)
        for xi, v, t in zip(x + (i - 1) * w, vals, ts):
            ax.text(xi, v + 0.03, f"{v:.2f}\n(t={t:.1f})", ha="center", fontsize=7)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in regs])
    ax.set_ylabel("Annualized RankIC IR (mean IC / std × √252)")
    ax.set_title("Cross-regime RankIC robustness (single stocks, 6.4y, 1436 days)\n"
                 "sign stays positive across bull/bear & vol regimes; ret_pm strongest in low-vol / trend-up",
                 fontsize=12, weight="bold")
    ax.set_ylim(0, 2.5)
    ax.legend(fontsize=9, loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(DATA, "fig_regime_ic.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


def plot_baseline_8way():
    """8 法基线对标 (ETF v2)。数据源: benchmark_etf_v2_full.json 的记录结果
    (见 docs/01 §2)。左: 可成交 AER%; 右: 预测质量 RankIC。
    绿=任务专用赢家(域微调 Kronos / 从零 TF), 蓝=通用 zero-shot, 灰=朴素/树, 红=生成式 rollout。"""
    # (method, AER%, IR, RankIC, P(>0)%, category)
    rows = [
        ("naive_ar\n(momentum)", -4.8, -0.29, 0.026, 32.9, "weak"),
        ("linear_seq\n(DLinear proxy)", 3.7, 0.39, 0.028, 68.4, "weak"),
        ("lgbm_handcraft\n(LightGBM)", -12.5, -1.20, -0.017, 8.2, "weak"),
        ("Kronos-small\nzero-shot (24M)", -10.7, -1.07, 0.010, 8.6, "zs"),
        ("Kronos-base\nzero-shot (102M)", 3.7, 0.40, 0.016, 69.4, "zs"),
        ("Kronos finetuned\n(ours)", 9.1, 1.10, 0.000, 89.9, "win"),
        ("From-scratch TF\n(strongest ref)", 11.1, 1.07, 0.039, 86.7, "win"),
        ("Kronos gen\nMC-rollout", -18.2, -1.87, -0.014, 1.2, "gen"),
    ]
    cmap = {"weak": "#bdbdbd", "zs": "#6baed6", "win": "#2ca02c", "gen": "#d62728"}
    # sort by AER for readability
    order = sorted(range(len(rows)), key=lambda i: rows[i][1])
    labels = [rows[i][0] for i in order]
    aer = [rows[i][1] for i in order]
    ir = [rows[i][2] for i in order]
    rankic = [rows[i][3] for i in order]
    pos = [rows[i][4] for i in order]
    cols = [cmap[rows[i][5]] for i in order]
    y = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    # ---- A. AER (tradable) ----
    ax = axes[0]
    ax.barh(y, aer, color=cols)
    for yi, a, p in zip(y, aer, pos):
        ax.text(a + (0.4 if a >= 0 else -0.4), yi, f"{a:+.1f}%  (P>0 {p:.0f}%)",
                va="center", ha="left" if a >= 0 else "right", fontsize=8)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Annualized Excess Return after cost (AER, top-k tradable)", fontsize=10)
    ax.set_xlim(-31, 18)
    ax.set_title("A. Tradability: general TSFM loses to task-specific / from-scratch",
                 fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.3)

    # ---- B. RankIC (prediction quality) ----
    ax = axes[1]
    ax.barh(y, rankic, color=cols)
    for yi, r in zip(y, rankic):
        ax.text(r + (0.001 if r >= 0 else -0.001), yi, f"{r:+.3f}",
                va="center", ha="left" if r >= 0 else "right", fontsize=8)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel("Daily cross-sectional RankIC (prediction quality)", fontsize=10)
    ax.set_xlim(-0.03, 0.05)
    ax.set_title("B. Prediction quality: from-scratch TF highest (0.039)",
                 fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    leg = [Patch(color="#2ca02c", label="Task-specific winners (finetuned Kronos / from-scratch TF)"),
           Patch(color="#6baed6", label="Kronos zero-shot (general pretrain)"),
           Patch(color="#bdbdbd", label="Naive / linear / tree baselines"),
           Patch(color="#d62728", label="Kronos generative MC-rollout (native usage)")]
    fig.legend(handles=leg, loc="lower center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("8-way baseline benchmark on ETF v2 (Kronos Fig.4 paradigm): "
                 "reproduces \"general TSFM often loses to task-specific models\"",
                 fontsize=12.5, weight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    out = os.path.join(DATA, "fig_baseline_8way.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


def plot_layer_probe():
    """多层探针 (强长史 market_bs)：逐 block 隐状态的 net Sharpe 与 RankIC。
    结论：后层(block9-11 / final_norm)最优，末层恰是最佳，支持流水线取末层。"""
    d = load("layerprobe_market_bs.json")["layers"]
    keys = list(d.keys())
    labels = [k.replace("block", "b").replace("final_norm", "final") for k in keys]
    x = np.arange(len(keys))
    nsh = [d[k]["net_sharpe"] for k in keys]
    ric = [d[k]["rank_ic"] for k in keys]
    rict = [d[k]["rank_ic_t"] for k in keys]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    bars = ax1.bar(x, nsh, color="#6baed6", width=0.6, label="Net Sharpe (LS)")
    # highlight best
    ib = int(np.argmax(nsh))
    bars[ib].set_color("#2ca02c")
    ax1.set_ylabel("Net Sharpe (LS)", color="#1f4e79")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8, rotation=0)
    ax1.set_xlabel("Kronos predictor hidden layer (probe)")
    for xi, v in zip(x, nsh):
        ax1.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax2 = ax1.twinx()
    ax2.plot(x, ric, "o-", color="#d62728", lw=1.8, label="RankIC")
    ax2.axhline(0, color="#d62728", ls=":", lw=0.8)
    ax2.set_ylabel("Daily RankIC", color="#d62728")
    for xi, r, t in zip(x, ric, rict):
        ax2.text(xi, r + 0.0012, f"t{t:.1f}", ha="center", fontsize=6.5, color="#d62728")
    ax1.set_title("Multi-layer probe on strong data (market_bs, 572k samples): "
                  "late layers win, final layer is best", fontsize=12, weight="bold")
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper left", fontsize=9)
    fig.tight_layout()
    out = os.path.join(DATA, "fig_layer_probe.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    plot_capacity_horizon()
    plot_regime_ic()
    plot_baseline_8way()
    plot_layer_probe()
