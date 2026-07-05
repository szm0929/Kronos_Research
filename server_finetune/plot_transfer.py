"""论文主图: 迁移强度 vs Kronos 生成增益(递减规律)。
按 test_mode 分三组(全市场 / 新股 disjoint / 新板块 sector), 展示每切片提升散点 + 均值±SEM,
趋势线连接均值, ret / rank 并列。数据来自 data/kronos_augment_slice*.json。"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["all", "disjoint", "sector"]
MODE_LABEL = {"all": "All-market\n(in-distribution)", "disjoint": "Unseen stocks\n(new listings)",
              "sector": "Held-out sector\n(new industry)"}
LAB_COLOR = {"ret": "#31a354", "rank": "#3182bd"}


def load():
    data = {m: {"ret": [], "rank": []} for m in MODES}
    for f in sorted(glob.glob(os.path.join(HERE, "data", "kronos_augment_slice*.json"))):
        d = json.load(open(f)); m = d.get("test_mode", "all")
        if m not in data:
            continue
        for lab in ("ret", "rank"):
            rl = d["results"].get(lab, {})
            ro = rl.get("real_only", {}).get("long_short", {}).get("net_sharpe")
            rs = rl.get("real_plus_synth", {}).get("long_short", {}).get("net_sharpe")
            if ro is not None and rs is not None:
                data[m][lab].append(rs - ro)
    return data


def main():
    data = load()
    fig, ax = plt.subplots(figsize=(9, 6))
    xbase = np.arange(len(MODES))
    rng = np.random.default_rng(0)

    means, sems, xs = [], [], []
    for i, m in enumerate(MODES):
        pooled = []
        for lab in ("ret", "rank"):
            v = np.array(data[m][lab], dtype=float)
            jit = rng.uniform(-0.10, 0.10, len(v))
            ax.scatter(np.full(len(v), xbase[i]) + jit, v, s=48, color=LAB_COLOR[lab],
                       alpha=.6, edgecolor="k", linewidth=.4, zorder=3)
            pooled.extend(v.tolist())
        p = np.array(pooled)
        mu = p.mean(); sem = p.std(ddof=1) / np.sqrt(len(p))
        means.append(mu); sems.append(sem); xs.append(xbase[i])
        ax.errorbar(xbase[i], mu, yerr=sem, fmt="D", color="#333", ms=13, capsize=6,
                    elinewidth=2.5, mec="k", zorder=5)
        ax.text(xbase[i] + 0.12, mu, f"{mu:+.2f}", va="center", ha="left",
                fontsize=12, fontweight="bold", zorder=6)

    ax.plot(xs, means, "-", color="#333", lw=2.2, alpha=.8, zorder=4,
            label="pooled mean ± SEM (both labels)")
    # 标签图例
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=LAB_COLOR["ret"],
                      mec="k", ms=9, label="ret label slice"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=LAB_COLOR["rank"],
                      mec="k", ms=9, label="rank label slice"),
               Line2D([0], [0], marker="D", color="#333", lw=2.2, ms=10,
                      label="pooled mean ± SEM")]

    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(xbase)
    ax.set_xticklabels([f"{MODE_LABEL[m]}\n({len(data[m]['ret'])+len(data[m]['rank'])} slices)"
                        for m in MODES], fontsize=10)
    ax.set_ylabel("Augmentation lift  =  (real+synth) − real_only\n[Long-Short Net Sharpe]", fontsize=11)
    ax.set_xlabel("Transfer difficulty  →", fontsize=11)
    ax.set_title("Kronos generative augmentation: gain is largest in-distribution\n"
                 "and decays as transfer gets harder (walk-forward slices)", fontsize=12.5)
    ax.legend(handles=handles, fontsize=10, loc="upper right")
    ax.grid(axis="y", ls=":", alpha=.4)
    ax.margins(x=0.15)
    fig.tight_layout()
    p = os.path.join(HERE, "data", "augment_transfer_decay.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    print(f"saved {p}")
    for i, m in enumerate(MODES):
        print(f"  {m}: pooled mean {means[i]:+.2f} ± {sems[i]:.2f}")


if __name__ == "__main__":
    main()
