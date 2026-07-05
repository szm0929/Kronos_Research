"""多切片 Kronos 生成增强: 跨年份 / 迁移 提升对比图。
读取 data/kronos_augment_slice*.json, 出两栏图:
  左: 每切片 real_only vs real+synth 多空净夏普(按 test_mode 着色);
  右: 每切片提升(real+synth - real_only), ret / rank 并列, 0 线参考。"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODE_COLOR = {"all": "#2b8cbe", "disjoint": "#e6550d", "sector": "#756bb1"}
MODE_LABEL = {"all": "all-market", "disjoint": "unseen-stocks", "sector": "held-out-sector"}


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "data", "kronos_augment_slice*.json"))):
        d = json.load(open(f))
        r = d["results"]
        row = {"tag": d["tag"].replace("slice", ""), "mode": d.get("test_mode", "all"),
               "date": str(d.get("start_date", ""))[:7]}
        for lab in ("ret", "rank"):
            rl = r.get(lab, {})
            ro = rl.get("real_only", {}).get("long_short", {}).get("net_sharpe")
            rs = rl.get("real_plus_synth", {}).get("long_short", {}).get("net_sharpe")
            row[f"{lab}_real"] = ro
            row[f"{lab}_synth"] = rs
        rows.append(row)
    # 排序: all 按年份, 再 disjoint, 再 sector
    order = {"all": 0, "disjoint": 1, "sector": 2}
    rows.sort(key=lambda x: (order.get(x["mode"], 9), x["date"]))
    return rows


def main():
    rows = load()
    tags = [f"{r['tag']}\n{r['date']}" for r in rows]
    x = np.arange(len(rows))
    colors = [MODE_COLOR.get(r["mode"], "#999") for r in rows]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6))

    # 左: rank real_only vs real+synth
    w = 0.4
    ro = [r["rank_real"] or 0 for r in rows]
    rs = [r["rank_synth"] or 0 for r in rows]
    axL.bar(x - w / 2, ro, w, label="real_only", color="#bdbdbd", edgecolor="k", linewidth=.4)
    axL.bar(x + w / 2, rs, w, label="real+synth(Kronos)", color=colors, edgecolor="k", linewidth=.4)
    for xi, (a, b) in enumerate(zip(ro, rs)):
        axL.text(xi + w / 2, b + .05, f"{b:.1f}", ha="center", va="bottom", fontsize=8)
        axL.text(xi - w / 2, a + (.05 if a >= 0 else -.15), f"{a:.1f}", ha="center",
                 va="bottom" if a >= 0 else "top", fontsize=8, color="#555")
    axL.axhline(0, color="k", lw=.8)
    axL.set_xticks(x); axL.set_xticklabels(tags, fontsize=8)
    axL.set_ylabel("Long-Short Net Sharpe")
    axL.set_title("Rank label: real_only vs real+synth (per slice)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#bdbdbd")] + \
              [plt.Rectangle((0, 0), 1, 1, color=MODE_COLOR[m]) for m in MODE_COLOR]
    labels = ["real_only"] + [MODE_LABEL[m] for m in MODE_COLOR]
    axL.legend(handles, labels, fontsize=8, ncol=2)

    # 右: lift ret / rank
    lift_ret = [(r["ret_synth"] or 0) - (r["ret_real"] or 0) for r in rows]
    lift_rank = [(r["rank_synth"] or 0) - (r["rank_real"] or 0) for r in rows]
    axR.bar(x - w / 2, lift_ret, w, label=f"ret  (mean {np.mean(lift_ret):+.2f})", color="#31a354")
    axR.bar(x + w / 2, lift_rank, w, label=f"rank (mean {np.mean(lift_rank):+.2f})", color="#3182bd")
    axR.axhline(0, color="k", lw=1)
    axR.set_xticks(x); axR.set_xticklabels(tags, fontsize=8)
    axR.set_ylabel("Lift = (real+synth) - real_only  [Net Sharpe]")
    axR.set_title("Augmentation lift per slice (year / transfer)")
    axR.legend(fontsize=9)
    # 标注迁移区
    for xi, r in enumerate(rows):
        if r["mode"] != "all":
            axR.axvspan(xi - .5, xi + .5, color=MODE_COLOR[r["mode"]], alpha=.08)

    fig.suptitle("Kronos generative augmentation — cross-year & transfer robustness (walk-forward slices)",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    p = os.path.join(HERE, "data", "augment_multislice.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"saved {p}  ({len(rows)} slices)")


if __name__ == "__main__":
    main()
