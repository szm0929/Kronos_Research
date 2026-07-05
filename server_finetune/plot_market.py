"""画全市场里程碑配置(三目标等权融合)的 327 天样本外净值曲线。"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion_strategy as fs
import walk_forward_bootstrap as wfb

TASKS = ["ret_pm", "style_mom", "sector_rot"]
z = np.load("data/repr_market.npz", allow_pickle=True)
repr_, Y = z["repr"], z["Y"]
dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
syms, secs = z["syms"].astype(str), z["secs"].astype(str)
merged = pd.read_parquet("data/ashare_market_5min.parquet")
R, B = wfb.build_sector_returns(merged, dict(zip(syms, secs)))

Sr = {t: fs.zdaily(fs.walk_forward_pred(repr_, Y, dates, syms, secs, i, "ridge"))
      for i, t in enumerate(TASKS)}
S = Sr["ret_pm"] + Sr["style_mom"] + Sr["sector_rot"]          # 等权融合
exc, m, du = wfb.backtest_holding(S, R, B, top_k=2, smooth=1, min_hold=3, thresh=0.0)
eq = np.cumprod(1 + np.array(exc)); dts = pd.to_datetime(du)

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(dts, eq, lw=1.7, color="#16a34a",
        label="Full-market fuse_equal3 (top2, hold>=3d, T+1, 5bps)")
ax.axhline(1.0, ls="--", c="gray", lw=1)
ax.fill_between(dts, 1.0, eq, where=eq >= 1.0, alpha=0.15, color="green")
ax.fill_between(dts, 1.0, eq, where=eq < 1.0, alpha=0.15, color="red")
ax.set_title("Full-market (378 stocks) Sector Rotation Excess Equity | 327d OOS | "
             "ann +%.1f%% sharpe %.2f" % (m["ann_excess_wc"] * 100, m["sharpe_excess"]))
ax.set_ylabel("Cumulative excess"); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig("data/market_equity.png", dpi=120)
print("saved final=%.4f max=%.4f min=%.4f ann=%.4f sharpe=%.4f n=%d" %
      (eq[-1], eq.max(), eq.min(), m["ann_excess_wc"], m["sharpe_excess"], m["n_days"]))
