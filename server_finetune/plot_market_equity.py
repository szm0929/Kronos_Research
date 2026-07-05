import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

d = json.load(open("server_finetune/data/equity_market.json"))
dates = pd.to_datetime(d["dates"])
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(dates, d["fuse_equal3"]["cum"], lw=2.0, color="#d6336c",
        label=f"三目标等权融合  年化{d['fuse_equal3']['ann']*100:+.1f}%  夏普{d['fuse_equal3']['sharpe']:.2f}")
ax.plot(dates, d["baseline_sector_ridge"]["cum"], lw=1.6, color="#868e96",
        label=f"单一行业轮动基线  年化{d['baseline_sector_ridge']['ann']*100:+.1f}%  夏普{d['baseline_sector_ridge']['sharpe']:.2f}")
ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)
ax.set_title("全市场(378股/13行业) 样本外含成本超额净值 — 三目标融合突破95%显著线 (P=96.7%)",
             fontsize=12)
ax.set_ylabel("累计超额净值 (起点=1.0)")
ax.legend(loc="upper left", fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("server_finetune/data/equity_market.png", dpi=130)
print("saved server_finetune/data/equity_market.png")
