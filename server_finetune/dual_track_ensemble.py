"""P2 双口径集成: 把「成分股宽截面」Kronos 信号 与「可成交 ETF」Kronos 信号
在行业层面集成, 始终在 ETF 行业收益上回测。

动机:
  - 扩池(v3/v3b)已证伪 —— 拓宽可成交行业数反而摧毁 alpha, 边际只存在于 ~11 核心行业;
  - 换杠杆: ETF 自身只有 ~22 只标的、信号样本少; 而 378 只成分股给同一批 tdxhy 行业
    提供了密得多、统计功效强得多的截面。把股票宽截面的行业打分映射到可成交 ETF 行业,
    与 ETF 原生信号集成, 看能否在保持可成交性的同时把 v2 的 CI 下界顶过 0。

口径:
  - 交易标的/基准/收益/涨跌停: 全部取自 ETF v2 (build_sector_returns(merged_etf))。
  - A 轨(ETF 原生): 在 repr_etf_zs_v2 上 walk-forward 预测 3 标签 -> 行业打分 -> 0.2/0.3/0.5 加权。
  - B 轨(成分股宽截面): 在 repr_market(378 股/13 行业) 上同法预测 -> 行业打分,
    reindex 到 ETF 可成交行业列 -> 与 A 轨同口径 z 标准化。
  - 集成: 逐日 z 分后按权重网格 wA/wB 线性组合, 选 top-k 行业, 含成本 + block bootstrap。

用法:
  python dual_track_ensemble.py --repr-etf data/repr_etf_zs_v2.npz \
      --repr-stock data/repr_market.npz --merged-etf data/ashare_etf_5min_v2.parquet \
      --top-k 3 --min-hold 3 --tag ens_v2 [--with-gbdt]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb
from fusion_strategy import walk_forward_pred, zdaily

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["ret_pm", "style_mom", "sector_rot"]
WEIGHTS = (0.2, 0.3, 0.5)  # ret_pm / style_mom / sector_rot


def load_repr(path):
    z = np.load(path, allow_pickle=True)
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    return z["repr"], z["Y"], dates, z["syms"].astype(str), z["secs"].astype(str)


def track_signal(path, model="ridge"):
    """单轨多标签加权融合信号 (逐日 z 分后的 [date,sector] 矩阵)。"""
    repr_, Y, dates, syms, secs = load_repr(path)
    St = {t: zdaily(walk_forward_pred(repr_, Y, dates, syms, secs, i, model))
          for i, t in enumerate(TASKS)}
    fw = WEIGHTS[0] * St["ret_pm"] + WEIGHTS[1] * St["style_mom"] + WEIGHTS[2] * St["sector_rot"]
    return zdaily(fw)


def evaluate(S, R, B, tag, top_k, min_hold):
    exc, m, _ = wfb.backtest_holding(S, R, B, top_k=top_k, smooth=1, min_hold=min_hold, thresh=0.0)
    boot = wfb.block_bootstrap(exc, block=5, n=5000)
    return {"tag": tag, "ann_excess_wc": m["ann_excess_wc"], "sharpe": m["sharpe_excess"],
            "win_rate": m["win_rate"], "turnover": m["avg_turnover"], "n_days": m["n_days"],
            "boot_ann": boot["ann_excess_mean"], "boot_ci": boot["ann_excess_ci95"],
            "p_gt0": boot["p_ann_gt0"]}


def align(S, cols):
    """把信号 reindex 到可成交行业列并逐日 z 分。"""
    return zdaily(S.reindex(columns=cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr-etf", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--repr-stock", default=os.path.join(HERE, "data", "repr_market.npz"))
    ap.add_argument("--merged-etf", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--with-gbdt", action="store_true")
    ap.add_argument("--tag", default="ens_v2")
    args = ap.parse_args()

    # 交易口径: ETF 可成交行业收益
    _, _, _, syms_e, secs_e = load_repr(args.repr_etf)
    sym2sec = dict(zip(syms_e, secs_e))
    merged = pd.read_parquet(args.merged_etf)
    R, B = wfb.build_sector_returns(merged, sym2sec)
    cols = list(R.columns)
    print(f"可成交行业 {cols}  R {R.shape}")

    model = "gbdt" if args.with_gbdt else "ridge"
    SA = align(track_signal(args.repr_etf, model), cols)     # A: ETF 原生
    SB = align(track_signal(args.repr_stock, model), cols)   # B: 成分股宽截面 -> 映射到 ETF 行业
    print(f"A轨(ETF) {SA.shape}  B轨(股票) {SB.shape}")

    grid = [(1.0, 0.0, "A_only_etf"), (0.7, 0.3, "ens_0.7A_0.3B"),
            (0.5, 0.5, "ens_0.5A_0.5B"), (0.3, 0.7, "ens_0.3A_0.7B"),
            (0.0, 1.0, "B_only_stock")]
    results = []
    for wA, wB, name in grid:
        S = zdaily(wA * SA.fillna(0.0) + wB * SB.fillna(0.0))
        results.append(evaluate(S, R, B, name, args.top_k, args.min_hold))

    df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print(f"\n===== 双口径集成 (top{args.top_k} 持有>={args.min_hold}天, T+1/涨跌停/5bps, model={model}) =====")
    print(df[["tag", "ann_excess_wc", "sharpe", "win_rate", "turnover", "p_gt0", "boot_ci"]].to_string(index=False))
    out = os.path.join(HERE, "data", f"dualtrack_{args.tag}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
