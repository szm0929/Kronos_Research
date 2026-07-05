"""Task1: 把 B1 的成本感知优化(Garleanu-Pedersen 部分调仓)搬到 ETF v2(可成交, 1.5bps)。

B2 显示 ETF v2 上毛信号远强于个股(TF/中性因子净夏普 2+)。这里对三种 ETF 信号各跑 GP 优化,
看能否做出「净 95%CI 稳过 0」的可成交策略:
  - kronos_fuse3 : repr_etf_zs_v2 三标签 walk-forward Ridge -> 日内 z 等权和(对齐 B2)
  - tf_scratch   : benchsig_tfscratch_etf_v2.parquet
  - ens_zavg     : 上两者日内 z 的等权平均

GP: w_t=(1-κ)w_{t-1}+κ·aim_t, aim ∈ {signal(Σ=I), mv(Σ⁻¹μ 滚动协方差+收缩)}。
⚠️ ETF v2 干净 OOS 仅 ~344 天单一 regime, 高夏普不作显著性结论, 仅评估「可成交净 CI 能否稳过 0」。

用法:
  python gp_etf.py --cost-bps 1.5 --tag etf_v2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import daily_rank_ic, summarize, walk_forward_scores_fast
from cost_aware_opt import _ann_sharpe, run_dynamic
from walk_forward_bootstrap import TASKS, block_bootstrap, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def daily_z(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def sweep_gp(name, S, R, B, cost, out):
    one_way = cost / 1e4
    best = None
    rec = {}
    ic = daily_rank_ic(S, R)
    rec["rank_ic"] = summarize(ic)
    for aim_mode in ["signal", "mv"]:
        for kappa in [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
            shrink = 0.6 if aim_mode == "mv" else 0.0
            net, gross, turn, du = run_dynamic(S, R, B, one_way, aim_mode, kappa, shrink=shrink)
            b = block_bootstrap(net)
            key = f"{aim_mode}_k{kappa}"
            rec[key] = {"net_ann": float(net.mean() * 242), "net_sharpe": _ann_sharpe(net),
                        "gross_sharpe": _ann_sharpe(gross), "avg_turnover": float(turn.mean()),
                        "net_ci95": b["ann_excess_ci95"], "net_p_gt0": b["p_ann_gt0"],
                        "ret_series": [float(x) for x in net]}
            score = b["ann_excess_ci95"][0]
            if best is None or score > best[1]:
                best = (key, score)
    rec["best"] = best[0]; rec["best_ci_lo"] = best[1]
    out[name] = rec
    rb = rec[best[0]]
    print(f"[{name:13s}] RankIC={rec['rank_ic']['mean_ic']:.4f}(t={rec['rank_ic']['t_stat']:.2f}) "
          f"best={best[0]} netAnn={rb['net_ann']:+.4f} netSh={rb['net_sharpe']:+.2f} "
          f"turn={rb['avg_turnover']:.3f} CI[{rb['net_ci95'][0]:+.3f},{rb['net_ci95'][1]:+.3f}] "
          f"P>0={rb['net_p_gt0']:.2f} {'<<CI下界过0' if best[1] > 0 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min_v2.parquet"))
    ap.add_argument("--tf", default=os.path.join(HERE, "data", "benchsig_tfscratch_etf_v2.parquet"))
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--tag", default="etf_v2")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))
    uniq_dates = np.array(sorted(set(dates)))
    date2code = {d: i for i, d in enumerate(uniq_dates)}
    date_codes = np.array([date2code[d] for d in dates], dtype=np.int64)

    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, sym2sec)

    Sk = None
    for t in TASKS:
        s = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                     target_idx=TASKS.index(t), retrain_every=args.retrain_every)
        s.index = [uniq_dates[c] for c in s.index]
        Sk = daily_z(s) if Sk is None else Sk.add(daily_z(s), fill_value=0.0)

    tf = pd.read_parquet(args.tf)
    tf["date"] = pd.to_datetime(tf["date"]).dt.date
    Stf = tf.pivot_table(index="date", columns="sector", values="score").sort_index()

    common = Sk.index.intersection(Stf.index)
    cols = [c for c in Sk.columns if c in Stf.columns]
    Sk, Stf = Sk.loc[common, cols], Stf.loc[common, cols]
    Zk, Ztf = daily_z(Sk), daily_z(Stf)
    print(f"对齐: {len(common)} 天 × {len(cols)} 行业 | cost={args.cost_bps}bps")

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "signals": {}}
    sweep_gp("kronos_fuse3", Zk, R, B, args.cost_bps, out["signals"])
    sweep_gp("tf_scratch", Ztf, R, B, args.cost_bps, out["signals"])
    sweep_gp("ens_zavg", (Zk + Ztf) / 2.0, R, B, args.cost_bps, out["signals"])

    p = os.path.join(HERE, "data", f"gpetf_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
