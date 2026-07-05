"""B1: 成本感知组合优化 —— 用「均值-方差 aim 组合 + Garleanu-Pedersen 部分调仓」
替代 top-k+EWMA 的启发式, 把交易成本直接写进动态优化, 最大化净夏普。

成本是 binding 约束, 原则上应优化  max_w  wᵀμ − (γ/2)wᵀΣw − cost·‖Δw‖₁。
Garleanu & Pedersen (2013) 证明: 线性成本 + 二次风险下, 最优是每日按固定比例 κ 朝
「aim 组合」收敛:  w_t = (1-κ)·w_{t-1} + κ·aim_t,  aim_t ∝ Σ_t⁻¹ μ_t  (市场中性化, 单位杠杆)。
κ 越小=越省成本但跟踪越慢; κ 由「信号衰减 vs 成本」决定 -> 扫 κ 取净夏普最优。

对照三种 aim 以隔离各组件价值:
  - aim_signal : Σ=I (=z_neutral, 纯信号),  纯启发式上限
  - aim_mv     : Σ⁻¹μ 风险模型(滚动协方差+对角收缩)
并与 harvest_ic 的最佳启发式(z_neutral_sm5_rb5)对齐成本口径直接比净夏普。

用法:
  python cost_aware_opt.py --repr data/repr_market_bs.npz --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --cost-bps 1.5 --tag market_bs_c1p5
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import walk_forward_scores_fast
from walk_forward_bootstrap import (TASKS, TRADING_DAYS_YEAR, block_bootstrap,
                                    build_sector_returns)

HERE = os.path.dirname(os.path.abspath(__file__))


def _ann_sharpe(r):
    r = np.asarray(r, float)
    return float(r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(TRADING_DAYS_YEAR))


def neutralize_unit(w: np.ndarray) -> np.ndarray:
    """市场中性(sum=0) + 单位总杠杆(‖w‖₁=1)。"""
    w = w - w.mean()
    s = np.abs(w).sum()
    return w / s if s > 1e-12 else w


def run_dynamic(S, R, B, cost, aim_mode="mv", kappa=0.3, cov_win=60, shrink=0.6,
                min_buyable=0.5):
    """逐日动态调仓。返回 (net, gross, turn, dates)。"""
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S.loc[common, cols], R.loc[common, cols], B.loc[common, cols]
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)
    Rv = R.values
    p = len(cols)
    w_prev = np.zeros(p)
    nets, grosses, turns, du = [], [], [], []
    for i, d in enumerate(common):
        rrow = R.loc[d, cols].values.astype(float)
        ok = np.array([(B.loc[d, c] >= min_buyable) and np.isfinite(rrow[j])
                       for j, c in enumerate(cols)])
        if ok.sum() < 4:
            continue
        mu = Sz.loc[d].values.astype(float)
        mu = np.where(ok, mu, 0.0)
        if aim_mode == "signal":
            aim = neutralize_unit(mu)
        else:                                                # mean-variance aim
            lo = max(0, i - cov_win)
            hist = Rv[lo:i][:, ok]
            hist = hist[np.isfinite(hist).all(1)]
            if len(hist) >= 10:
                C = np.cov(hist, rowvar=False)
                C = (1 - shrink) * C + shrink * np.diag(np.diag(C) + 1e-6)
                try:
                    inv_mu = np.linalg.solve(C, mu[ok])
                except np.linalg.LinAlgError:
                    inv_mu = mu[ok]
            else:
                inv_mu = mu[ok]
            aim = np.zeros(p)
            aim[ok] = inv_mu
            aim = neutralize_unit(aim)
        w = (1 - kappa) * w_prev + kappa * aim
        w = np.where(ok, w, 0.0)                              # 不可交易清零
        turn = float(np.abs(w - w_prev).sum())
        gross = float(np.nansum(w * np.where(np.isfinite(rrow), rrow, 0.0)))
        nets.append(gross - turn * cost)
        grosses.append(gross); turns.append(turn); du.append(str(d))
        w_prev = w
    return np.array(nets), np.array(grosses), np.array(turns), du


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market_bs.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--external-signal", default=None,
                    help="若给定 parquet[date,sector,score], 用它做信号(替代 Kronos), sym2sec 从 labels 取")
    ap.add_argument("--tag", default="market_bs_c1p5")
    args = ap.parse_args()
    cost = args.cost_bps / 1e4

    if args.external_signal:                                  # 外部信号(如从零 TF)
        lab = pd.read_parquet(args.labels)
        sym2sec = dict(zip(lab["symbol"].astype(str), lab["sector"].astype(str)))
        merged = pd.read_parquet(args.merged)
        R, B = build_sector_returns(merged, sym2sec)
        ext = pd.read_parquet(args.external_signal)
        ext["date"] = pd.to_datetime(ext["date"]).dt.date
        S = ext.pivot_table(index="date", columns="sector", values="score").sort_index()
        print(f"外部信号 S {S.shape} cost={args.cost_bps}bps src={os.path.basename(args.external_signal)}")
    else:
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
        S = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                     target_idx=TASKS.index(args.target),
                                     retrain_every=args.retrain_every)
        S.index = [uniq_dates[c] for c in S.index]
        print(f"信号 S {S.shape} cost={args.cost_bps}bps")

    out = {"tag": args.tag, "target": args.target, "cost_bps": args.cost_bps, "configs": {}}
    best = None
    for aim_mode in ["signal", "mv"]:
        for kappa in [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
            shrinks = [0.6] if aim_mode == "mv" else [0.0]
            for shrink in shrinks:
                net, gross, turn, du = run_dynamic(S, R, B, cost, aim_mode, kappa, shrink=shrink)
                b = block_bootstrap(net)
                key = f"{aim_mode}_k{kappa}" + (f"_sh{shrink}" if aim_mode == "mv" else "")
                rec = {"aim": aim_mode, "kappa": kappa, "shrink": shrink,
                       "gross_ann": float(gross.mean() * TRADING_DAYS_YEAR), "gross_sharpe": _ann_sharpe(gross),
                       "net_ann": float(net.mean() * TRADING_DAYS_YEAR), "net_sharpe": _ann_sharpe(net),
                       "avg_turnover": float(turn.mean()), "net_ci95": b["ann_excess_ci95"],
                       "net_p_gt0": b["p_ann_gt0"], "ret_series": [float(x) for x in net]}
                out["configs"][key] = rec
                print(f"[{key:16s}] netAnn={rec['net_ann']:+.4f} netSh={rec['net_sharpe']:+.2f} "
                      f"turn={rec['avg_turnover']:.3f} CI[{b['ann_excess_ci95'][0]:+.3f},{b['ann_excess_ci95'][1]:+.3f}] P>0={b['p_ann_gt0']:.2f}")
                score = b["ann_excess_ci95"][0]
                if best is None or score > best[1]:
                    best = (key, score)
    out["best"] = best[0]
    print(f"\n最佳(净CI下界): {best[0]} -> {out['configs'][best[0]]['net_sharpe']:.2f} 夏普, "
          f"净CI下界 {best[1]:+.3f}")
    p = os.path.join(HERE, "data", f"costopt_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
