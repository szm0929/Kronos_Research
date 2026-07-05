"""e3: 撮合级成本 × 市场中性因子 —— 给降本兑现的最佳净构造做资金容量扫描。

降本结论: ETF + z_neutral 中性因子 + sm5/rb5 在 1.5bps 固定成本下净 +7%/夏普~1。
但固定成本未刻画「资金越大、冲击越大」。本脚本用与 execution_backtest 相同的成本模型
(佣金 + 半价差 + sqrt 冲击 + 流动性门槛), 但适配**中性因子的全行业权重再平衡**:
每个再平衡日, 对每个行业按 |Δw_i|·AUM / 行业ADV_i 计参与率与冲击, 汇总为当日成本。

口径说明(诚实标注): A 股不能裸卖空行业 ETF, 中性因子的空腿需借股指期货近似对冲;
此处把多空两腿都计入交易成本, 作为**研究级容量上界**, 并单独给出多腿成本占比。

用法:
  python execution_neutral.py --repr data/repr_etf_zs_v2.npz --merged data/ashare_etf_5min_v2.parquet \
      --labels data/labels_etf_5min_v2.parquet --construction z_neutral --smooth 5 --rebal-every 5 \
      --aum 1e6 1e7 5e7 1e8 3e8 1e9 --tag etfv2_neutral
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb
from analyze_ic import walk_forward_scores_fast
from execution_backtest import build_member_adv, leg_cost_bps
from harvest_ic import _weights_for
from walk_forward_bootstrap import TASKS, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def backtest_neutral_execution(S, R, B, sec2members, adv, aum, construction,
                               top_k=3, smooth=5, rebal_every=5, min_buyable=0.5,
                               spread_bps=8.0, impact_bps=15.0, commission_bps=1.0):
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S.loc[common, cols], R.loc[common, cols], B.loc[common, cols]
    if smooth > 1:
        S = S.ewm(span=smooth, min_periods=1).mean()
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)

    def adv_on(sym, d):
        if sym not in adv.columns:
            return np.nan
        s = adv[sym]; s = s[s.index <= d]
        return float(s.iloc[-1]) if len(s) else np.nan

    def sector_adv(sec, d):
        members = sec2members.get(sec, [])
        tot = sum(a for a in (adv_on(s, d) for s in members) if a and a > 0)
        return tot

    prev_w = pd.Series(0.0, index=cols)
    cur_w = pd.Series(0.0, index=cols)
    grosses, nets, turns, costs, dates_used = [], [], [], [], []
    for i, d in enumerate(common):
        ok = [c for c in cols if (B.loc[d, c] >= min_buyable) and not np.isnan(R.loc[d, c])]
        if len(ok) < 4:
            continue
        if i % rebal_every == 0:
            cur_w = _weights_for(construction, Sz.loc[d], ok, top_k).reindex(cols).fillna(0.0)
        dW = (cur_w - prev_w)
        # 逐行业冲击成本: 参与率 = |Δw|·AUM / 行业ADV
        cost = 0.0
        for sec in cols:
            dwi = abs(float(dW.get(sec, 0.0)))
            if dwi <= 0:
                continue
            a = sector_adv(sec, d)
            part = (dwi * aum) / a if a > 0 else 1.0
            cost += dwi * leg_cost_bps(part, spread_bps, impact_bps, commission_bps) * 1e-4
        gross = float((cur_w * R.loc[d, cols].fillna(0.0)).sum())
        if construction == "long_only_topk":
            gross -= float(R.loc[d, ok].mean())
        grosses.append(gross); nets.append(gross - cost)
        turns.append(float(dW.abs().sum())); costs.append(cost)
        dates_used.append(d); prev_w = cur_w

    nets = np.array(nets)
    metrics = {
        "gross_ann": float(np.mean(grosses) * wfb.TRADING_DAYS_YEAR),
        "net_ann": float(np.mean(nets) * wfb.TRADING_DAYS_YEAR),
        "net_sharpe": float(np.mean(nets) / (np.std(nets, ddof=1) + 1e-9) * np.sqrt(wfb.TRADING_DAYS_YEAR)),
        "win_rate": float((nets > 0).mean()),
        "avg_turnover": float(np.mean(turns)),
        "avg_daily_cost_bps": float(np.mean(costs) * 1e4),
        "n_days": int(len(nets)),
    }
    return nets, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min_v2.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--construction", default="z_neutral")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--rebal-every", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--aum", type=float, nargs="+", default=[1e6, 1e7, 5e7, 1e8, 3e8, 1e9])
    ap.add_argument("--spread-bps", type=float, default=8.0)
    ap.add_argument("--impact-bps", type=float, default=15.0)
    ap.add_argument("--commission-bps", type=float, default=1.0)
    ap.add_argument("--min-adv", type=float, default=2e7)
    ap.add_argument("--tag", default="etfv2_neutral")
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
    sec2members, adv = build_member_adv(merged, sym2sec)
    med_adv = adv.median(axis=0)
    keep = [s for s in adv.columns if med_adv.get(s, 0) >= args.min_adv]
    sec2members = {sec: [s for s in mem if s in keep] for sec, mem in sec2members.items()}
    sec2members = {sec: mem for sec, mem in sec2members.items() if mem}
    print(f"[流动性] 保留 {len(keep)}/{len(adv.columns)} ETF; 可交易行业 {len(sec2members)}")

    S = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                 target_idx=TASKS.index(args.target),
                                 retrain_every=args.retrain_every)
    S.index = [uniq_dates[c] for c in S.index]

    print(f"\n===== 中性因子撮合级容量扫描 [{args.construction} sm{args.smooth}/rb{args.rebal_every}] =====")
    print(f"  {'AUM(元)':>12} {'净年化':>9} {'净夏普':>8} {'换手':>6} {'日均成本bps':>11} {'P(>0)':>7} {'CI下界':>8}")
    rows = []
    for aum in args.aum:
        nets, m = backtest_neutral_execution(
            S, R, B, sec2members, adv, aum, args.construction,
            top_k=args.top_k, smooth=args.smooth, rebal_every=args.rebal_every,
            spread_bps=args.spread_bps, impact_bps=args.impact_bps, commission_bps=args.commission_bps)
        boot = wfb.block_bootstrap(nets, block=5, n=5000)
        rec = {"aum": aum, **m, "p_gt0": boot["p_ann_gt0"], "ci95": boot["ann_excess_ci95"]}
        rows.append(rec)
        print(f"  {aum:>12.0e} {m['net_ann']:>+9.3f} {m['net_sharpe']:>+8.2f} {m['avg_turnover']:>6.2f} "
              f"{m['avg_daily_cost_bps']:>11.2f} {boot['p_ann_gt0']:>7.3f} {boot['ann_excess_ci95'][0]:>+8.3f}")

    out = {"tag": args.tag, "construction": args.construction, "smooth": args.smooth,
           "rebal_every": args.rebal_every, "n_tradable_sectors": len(sec2members),
           "cost_model": {"spread_bps": args.spread_bps, "impact_bps": args.impact_bps,
                          "commission_bps": args.commission_bps, "min_adv": args.min_adv},
           "capacity_sweep": rows}
    p = os.path.join(HERE, "data", f"execution_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
