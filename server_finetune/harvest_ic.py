"""T2/A1: 把 T1 证明「跨 regime 稳健显著」的截面 IC 高效兑现成收益。

T1 结论: 编码器对行业的截面排序力(RankIC)在 6.4 年/多 regime 上 t=3.2 显著, 且每个子区间(含2022熊市)
都为正。之前组合收益在2022坍塌, 根因不是信号失效, 而是 long-only top-3 集中持仓:
  - "13选2-3"把微小但真实的 IC(~0.026) 淹没在个体噪声里;
  - 熊市里 long-only 的方向暴露整体亏钱, 与相对排序无关。

本脚本对比几种组合构造如何兑现同一套信号 S(target=sector_rot, walk-forward Ridge, 与之前完全一致),
重点是把方向暴露剥离、把信号摊到全部行业的「市场中性因子组合」:

  C0 long_only_topk   : 旧法 = 等权持有 top-k 行业, 超额=组合-等权基准(含方向暴露残差)
  C1 longshort_kk     : 多 top-k / 空 bottom-k, 美元中性(剥离市场beta)
  C2 rank_neutral     : 全 13 行业按截面排序居中后线性加权, sum(w)=0 (纯因子组合)
  C3 z_neutral        : 全 13 行业按截面 z-score 加权, sum(w)=0, 再单位化总杠杆

每种都按换手计 5bps 单边成本, 出 block-bootstrap 95%CI 与 P(年化>0); 对最佳构造再做 3 段 regime 分解。
A股不能裸卖空个股 -> 中性/多空属研究口径(可经股指期货近似对冲), 在报告里如实标注。

用法:
  python harvest_ic.py --repr data/repr_market_bs.npz --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import walk_forward_scores_fast
from walk_forward_bootstrap import (TASKS, TRADING_DAYS_YEAR, ONE_WAY,
                                    block_bootstrap, build_sector_returns)

HERE = os.path.dirname(os.path.abspath(__file__))


def _metrics(ret: np.ndarray, turn: np.ndarray) -> dict:
    ret = np.asarray(ret)
    eq = np.cumprod(1 + ret)
    return {
        "ann": float(ret.mean() * TRADING_DAYS_YEAR),
        "sharpe": float(ret.mean() / (ret.std(ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)),
        "win_rate": float((ret > 0).mean()),
        "avg_turnover": float(np.mean(turn)),
        "n_days": int(len(ret)),
        "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
    }


def _weights_for(name, Sz_row, ok_cols, top_k):
    """给定某日截面标准化分数(Series, index=sector), 返回该日权重 dict(sector->w)。
    仅在 ok_cols(当日可交易、收益非NaN)上构造; 不可交易行业权重置0。"""
    s = Sz_row[ok_cols].astype(float)
    n = len(s)
    w = pd.Series(0.0, index=ok_cols)
    if n == 0:
        return w
    order = s.sort_values(ascending=False)
    if name == "long_only_topk":
        sel = order.head(top_k).index
        w[sel] = 1.0 / len(sel)                       # 纯多头, sum=1
    elif name == "longshort_kk":
        k = min(top_k, n // 2)
        if k >= 1:
            longs, shorts = order.head(k).index, order.tail(k).index
            w[longs] = 0.5 / k
            w[shorts] = -0.5 / k                      # 美元中性, 总杠杆1(各边0.5)
    elif name == "rank_neutral":
        r = s.rank()
        c = r - r.mean()                              # 居中 -> sum=0
        denom = c.abs().sum()
        if denom > 0:
            w = (c / denom).reindex(ok_cols).fillna(0.0)  # 总杠杆1
    elif name == "z_neutral":
        c = s - s.mean()                              # 已近似中心, 再去均值确保 sum=0
        denom = c.abs().sum()
        if denom > 0:
            w = (c / denom).reindex(ok_cols).fillna(0.0)
    return w


def run_construction(name, S, R, B, top_k=3, min_buyable=0.5, smooth=1, rebal_every=1, one_way=ONE_WAY):
    """逐日构造权重并计毛/净收益。中性组合(sum w=0)收益即超额; long_only 减等权基准。
    换手控制: smooth=EWMA span 平滑信号; rebal_every=每 k 日才重算目标权重(其间持有不变)。
    one_way: 单边成本(小数), ETF 价差小 -> 可调低。返回 (net_ret, gross_ret, turns, dates)。"""
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S.loc[common, cols], R.loc[common, cols], B.loc[common, cols]
    if smooth > 1:
        S = S.ewm(span=smooth, min_periods=1).mean()
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)

    prev_w = pd.Series(0.0, index=cols)
    cur_w = pd.Series(0.0, index=cols)
    nets, grosses, turns, dates_used = [], [], [], []
    for i, d in enumerate(common):
        ok = [c for c in cols if (B.loc[d, c] >= min_buyable) and not np.isnan(R.loc[d, c])]
        if len(ok) < 4:
            continue
        if i % rebal_every == 0:                       # 仅再平衡日重算目标权重
            cur_w = _weights_for(name, Sz.loc[d], ok, top_k).reindex(cols).fillna(0.0)
        turn = float((cur_w - prev_w).abs().sum())
        gross = float((cur_w * R.loc[d, cols].fillna(0.0)).sum())
        if name == "long_only_topk":
            gross -= float(R.loc[d, ok].mean())        # 超额 = 组合 - 等权基准
        grosses.append(gross)
        nets.append(gross - turn * one_way)
        turns.append(turn)
        dates_used.append(d)
        prev_w = cur_w
    return np.array(nets), np.array(grosses), np.array(turns), [str(x) for x in dates_used]


def subperiod_boot(ret, dates_used, n_seg=3):
    idx = np.arange(len(ret))
    segs = []
    for si, part in enumerate(np.array_split(idx, n_seg), 1):
        r = ret[part]
        b = block_bootstrap(r)
        segs.append({"seg": si, "days": int(len(r)), "start": dates_used[part[0]],
                     "end": dates_used[part[-1]], "ann": float(r.mean() * TRADING_DAYS_YEAR),
                     "boot_ann": b["ann_excess_mean"], "ci": b["ann_excess_ci95"],
                     "p_gt0": b["p_ann_gt0"]})
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market_bs.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--cost-bps", type=float, default=5.0, help="单边成本(bps), ETF 价差小可调低")
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    one_way = args.cost_bps / 1e4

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
    print(f"信号 S {S.shape} | 收益 R {R.shape} | target={args.target}")

    # (构造, smooth, rebal_every): 先看每日(原始, 高换手), 再看周频+平滑(低换手)
    configs = [("long_only_topk", 1, 1), ("long_only_topk", 5, 1),
               ("longshort_kk", 1, 1), ("longshort_kk", 5, 5),
               ("rank_neutral", 1, 1), ("rank_neutral", 5, 5), ("rank_neutral", 10, 10),
               ("z_neutral", 1, 1), ("z_neutral", 5, 5), ("z_neutral", 10, 10)]
    out = {"tag": args.tag, "target": args.target, "cost_bps": args.cost_bps, "constructions": {}}
    best = None
    for name, sm, rb in configs:
        key = f"{name}_sm{sm}_rb{rb}"
        net, gross, turn, du = run_construction(name, S, R, B, args.top_k, smooth=sm, rebal_every=rb, one_way=one_way)
        mnet, mgr = _metrics(net, turn), _metrics(gross, turn)
        b = block_bootstrap(net)
        bg = block_bootstrap(gross)
        rec = {"smooth": sm, "rebal_every": rb,
               "gross_ann": mgr["ann"], "gross_sharpe": mgr["sharpe"], "gross_p_gt0": bg["p_ann_gt0"],
               "net_ann": mnet["ann"], "net_sharpe": mnet["sharpe"], "avg_turnover": mnet["avg_turnover"],
               "max_drawdown": mnet["max_drawdown"],
               "net_boot_ann": b["ann_excess_mean"], "net_ci": b["ann_excess_ci95"],
               "net_p_gt0": b["p_ann_gt0"], "net_sharpe_ci": b["sharpe_ci95"],
               "ret_series": [float(x) for x in net]}      # 供 T3 Deflated Sharpe 用
        out["constructions"][key] = rec
        print(f"\n[{key:22s}] GROSS ann={mgr['ann']:+.4f} sh={mgr['sharpe']:+.2f} P>0={bg['p_ann_gt0']:.2f}"
              f" | NET ann={mnet['ann']:+.4f} sh={mnet['sharpe']:+.2f} turn={mnet['avg_turnover']:.2f}"
              f" CI[{b['ann_excess_ci95'][0]:+.3f},{b['ann_excess_ci95'][1]:+.3f}] P>0={b['p_ann_gt0']:.2f}")
        score = b["ann_excess_ci95"][0]                # 以净 CI 下界排最佳(最稳健)
        if best is None or score > best[1]:
            best = (key, score, net, du)

    # 最佳构造的 3 段 regime 分解
    bname, _, bret, bdu = best
    segs = subperiod_boot(bret, bdu)
    out["best"] = bname
    out["best_subperiods"] = segs
    print(f"\n===== 最佳构造 [{bname}] 分 regime(3等分) =====")
    for s in segs:
        print(f"  seg{s['seg']} {s['start']}~{s['end']} ({s['days']}d): ann={s['ann']:+.4f} "
              f"CI[{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] P(>0)={s['p_gt0']:.3f}")

    p = os.path.join(HERE, "data", f"harvest_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
