"""主线 C: ETF 真实可成交性回测 —— 把「成分股截面超额」压到「真实可下单 ETF」上。

核心问题: 之前全市场里程碑 (+12%/P96.7%) 用的是「成分股等权篮子」收益, 假设能买到每个行业
的全部成分股。真实交易只能买行业 ETF。本脚本用**同一个 Kronos 编码器融合信号 S**, 分别在:
  - R_basket: 成分股等权篮子 (原口径, build_market 的 378 股)
  - R_etf:    真实行业 ETF 等权 (本口径, 17 只 ETF / 11 行业)
两套收益上回测, 在**完全相同的 sector 全集**(11 个有 ETF 的行业)上选 top_k, 量化:
  「换成真实可成交标的后, 还剩多少 alpha」。

并对两套口径都做 5/10/20 bps 成本敏感性 (ETF 冲击成本/滑点近似) + block bootstrap 显著性。

复用 walk_forward_bootstrap (T+1/涨跌停/walk-forward/bootstrap) 与 fusion_strategy (三目标等权融合)。

用法 (服务器, repr_market.npz 所在):
  python etf_tradability.py --repr data/repr_market.npz \
      --basket data/ashare_market_5min.parquet \
      --etf data/ashare_etf_5min.parquet \
      --basket-sectors data/market_sectors.json \
      --etf-sectors data/etf_sectors.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb
import fusion_strategy as fs

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["ret_pm", "style_mom", "sector_rot"]


def log(*a):
    print(*a, flush=True)


def build_equal_fusion(repr_, Y, dates, syms, secs):
    """里程碑配置: 三目标 walk-forward Ridge, 各自行业聚合 + 日内标准化, 等权融合。"""
    sigs = {t: fs.zdaily(fs.walk_forward_pred(repr_, Y, dates, syms, secs, i, "ridge"))
            for i, t in enumerate(TASKS)}
    return sigs["ret_pm"] + sigs["style_mom"] + sigs["sector_rot"]


def sector_ic(S, R):
    """信号 S 与持有收益 R 的日度截面 Spearman rank-IC 均值 (跨 sector)。
    >0 表示信号正确预测行业相对强弱; <0 表示系统性做反 (口径/风格错配)。"""
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    ss, rr = S.loc[common, cols], R.loc[common, cols]
    ics = []
    for d in common:
        a, b = ss.loc[d], rr.loc[d]
        m = (~a.isna()) & (~b.isna())
        if m.sum() >= 4:
            ics.append(a[m].rank().corr(b[m].rank()))
    ics = [x for x in ics if not np.isnan(x)]
    return float(np.mean(ics)) if ics else float("nan")


def ev(S, R, B, cost_bps, top_k=2, min_hold=3, smooth=1, nboot=5000):
    """固定里程碑配置, 在给定收益口径 + 成本下回测 + bootstrap。"""
    old = wfb.ONE_WAY
    wfb.ONE_WAY = cost_bps / 1e4
    try:
        exc, m, du = wfb.backtest_holding(S, R, B, top_k=top_k, smooth=smooth,
                                          min_hold=min_hold, thresh=0.0)
        boot = wfb.block_bootstrap(exc, block=5, n=nboot)
    finally:
        wfb.ONE_WAY = old
    return {
        "cost_bps": cost_bps, "ann_excess_wc": m["ann_excess_wc"],
        "sharpe": m["sharpe_excess"], "win_rate": m["win_rate"],
        "turnover": m["avg_turnover"], "max_dd": m["max_drawdown"], "n_days": m["n_days"],
        "boot_ann": boot["ann_excess_mean"], "boot_ci": boot["ann_excess_ci95"],
        "p_gt0": boot["p_ann_gt0"],
    }, exc, du


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market.npz"))
    ap.add_argument("--basket", default=os.path.join(HERE, "data", "ashare_market_5min.parquet"))
    ap.add_argument("--etf", default=os.path.join(HERE, "data", "ashare_etf_5min.parquet"))
    ap.add_argument("--basket-sectors", default=os.path.join(HERE, "data", "market_sectors.json"))
    ap.add_argument("--etf-sectors", default=os.path.join(HERE, "data", "etf_sectors.json"))
    ap.add_argument("--costs", default="0,5,10,20", help="逗号分隔 bps 网格")
    ap.add_argument("--tag", default="market")
    args = ap.parse_args()
    costs = [float(c) for c in args.costs.split(",")]

    # ---- 信号 S (里程碑三目标等权融合) ----
    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    log(f"[repr] {repr_.shape}  sectors={sorted(set(secs))}")
    S = build_equal_fusion(repr_, Y, dates, syms, secs)
    log(f"[signal] S {S.shape} 三目标等权融合 done")

    # ---- 两套收益口径 ----
    basket_map = json.load(open(args.basket_sectors))
    sym2sec_basket = {s: sec for sec, syms_ in basket_map.items() for s in syms_}
    etf_map = json.load(open(args.etf_sectors))
    sym2sec_etf = {s: sec for sec, syms_ in etf_map.items() for s in syms_}

    R_b, B_b = wfb.build_sector_returns(pd.read_parquet(args.basket), sym2sec_basket)
    R_e, B_e = wfb.build_sector_returns(pd.read_parquet(args.etf), sym2sec_etf)

    # 在完全相同的 sector 全集 (ETF 覆盖的 11 个行业) 上对比, 排除 09/13
    common = [c for c in R_e.columns if c in R_b.columns]
    R_b, B_b = R_b[common], B_b[common]
    R_e, B_e = R_e[common], B_e[common]
    log(f"[returns] 共同行业 {len(common)} 个: {common}")
    log(f"  basket R {R_b.shape}  etf R {R_e.shape}")

    # ---- 对两套口径跑成本网格 ----
    results = {"tag": args.tag, "common_sectors": common, "basket": [], "etf": []}
    eq_store = {}
    for label, R, B in [("basket", R_b, B_b), ("etf", R_e, B_e)]:
        log(f"\n===== 口径 [{label}] =====")
        for c in costs:
            rec, exc, du = ev(S, R, B, c)
            results[label].append(rec)
            if c in (5.0, 10.0):
                eq_store[f"{label}_{int(c)}bps"] = {
                    "equity": np.cumprod(1 + exc).tolist(), "dates": du}
            log(f"  {c:>4.0f}bps: 年化={rec['ann_excess_wc']:+.4f} 夏普={rec['sharpe']:.2f} "
                f"P(>0)={rec['p_gt0']:.3f} 换手={rec['turnover']:.3f} CI={[round(x,3) for x in rec['boot_ci']]}")

    # ---- 诊断: 截面 IC + 反向信号 (区分「口径错配可修复」vs「对ETF纯无效」) ----
    ic_b, ic_e = sector_ic(S, R_b), sector_ic(S, R_e)
    log(f"\n===== 诊断: 信号-收益截面 rank-IC 均值 =====")
    log(f"  basket: {ic_b:+.4f}   etf: {ic_e:+.4f}")
    flip = []
    for c in (0.0, 5.0):
        rec, _, _ = ev(-S, R_e, B_e, c)
        flip.append(rec)
        log(f"  [ETF 反向信号 -S] {c:>4.0f}bps: 年化={rec['ann_excess_wc']:+.4f} P(>0)={rec['p_gt0']:.3f}")
    results["diagnostics"] = {"ic_basket": ic_b, "ic_etf": ic_e, "etf_flip": flip}

    results["equity"] = eq_store
    out = os.path.join(HERE, "data", f"etf_tradability_{args.tag}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    log(f"\n[saved] {out}")

    # ---- 衰减汇总 ----
    log("\n===== 可成交性衰减 (同一信号, 相同 sector 全集) =====")
    log(f"{'cost':>6} | {'basket年化':>10} | {'etf年化':>10} | {'剩余比例':>8} | {'etf P(>0)':>9}")
    bmap = {r["cost_bps"]: r for r in results["basket"]}
    emap = {r["cost_bps"]: r for r in results["etf"]}
    for c in costs:
        b, e = bmap[c]["ann_excess_wc"], emap[c]["ann_excess_wc"]
        ratio = (e / b) if abs(b) > 1e-6 else float("nan")
        log(f"{c:>6.0f} | {b:>+10.4f} | {e:>+10.4f} | {ratio:>7.1%} | {emap[c]['p_gt0']:>9.3f}")


if __name__ == "__main__":
    main()
