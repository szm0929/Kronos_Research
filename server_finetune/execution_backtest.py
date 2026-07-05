"""P1 撮合级回测: 在 walk-forward 严谨框架上叠加真实交易摩擦与资金容量约束。

回应「距离实盘的最后一道坎」: 此前回测用固定 5bps 单边成本, 未刻画
  - 买卖价差 / 滑点 (spread)
  - 市场冲击 (impact, 随下单额 / 日成交额比例 sqrt 放大)
  - 资金容量 (AUM 越大, 冲击越大, 净超额随规模衰减)
  - 流动性门槛 (剔除日均成交额过低、无法承载的 ETF)
  - ETF 申赎折溢价 (无 iNAV 数据, 以固定往返折损保守计, 可配置)

做法: 复用 walk_forward_bootstrap 的信号/持仓/涨跌停逻辑, 把「固定 ONE_WAY 成本」
替换为「按当日被交易 ETF 的成交额 + 下单额动态计算的逐腿成本」, 并对一组 AUM 规模
做容量扫描, 输出 净含成本年化超额 / 夏普 / bootstrap P 值随资金规模的衰减曲线。

用法:
  python execution_backtest.py --repr data/repr_etf_zs.npz \
      --merged data/ashare_etf_5min.parquet --labels data/labels_etf_5min.parquet \
      --tag etf_zs --weights 0.2 0.3 0.5 --top-k 3 --min-hold 3 \
      --aum 1e6 1e7 5e7 1e8 3e8 1e9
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
NOON_START = "13:00"


def build_member_adv(merged: pd.DataFrame, sym2sec: dict, adv_win: int = 20) -> tuple[dict, pd.DataFrame]:
    """每只 ETF 的日成交额(money) + 行业成分映射。

    返回:
      sec2members: {sector: [etf_syms]}  (有 sector 映射且有数据的成分)
      adv: DataFrame[date, etf_sym] = 该 ETF 截至当日的 adv_win 日均成交额(元), 用于冲击/流动性。
    """
    m = merged.copy()
    m["timestamps"] = pd.to_datetime(m["timestamps"])
    m["date"] = m["timestamps"].dt.date
    # 当日成交额: 优先 amount(元); 缺失时用 close*volume 近似
    if "amount" in m.columns and m["amount"].notna().any():
        daily_amt = m.groupby(["symbol", "date"])["amount"].sum()
    else:
        m["amt_approx"] = m["close"] * m["volume"]
        daily_amt = m.groupby(["symbol", "date"])["amt_approx"].sum()
    amt = daily_amt.reset_index(name="amt")
    amt["sector"] = amt["symbol"].map(sym2sec)
    amt = amt.dropna(subset=["sector"])

    # 每 ETF 的 trailing ADV (含当日, 最少 1 日)
    amt = amt.sort_values(["symbol", "date"])
    amt["adv"] = (amt.groupby("symbol")["amt"]
                  .transform(lambda s: s.rolling(adv_win, min_periods=1).mean()))
    adv = amt.pivot(index="date", columns="symbol", values="adv").sort_index()

    sec2members: dict[str, list] = {}
    for sym, sec in sym2sec.items():
        if sym in adv.columns:
            sec2members.setdefault(sec, []).append(sym)
    return sec2members, adv


def leg_cost_bps(participation: float, spread_bps: float, impact_bps: float,
                 commission_bps: float) -> float:
    """单腿(单边)成本(bps): 佣金 + 半价差 + sqrt 冲击。

    participation = 本腿下单额 / 该 ETF 当日 ADV。冲击用 Almgren 平方根律近似。
    """
    p = max(participation, 0.0)
    return commission_bps + 0.5 * spread_bps + impact_bps * np.sqrt(p)


def backtest_execution(S, R, B, sec2members, adv, aum,
                       top_k=3, min_hold=3, thresh=0.0, min_buyable=0.5,
                       spread_bps=8.0, impact_bps=15.0, commission_bps=1.0,
                       premium_bps=0.0):
    """与 wfb.backtest_holding 同逻辑, 但用按 AUM/成交额动态计算的逐腿成本替换固定成本。

    每次换仓: 卖出旧持仓 sector 的全部成分腿 + 买入新持仓 sector 的全部成分腿,
    每腿成本随 (该腿下单额 / 该 ETF 当日 ADV) 的平方根放大(冲击), 叠加价差/佣金/折溢价。
    返回 净超额日收益序列 exc 与统计指标。
    """
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S.loc[common, cols], R.loc[common, cols], B.loc[common, cols]
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)

    adv_dates = list(adv.index)

    def adv_on(sym, d):
        # 取 <= d 的最近一条 ADV; 无则 NaN
        if sym not in adv.columns:
            return np.nan
        s = adv[sym]
        s = s[s.index <= d]
        return float(s.iloc[-1]) if len(s) else np.nan

    def sector_leg_cost(sec, d):
        """卖出/买入一个 sector(占 AUM 的 1/top_k, 成分内等权)的单边成本率(小数)。"""
        members = [s for s in sec2members.get(sec, [])]
        if not members:
            return spread_bps * 1e-4  # 退化: 仅价差
        notional_sec = aum / top_k
        per = notional_sec / len(members)
        costs = []
        for sym in members:
            a = adv_on(sym, d)
            part = per / a if (a and a > 0) else 1.0
            costs.append(leg_cost_bps(part, spread_bps, impact_bps, commission_bps))
        return float(np.mean(costs)) * 1e-4

    held, age = [], 0
    port, bench, turn, daily_cost = [], [], [], []
    dates_used = []
    for d in common:
        sc = Sz.loc[d]
        ok = [c for c in cols if (B.loc[d, c] >= min_buyable) and not np.isnan(R.loc[d, c])]
        if not ok:
            continue
        cand = list(sc[ok].sort_values(ascending=False).head(top_k).index)
        if not held:
            new = cand
            traded_in, traded_out = set(new), set()
        elif age < min_hold:
            new, traded_in, traded_out = held, set(), set()
        else:
            cur_s, cand_s = sc[held].mean(), sc[cand].mean()
            if cand_s - cur_s > thresh and set(cand) != set(held):
                new = cand
                traded_in = set(new) - set(held)
                traded_out = set(held) - set(new)
            else:
                new, traded_in, traded_out = held, set(), set()
        age = age + 1 if (set(new) == set(held) and held) else 0
        held = new

        # 成本: 卖出腿(traded_out) + 买入腿(traded_in), 各按 sector 成本率; 叠加往返折溢价
        cost = 0.0
        for sec in traded_out:
            cost += sector_leg_cost(sec, d) / top_k + premium_bps * 1e-4 / top_k
        for sec in traded_in:
            cost += sector_leg_cost(sec, d) / top_k + premium_bps * 1e-4 / top_k
        sw = len(traded_in) / max(top_k, 1)

        port.append(R.loc[d, held].mean() - cost)
        bench.append(R.loc[d].mean())
        turn.append(sw)
        daily_cost.append(cost)
        dates_used.append(d)

    port, bench = np.array(port), np.array(bench)
    exc = port - bench
    metrics = {
        "ann_excess_wc": float(np.mean(exc) * wfb.TRADING_DAYS_YEAR),
        "sharpe_excess": float(np.mean(exc) / (np.std(exc, ddof=1) + 1e-9) * np.sqrt(wfb.TRADING_DAYS_YEAR)),
        "win_rate": float((exc > 0).mean()),
        "avg_turnover": float(np.mean(turn)),
        "avg_daily_cost_bps": float(np.mean(daily_cost) * 1e4),
        "n_days": int(len(exc)),
    }
    eq = np.cumprod(1 + exc)
    metrics["max_drawdown"] = float((eq / np.maximum.accumulate(eq) - 1).min())
    return exc, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min.parquet"))
    ap.add_argument("--tag", default="etf_zs")
    ap.add_argument("--weights", type=float, nargs=3, default=[0.2, 0.3, 0.5],
                    help="ret_pm style_mom sector_rot 融合权重(默认 fuse_weighted)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--aum", type=float, nargs="+",
                    default=[1e6, 1e7, 5e7, 1e8, 3e8, 1e9],
                    help="资金规模(元)容量扫描点")
    ap.add_argument("--spread-bps", type=float, default=8.0, help="买卖价差(单边半价差*2口径), 默认行业 ETF ~8bps")
    ap.add_argument("--impact-bps", type=float, default=15.0, help="冲击系数(100%%参与时的 bps)")
    ap.add_argument("--commission-bps", type=float, default=1.0, help="单边佣金(ETF 免印花, 默认 1bp)")
    ap.add_argument("--premium-bps", type=float, default=0.0, help="往返申赎折溢价折损(无 iNAV 数据时保守假设)")
    ap.add_argument("--min-adv", type=float, default=2e7, help="流动性门槛: 剔除 trailing ADV < 该值(元)的 ETF")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    merged = pd.read_parquet(args.merged)
    R, B = wfb.build_sector_returns(merged, sym2sec)
    sec2members, adv = build_member_adv(merged, sym2sec)

    # 流动性门槛: 剔除全样本中位 ADV 低于门槛的 ETF, 重算成分映射
    med_adv = adv.median(axis=0)
    keep_etfs = [s for s in adv.columns if med_adv.get(s, 0) >= args.min_adv]
    dropped = [s for s in adv.columns if s not in keep_etfs]
    sec2members = {sec: [s for s in mem if s in keep_etfs]
                   for sec, mem in sec2members.items()}
    sec2members = {sec: mem for sec, mem in sec2members.items() if mem}
    print(f"[流动性筛选] min_adv={args.min_adv:.0e} 保留 {len(keep_etfs)}/{len(adv.columns)} ETF; "
          f"剔除 {dropped}")
    print(f"[行业截面] {len(sec2members)} 个可交易行业: {sorted(sec2members)}")

    # 信号: 三目标 Ridge 加权融合
    Sr = {t: fs.zdaily(fs.walk_forward_pred(repr_, Y, dates, syms, secs, i, "ridge"))
          for i, t in enumerate(TASKS)}
    w = args.weights
    S = w[0] * Sr["ret_pm"] + w[1] * Sr["style_mom"] + w[2] * Sr["sector_rot"]

    print(f"\n===== 撮合级容量扫描 (融合权重={w}, top{args.top_k} 持有>={args.min_hold}天) =====")
    print(f"  成本模型: 佣金{args.commission_bps}bp + 半价差{args.spread_bps/2:.1f}bp + "
          f"冲击{args.impact_bps}bp*sqrt(下单额/ADV) + 往返折溢价{args.premium_bps}bp")
    header = f"  {'AUM(元)':>12} {'净年化超额':>10} {'夏普':>7} {'胜率':>6} {'换手':>6} {'日均成本bps':>11} {'P(>0)':>7} {'CI下界':>8}"
    print(header)
    rows = []
    for aum in args.aum:
        exc, m = backtest_execution(
            S, R, B, sec2members, adv, aum,
            top_k=args.top_k, min_hold=args.min_hold,
            spread_bps=args.spread_bps, impact_bps=args.impact_bps,
            commission_bps=args.commission_bps, premium_bps=args.premium_bps)
        boot = wfb.block_bootstrap(exc, block=5, n=5000)
        rec = {"aum": aum, **m, "p_gt0": boot["p_ann_gt0"],
               "ci95": boot["ann_excess_ci95"], "boot_ann": boot["ann_excess_mean"]}
        rows.append(rec)
        print(f"  {aum:>12.0e} {m['ann_excess_wc']:>+10.3f} {m['sharpe_excess']:>+7.2f} "
              f"{m['win_rate']:>6.3f} {m['avg_turnover']:>6.3f} {m['avg_daily_cost_bps']:>11.2f} "
              f"{boot['p_ann_gt0']:>7.3f} {boot['ann_excess_ci95'][0]:>+8.3f}")

    out = {"tag": args.tag, "weights": w, "top_k": args.top_k, "min_hold": args.min_hold,
           "cost_model": {"spread_bps": args.spread_bps, "impact_bps": args.impact_bps,
                          "commission_bps": args.commission_bps, "premium_bps": args.premium_bps,
                          "min_adv": args.min_adv},
           "kept_etfs": keep_etfs, "dropped_etfs": dropped,
           "n_tradable_sectors": len(sec2members), "capacity_sweep": rows}
    p = os.path.join(HERE, "data", f"execution_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
