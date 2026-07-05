"""D 截面粒度 + 行业/波动中性化: 排序前把个股分数对「行业 + 波动」做截面中性化, 消除风格暴露,
抬升纯 alpha 夏普/降回撤。对照 raw / 行业中性 / 行业+波动中性, 均带 EWMA 平滑再回测。

用法:
  python neutralize_stock.py --sig data/stocksig_market_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --cost-bps 5 --smooth 30 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from stock_bt import smooth_score
from stock_xs_tf import backtest_stock

HERE = os.path.dirname(os.path.abspath(__file__))


def add_vol(sig: pd.DataFrame, win=20) -> pd.DataFrame:
    sig = sig.sort_values(["symbol", "date"]).copy()
    sig["vol"] = sig.groupby("symbol")["ret_pm"].transform(
        lambda s: s.shift(1).rolling(win, min_periods=5).std())
    sig["vol"] = sig["vol"].fillna(sig["vol"].median())
    return sig


def neutralize(sig: pd.DataFrame, mode: str) -> pd.DataFrame:
    """mode: raw / sector / sectorvol。逐日截面中性化 score。"""
    sig = sig.copy()
    if mode == "raw":
        return sig
    parts = []
    for d, g in sig.groupby("date"):
        g = g.copy()
        s = g["score"].astype(float).values
        if mode in ("sector", "sectorvol"):
            g["_sec_mean"] = g.groupby("sector")["score"].transform("mean")
            s = s - g["_sec_mean"].values
        if mode == "sectorvol":
            v = g["vol"].astype(float).values
            v = (v - v.mean()) / (v.std() + 1e-9)
            denom = float((v * v).sum()) + 1e-9
            beta = float((s * v).sum()) / denom      # 截面回归 score~vol 的斜率
            s = s - beta * v
        g["score"] = s
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", default=os.path.join(HERE, "data", "stocksig_market_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--smooth", type=int, default=30)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()

    sig = pd.read_parquet(args.sig)
    lab = pd.read_parquet(args.labels)
    sym2sec = dict(zip(lab["symbol"].astype(str), lab["sector"].astype(str)))
    sig["symbol"] = sig["symbol"].astype(str)
    sig["sector"] = sig["symbol"].map(sym2sec)
    sig = sig.dropna(subset=["sector"])
    sig = add_vol(sig)
    print(f"样本 {len(sig)} 股 {sig['symbol'].nunique()} 行业 {sig['sector'].nunique()}", flush=True)

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "smooth": args.smooth, "variants": {}}
    for mode in ["raw", "sector", "sectorvol"]:
        sv = neutralize(sig, mode)
        sv = smooth_score(sv, args.smooth)
        res = backtest_stock(sv["score"].values, sv["ret_pm"].values, sv["date"].values,
                             sv["symbol"].values, args.cost_bps, k=args.decile)
        out["variants"][mode] = res
        lo, ls = res["long_only"], res["long_short"]
        print(f"[{mode:10s}] RankIC={res['rank_ic']:.4f}(t={res['rank_ic_t']:.1f}) "
              f"LS netSh={ls['net_sharpe']:+.2f} ann={ls['net_ann']:+.3f} CIlo={ls['ci_lo']:+.3f} "
              f"turn={ls['turnover']:.2f} | LO netSh={lo['net_sharpe']:+.2f} ann={lo['net_ann']:+.3f}", flush=True)

    p = os.path.join(HERE, "data", f"neutralize_stock_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
