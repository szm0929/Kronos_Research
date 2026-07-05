"""给定 merged 5min parquet + 固定 universe(symbol,sector), 构造三标签, schema 与 labels_market_5min 一致。
复用 build_market 的标签公式: ret_pm(13:00开->15:00收) / style_mom(截面去均值) / sector_rot(行业均值-截面均值)。
用于 baostock 扩展长历史(2020->今)的标签重建。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

MORNING_START, MORNING_END = "09:30", "11:30"
NOON_START, NOON_END = "13:00", "15:00"
MIN_BARS = 18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--universe", required=True, help="csv: symbol,sector")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    uni = pd.read_csv(args.universe, dtype={"symbol": str, "sector": str})
    sym2sec = dict(zip(uni["symbol"], uni["sector"]))

    m = pd.read_parquet(args.merged)
    m["timestamps"] = pd.to_datetime(m["timestamps"])
    m["date"] = m["timestamps"].dt.date
    m["hm"] = m["timestamps"].dt.strftime("%H:%M")

    rows = []
    for (sym, date), g in m.groupby(["symbol", "date"]):
        sec = sym2sec.get(sym)
        if sec is None:
            continue
        g = g.sort_values("timestamps")
        morning = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)]
        noon = g[(g["hm"] >= NOON_START) & (g["hm"] <= NOON_END)]
        if len(morning) < MIN_BARS or len(noon) < MIN_BARS:
            continue
        entry = float(noon.iloc[0]["open"]); exit_ = float(noon.iloc[-1]["close"])
        if entry <= 0:
            continue
        rows.append({"symbol": sym, "date": date, "sector": sec,
                     "n_morning": len(morning), "ret_pm": exit_ / entry - 1.0})
    lab = pd.DataFrame(rows)
    day_mean = lab.groupby("date")["ret_pm"].transform("mean")
    lab["style_mom"] = lab["ret_pm"] - day_mean
    sec_mean = lab.groupby(["date", "sector"])["ret_pm"].transform("mean")
    lab["sector_rot"] = sec_mean - day_mean
    lab = lab[["symbol", "date", "sector", "n_morning", "ret_pm", "style_mom", "sector_rot"]]
    lab.to_parquet(args.out)
    nd = lab["date"].nunique()
    print(f"标签 {len(lab)} 行 | {lab['symbol'].nunique()} 只 | {lab['sector'].nunique()} 行业 | "
          f"{nd} 交易日 | {lab['date'].min()} -> {lab['date'].max()}")
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
