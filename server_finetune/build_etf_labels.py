"""为 ETF 原生信号生成多标签 (与 labels_market_5min.parquet 同格式)。

ETF 是真实可成交标的, 在 ETF 自身 5 分钟数据上构造日内「上午->下午」标签:
  ret_pm     : 下午 13:00 开盘 -> 收盘 收益 (真实可交易)
  style_mom  : ret_pm - 当日全 ETF 截面均值 (截面动量)
  sector_rot : 同 sector ETF 均值 - 全截面均值 (行业内多 ETF 时有效, 单 ETF 时退化)

输出: data/labels_etf_5min.parquet  (symbol,date,sector,n_morning,ret_pm,style_mom,sector_rot)
配合 ashare_etf_5min.parquet 喂给 export_repr.py -> walk_forward_bootstrap.py / fusion_strategy.py,
全程复用已验证脚本, 得到「ETF 原生 + 真实可成交」的轮动信号。
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MORNING_START, MORNING_END = "09:30", "11:30"
NOON_START, NOON_END = "13:00", "15:00"
MIN_BARS = 18


def per_stock_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["timestamps"].dt.date
    df["hm"] = df["timestamps"].dt.strftime("%H:%M")
    rows = []
    for date, g in df.groupby("date"):
        g = g.sort_values("timestamps")
        morning = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)]
        noon = g[(g["hm"] >= NOON_START) & (g["hm"] <= NOON_END)]
        if len(morning) < MIN_BARS or len(noon) < MIN_BARS:
            continue
        entry = float(noon.iloc[0]["open"]); exit_ = float(noon.iloc[-1]["close"])
        if entry <= 0:
            continue
        rows.append({"date": date, "n_morning": len(morning), "ret_pm": exit_ / entry - 1.0})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min.parquet"))
    ap.add_argument("--sectors", default=os.path.join(HERE, "data", "etf_sectors.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "labels_etf_5min.parquet"))
    args = ap.parse_args()

    merged = pd.read_parquet(args.merged)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    sec_map = json.load(open(args.sectors))
    sym2sec = {s: sec for sec, syms in sec_map.items() for s in syms}

    parts = []
    for sym, g in merged.groupby("symbol"):
        d = per_stock_daily(g)
        if d.empty:
            continue
        d["symbol"] = sym
        d["sector"] = sym2sec.get(sym, "NA")
        parts.append(d)
    lab = pd.concat(parts, ignore_index=True)
    day_mean = lab.groupby("date")["ret_pm"].transform("mean")
    lab["style_mom"] = lab["ret_pm"] - day_mean
    sec_mean = lab.groupby(["date", "sector"])["ret_pm"].transform("mean")
    lab["sector_rot"] = sec_mean - day_mean
    lab = lab[["symbol", "date", "sector", "n_morning", "ret_pm", "style_mom", "sector_rot"]]
    lab.to_parquet(args.out, index=False)

    print(f"[labels] {args.out}  {len(lab)} 行  {lab['symbol'].nunique()} ETF x {lab['date'].nunique()} 日")
    for c in ["ret_pm", "style_mom", "sector_rot"]:
        print(f"  {c}: mean={lab[c].mean():.5f} std={lab[c].std():.5f}")


if __name__ == "__main__":
    main()
