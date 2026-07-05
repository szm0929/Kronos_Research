"""构建 2 年 5 分钟数据集(95 股主池) —— 解决 129 天样本瓶颈。

读通达信 fzline/*.lc5(5 分钟, 与 lc1 同 32 字节格式), 合并 + 构造多标签:
  输出 1: data/ashare_5min.parquet     列: symbol,timestamps,OHLCV,amount  (供微调 / 表征)
  输出 2: data/labels_5min.parquet     列: symbol,date,sector,n_morning,ret_pm,style_mom,sector_rot

5 分钟时段(每日 48 根):
  上午输入 09:30-11:30 (24 根)   下午标签 13:00-15:00 (24 根)
  ret_pm = 下午收盘(15:00) / 下午首根开盘 - 1  (与 1 分钟版同口径, 日内开平)

用法: KRONOS_UNIVERSE=universe python build_5min_dataset.py --start 2024-07-09 --end 2026-06-09
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "demo"))

from data.tdx_reader import read_lc1  # noqa: E402

_uni = importlib.import_module(os.environ.get("KRONOS_UNIVERSE", "universe"))
UNIVERSE = _uni.UNIVERSE
SYMBOL_TO_SECTOR = _uni.SYMBOL_TO_SECTOR

NEEDED = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
MORNING_START, MORNING_END = "09:30", "11:30"
NOON_START, NOON_END = "13:00", "15:00"
MIN_BARS = 18  # 5 分钟: 上午/下午各 ~24 根, 放宽到 18 以容停牌


def lc5_path(vipdoc: str, sym: str) -> str:
    return os.path.join(vipdoc, sym[:2].lower(), "fzline", f"{sym}.lc5")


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
        entry = float(noon.iloc[0]["open"])
        exit_ = float(noon.iloc[-1]["close"])
        if entry <= 0:
            continue
        rows.append({"date": date, "n_morning": len(morning), "ret_pm": exit_ / entry - 1.0})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vipdoc", default="/mnt/c/new_tdx64/vipdoc")
    ap.add_argument("--start", default="2024-07-09")
    ap.add_argument("--end", default="2026-06-09")
    ap.add_argument("--out-merged", default=os.path.join(HERE, "data", "ashare_5min.parquet"))
    ap.add_argument("--out-labels", default=os.path.join(HERE, "data", "labels_5min.parquet"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out_merged), exist_ok=True)

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end) + pd.Timedelta(days=1)
    frames, missing = [], []
    for sym in UNIVERSE:
        p = lc5_path(args.vipdoc, sym)
        if not os.path.exists(p):
            missing.append(sym); continue
        df = read_lc1(p)
        df = df[(df["timestamps"] >= start) & (df["timestamps"] <= end)]
        if df.empty:
            missing.append(sym); continue
        df = df[NEEDED].copy()
        df["symbol"] = sym
        frames.append(df[["symbol"] + NEEDED])
    if not frames:
        raise SystemExit("没读到任何成分股")

    merged = pd.concat(frames, ignore_index=True)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged = merged.sort_values(["symbol", "timestamps"]).reset_index(drop=True)
    merged.to_parquet(args.out_merged, index=False)
    print(f"[merged] {args.out_merged}")
    print(f"  股票数 {merged['symbol'].nunique()}/{len(UNIVERSE)}  行数 {len(merged):,}")
    print(f"  范围 {merged['timestamps'].min()} -> {merged['timestamps'].max()}")
    print(f"  交易日 {merged['timestamps'].dt.date.nunique()}")
    if missing:
        print(f"  [缺失] {missing}")

    # 标签
    parts = []
    for sym, g in merged.groupby("symbol"):
        d = per_stock_daily(g)
        if d.empty:
            continue
        d["symbol"] = sym
        d["sector"] = SYMBOL_TO_SECTOR.get(sym, "unknown")
        parts.append(d)
    lab = pd.concat(parts, ignore_index=True)
    day_mean = lab.groupby("date")["ret_pm"].transform("mean")
    lab["style_mom"] = lab["ret_pm"] - day_mean
    sec_mean = lab.groupby(["date", "sector"])["ret_pm"].transform("mean")
    lab["sector_rot"] = sec_mean - day_mean
    lab = lab[["symbol", "date", "sector", "n_morning", "ret_pm", "style_mom", "sector_rot"]]
    lab.to_parquet(args.out_labels, index=False)
    print(f"[labels] {args.out_labels}  {len(lab)} 行  {lab['symbol'].nunique()} 股 x {lab['date'].nunique()} 日")
    for c in ["ret_pm", "style_mom", "sector_rot"]:
        print(f"  {c}: mean={lab[c].mean():.5f} std={lab[c].std():.5f}")


if __name__ == "__main__":
    main()
