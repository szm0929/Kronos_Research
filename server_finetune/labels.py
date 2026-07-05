"""构造多标签 (每股每交易日一行), 供端到端 token 序列模型做多任务学习。

输入: prepare_data.py 产出的合并分钟 parquet (symbol/timestamps/OHLCV/amount)。
划分: 上午 09:31-11:30 作为模型输入区; 下午 13:00-15:00 作为预测标签区。

三个标签 (均为"下午"实现, 与上午输入严格时序隔离, 无未来泄漏):
  1) ret_pm    : 个股下午收益 = 收盘(15:00) / 开盘(下午首根) - 1
  2) style_mom : 横截面动量风格暴露 = ret_pm - 当日全池均值 (个股相对强弱)
  3) sector_rot: 行业轮动信号 = 所属行业当日下午均值收益 - 全池均值

输出: server_finetune/data/labels.parquet
  列: symbol, date, sector, n_morning, ret_pm, style_mom, sector_rot
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "demo"))

import importlib  # noqa: E402

# 默认主池; 设 KRONOS_UNIVERSE=universe_hetero 切异质池
SYMBOL_TO_SECTOR = importlib.import_module(
    os.environ.get("KRONOS_UNIVERSE", "universe")).SYMBOL_TO_SECTOR

MORNING_START, MORNING_END = "09:30", "11:30"
NOON_START, NOON_END = "13:00", "15:00"


def per_stock_daily(df: pd.DataFrame) -> pd.DataFrame:
    """单股 -> 每日 (上午根数, 下午收益)。"""
    df = df.copy()
    df["date"] = df["timestamps"].dt.date
    df["hm"] = df["timestamps"].dt.strftime("%H:%M")
    rows = []
    for date, g in df.groupby("date"):
        g = g.sort_values("timestamps")
        morning = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)]
        noon = g[(g["hm"] >= NOON_START) & (g["hm"] <= NOON_END)]
        if len(morning) < 30 or len(noon) < 30:
            continue
        entry = float(noon.iloc[0]["open"])
        exit_ = float(noon.iloc[-1]["close"])
        if entry <= 0:
            continue
        rows.append({
            "date": date,
            "n_morning": len(morning),
            "ret_pm": exit_ / entry - 1.0,
        })
    return pd.DataFrame(rows)


def build_labels(merged: pd.DataFrame) -> pd.DataFrame:
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])

    parts = []
    for sym, g in merged.groupby("symbol"):
        d = per_stock_daily(g)
        if d.empty:
            continue
        d["symbol"] = sym
        d["sector"] = SYMBOL_TO_SECTOR.get(sym, "unknown")
        parts.append(d)
    lab = pd.concat(parts, ignore_index=True)

    # 横截面动量风格: 个股下午收益 - 当日全池均值
    day_mean = lab.groupby("date")["ret_pm"].transform("mean")
    lab["style_mom"] = lab["ret_pm"] - day_mean

    # 行业轮动: 行业当日下午均值 - 全池均值
    sec_mean = lab.groupby(["date", "sector"])["ret_pm"].transform("mean")
    lab["sector_rot"] = sec_mean - day_mean

    return lab[["symbol", "date", "sector", "n_morning",
                "ret_pm", "style_mom", "sector_rot"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "labels.parquet"))
    args = ap.parse_args()

    merged = pd.read_parquet(args.merged)
    lab = build_labels(merged)
    lab.to_parquet(args.out, index=False)

    print(f"写出 {args.out}  ({len(lab)} 行, {lab['symbol'].nunique()} 股 x {lab['date'].nunique()} 日)")
    for c in ["ret_pm", "style_mom", "sector_rot"]:
        print(f"  {c}: mean={lab[c].mean():.5f} std={lab[c].std():.5f}")


if __name__ == "__main__":
    main()
