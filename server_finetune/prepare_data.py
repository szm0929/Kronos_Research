"""把 demo/cache/minute 下的逐股分钟 parquet 合并为 Kronos 微调用的单文件。

输出: server_finetune/data/ashare_minute.parquet
  列: symbol, timestamps, open, high, low, close, volume, amount
  仅保留 universe.UNIVERSE 里的 48 只成分股 (剔除基准指数)。

随后:
  - ashare_dataset.MultiStockKlineDataset 直接读它做微调;
  - labels.py 在同一份数据上构造多标签。
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "demo"))

import importlib  # noqa: E402

# 默认主池 universe; 设 KRONOS_UNIVERSE=universe_hetero 可切到异质池, 不改主池脚本
UNIVERSE = importlib.import_module(os.environ.get("KRONOS_UNIVERSE", "universe")).UNIVERSE

NEEDED = ["timestamps", "open", "high", "low", "close", "volume", "amount"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minute-dir", default=os.path.join(REPO, "demo", "cache", "minute"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    frames = []
    missing = []
    for sym in UNIVERSE:
        path = os.path.join(args.minute_dir, f"{sym}.parquet")
        if not os.path.exists(path):
            missing.append(sym)
            continue
        df = pd.read_parquet(path)
        cols = [c for c in NEEDED if c in df.columns]
        if "timestamps" not in cols:
            missing.append(sym)
            continue
        df = df[cols].copy()
        for c in NEEDED:
            if c not in df.columns:
                df[c] = 0.0
        df["symbol"] = sym
        frames.append(df[["symbol"] + NEEDED])

    if not frames:
        raise SystemExit("没有读到任何成分股, 检查 --minute-dir")

    merged = pd.concat(frames, ignore_index=True)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged = merged.sort_values(["symbol", "timestamps"]).reset_index(drop=True)
    merged.to_parquet(args.out, index=False)

    print(f"写出 {args.out}")
    print(f"  股票数: {merged['symbol'].nunique()} / 期望 {len(UNIVERSE)}")
    print(f"  总行数: {len(merged):,}")
    print(f"  时间范围: {merged['timestamps'].min()} -> {merged['timestamps'].max()}")
    if missing:
        print(f"  [警告] 缺失/不完整: {missing}")


if __name__ == "__main__":
    main()
