"""主线 C 第一步: 构建 ETF 行业篮子 5 分钟数据 (与 ashare_market_5min.parquet 同口径)。

把 13 个 tdxhy 一级行业映射到可交易行业 ETF (demo/data/universe_extended.MARKET_SECTOR_ETFS),
读取 ETF 5 分钟 lc5, 输出与成分股口径完全一致的 parquet, 以便:
  - 复用 walk_forward_bootstrap.build_sector_returns 得到 R_etf (ETF 等权篮子持有收益);
  - 同一 Kronos 编码器信号 S 分别在「成分股篮子」与「真实可成交 ETF」两套收益上回测对比。

无 ETF 的行业 (09 交运 / 13 综合) 自动剔除, 回测时与信号取 sector 交集。

输出:
  data/ashare_etf_5min.parquet   symbol(ETF),timestamps,OHLCV,amount
  data/etf_sectors.json          {tdxhy_sector: [etf_syms]}  (ETF -> 行业映射)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "demo"))
from data.tdx_reader import read_lc1, symbol_to_lc5_path  # noqa: E402
from data.universe_extended import MARKET_SECTOR_ETFS  # noqa: E402

NEEDED = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
SESSION = [("09:30", "11:30"), ("13:00", "15:00")]


def _filter_session(df: pd.DataFrame) -> pd.DataFrame:
    t = df["timestamps"].dt.strftime("%H:%M")
    mask = pd.Series(False, index=df.index)
    for s, e in SESSION:
        mask |= (t > s) & (t <= e)
    return df[mask].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vipdoc", default="/mnt/c/new_tdx64/vipdoc")
    ap.add_argument("--start", default="2024-07-09")
    ap.add_argument("--end", default="2026-06-09")
    ap.add_argument("--out-merged", default=os.path.join(HERE, "data", "ashare_etf_5min.parquet"))
    ap.add_argument("--out-sectors", default=os.path.join(HERE, "data", "etf_sectors.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out_merged), exist_ok=True)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end) + pd.Timedelta(days=1)

    frames, sectors_map = [], {}
    for spec in MARKET_SECTOR_ETFS:
        sym, sec = spec["symbol"], spec["sector"]
        p = symbol_to_lc5_path(args.vipdoc, sym)
        if not os.path.exists(p):
            print(f"  [skip] {sym} {spec['name']}: lc5 缺失")
            continue
        df = read_lc1(p)
        df = df[(df["timestamps"] >= start) & (df["timestamps"] <= end)]
        df = _filter_session(df)
        if df.empty:
            print(f"  [skip] {sym} {spec['name']}: 区间内无数据")
            continue
        df = df.copy()
        df["symbol"] = sym
        frames.append(df[["symbol"] + NEEDED])
        sectors_map.setdefault(sec, []).append(sym)
        nd = df["timestamps"].dt.date.nunique()
        print(f"  [ok] {sym} {spec['name']:10s} sector={sec} days={nd} rows={len(df)}")

    merged = pd.concat(frames, ignore_index=True)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged = merged.sort_values(["symbol", "timestamps"]).reset_index(drop=True)
    merged.to_parquet(args.out_merged, index=False)
    json.dump(sectors_map, open(args.out_sectors, "w"), indent=1, ensure_ascii=False)

    print(f"\n[merged] {args.out_merged}")
    print(f"  {merged['symbol'].nunique()} 只 ETF  {len(merged):,} 行  "
          f"{merged['timestamps'].min()} -> {merged['timestamps'].max()}  "
          f"交易日 {merged['timestamps'].dt.date.nunique()}")
    print(f"[sectors] {args.out_sectors}  行业数 {len(sectors_map)}")
    for sec in sorted(sectors_map):
        print(f"  T{sec}: {sectors_map[sec]}")


if __name__ == "__main__":
    main()
