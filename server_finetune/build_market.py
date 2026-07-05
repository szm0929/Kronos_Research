"""全市场扩池: 用通达信行业分类(tdxhy.cfg)选数百只全行业股票, 构建 2 年 5 分钟数据集 + 标签。

目的: 把 95 股(6 行业)扩到全市场数百只(全部一级行业), 样本量再翻几倍, 冲击 95% 显著线。

行业标签: tdxhy.cfg 的通达信行业代码前 2 位 = 一级行业(约 20+ 个), 直接作行业轮动分组。
选股: 主板/创业板/科创(排除指数/ETF/B股/北交所), 文件够大预筛 + read 验证 >= --min-days 天,
      每行业最多 --max-per-sector 只(按数据完整度排序), 行业成分 < --min-per-sector 只则丢弃。

输出:
  data/ashare_market_5min.parquet   symbol,timestamps,OHLCV,amount
  data/labels_market_5min.parquet   symbol,date,sector,n_morning,ret_pm,style_mom,sector_rot
  data/market_sectors.json          {sector: [syms]}  (供生产脚本用)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "demo"))
from data.tdx_reader import read_lc1  # noqa: E402

NEEDED = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
MORNING_START, MORNING_END = "09:30", "11:30"
NOON_START, NOON_END = "13:00", "15:00"
MIN_BARS = 18


def parse_tdxhy(path: str) -> dict:
    """返回 {sym(sh/sz+code): 一级行业代码(T后2位)}。市场: 0=深, 1=沪。"""
    out = {}
    with open(path, "r", encoding="latin1", errors="ignore") as f:
        for line in f:
            p = line.strip().split("|")
            if len(p) < 3 or not p[2]:
                continue
            market, code, hy = p[0], p[1], p[2]
            if not hy.startswith("T") or len(hy) < 3:
                continue
            pref = "sh" if market == "1" else "sz" if market == "0" else None
            if pref is None:
                continue
            out[pref + code] = hy[1:3]  # 一级行业
    return out


def is_tradable_stock(sym: str) -> bool:
    m, code = sym[:2], sym[2:]
    if m == "sh":
        return code[:3] in ("600", "601", "603", "605") or code[:3] == "688"
    if m == "sz":
        return code[:3] in ("000", "001", "002", "003", "300", "301")
    return False


def lc5_path(vipdoc, sym):
    return os.path.join(vipdoc, sym[:2].lower(), "fzline", f"{sym}.lc5")


def per_stock_daily(df):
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
    ap.add_argument("--vipdoc", default="/mnt/c/new_tdx64/vipdoc")
    ap.add_argument("--tdxhy", default="/mnt/c/new_tdx64/T0002/hq_cache/tdxhy.cfg")
    ap.add_argument("--start", default="2024-07-09")
    ap.add_argument("--end", default="2026-06-09")
    ap.add_argument("--min-days", type=int, default=420)
    ap.add_argument("--min-filesize", type=int, default=560000)  # 预筛, ~440 天
    ap.add_argument("--max-per-sector", type=int, default=30)
    ap.add_argument("--min-per-sector", type=int, default=5)
    ap.add_argument("--out-merged", default=os.path.join(HERE, "data", "ashare_market_5min.parquet"))
    ap.add_argument("--out-labels", default=os.path.join(HERE, "data", "labels_market_5min.parquet"))
    ap.add_argument("--out-sectors", default=os.path.join(HERE, "data", "market_sectors.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out_merged), exist_ok=True)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end) + pd.Timedelta(days=1)

    sym2hy = parse_tdxhy(args.tdxhy)
    print(f"tdxhy 解析 {len(sym2hy)} 只")

    # 候选: 可交易 + 文件够大
    cand = []
    for sym, hy in sym2hy.items():
        if not is_tradable_stock(sym):
            continue
        p = lc5_path(args.vipdoc, sym)
        try:
            if os.path.getsize(p) >= args.min_filesize:
                cand.append((sym, hy))
        except OSError:
            continue
    print(f"文件预筛后候选 {len(cand)} 只")

    # read 验证天数, 按行业收集 (记录天数用于排序)
    by_sector: dict[str, list] = {}
    cache = {}
    for i, (sym, hy) in enumerate(cand):
        try:
            df = read_lc1(lc5_path(args.vipdoc, sym))
        except Exception:
            continue
        df = df[(df["timestamps"] >= start) & (df["timestamps"] <= end)]
        nd = df["timestamps"].dt.date.nunique()
        if nd < args.min_days or df.empty:
            continue
        cache[sym] = df[NEEDED].copy()
        by_sector.setdefault(hy, []).append((sym, nd))
        if (i + 1) % 500 == 0:
            print(f"  验证进度 {i+1}/{len(cand)}")

    # 每行业取数据最全的前 N 只; 丢弃过小行业
    chosen, sectors_map = [], {}
    for hy, lst in sorted(by_sector.items()):
        lst.sort(key=lambda x: -x[1])
        pick = [s for s, _ in lst[:args.max_per_sector]]
        if len(pick) < args.min_per_sector:
            continue
        sectors_map[hy] = pick
        chosen.extend(pick)
    print(f"\n选定行业 {len(sectors_map)} 个, 股票 {len(chosen)} 只")
    for hy in sorted(sectors_map):
        print(f"  T{hy}: {len(sectors_map[hy])} 只")

    # 合并
    sym2sec = {s: hy for hy, syms in sectors_map.items() for s in syms}
    frames = []
    for sym in chosen:
        df = cache[sym]
        df = df.copy(); df["symbol"] = sym
        frames.append(df[["symbol"] + NEEDED])
    merged = pd.concat(frames, ignore_index=True)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged = merged.sort_values(["symbol", "timestamps"]).reset_index(drop=True)
    merged.to_parquet(args.out_merged, index=False)
    print(f"\n[merged] {args.out_merged}  {merged['symbol'].nunique()} 股  {len(merged):,} 行")
    print(f"  范围 {merged['timestamps'].min()} -> {merged['timestamps'].max()}  交易日 {merged['timestamps'].dt.date.nunique()}")

    # 标签
    parts = []
    for sym, g in merged.groupby("symbol"):
        d = per_stock_daily(g)
        if d.empty:
            continue
        d["symbol"] = sym; d["sector"] = sym2sec[sym]
        parts.append(d)
    lab = pd.concat(parts, ignore_index=True)
    day_mean = lab.groupby("date")["ret_pm"].transform("mean")
    lab["style_mom"] = lab["ret_pm"] - day_mean
    sec_mean = lab.groupby(["date", "sector"])["ret_pm"].transform("mean")
    lab["sector_rot"] = sec_mean - day_mean
    lab = lab[["symbol", "date", "sector", "n_morning", "ret_pm", "style_mom", "sector_rot"]]
    lab.to_parquet(args.out_labels, index=False)
    json.dump(sectors_map, open(args.out_sectors, "w"), indent=1)
    print(f"[labels] {args.out_labels}  {len(lab)} 行  {lab['symbol'].nunique()} 股 x {lab['date'].nunique()} 日")
    print(f"[sectors] {args.out_sectors}")
    for c in ["ret_pm", "style_mom", "sector_rot"]:
        print(f"  {c}: mean={lab[c].mean():.5f} std={lab[c].std():.5f}")


if __name__ == "__main__":
    main()
