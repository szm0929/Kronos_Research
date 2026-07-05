"""把 Kronos 上午 token 特征导出为 RD-Agent / qlib 可用的因子表。

RD-Agent 的因子场景 (fin_factor) 期望因子脚本产出 result.h5:
  - DataFrame, MultiIndex = (datetime, instrument)
  - 列 = 因子值

本脚本把 style_signal 中的"上午 token 熵/漂移"等特征落地成这种格式,
即可作为 RD-Agent 因子演化的 SOTA 起点 (base_factors), 让 LLM 在其上迭代。

用法:
    python kronos_factor.py --out result.h5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
from kronos_demo.style_signal import build_feature_table, FEATURE_COLS  # noqa: E402


def _to_qlib_instrument(sym: str) -> str:
    """sh600000 -> SH600000 (qlib A 股代码风格)。"""
    return sym.upper()


def export_factor(tokenizer_name: str, device: str, out_path: str):
    cache = config.CACHE_DIR / "style_features.parquet"
    if cache.exists():
        tbl = pd.read_parquet(cache)
    else:
        tbl = build_feature_table(config.DEMO_SYMBOLS, tokenizer_name, device)
        tbl.to_parquet(cache)

    tbl = tbl.copy()
    tbl["instrument"] = tbl["symbol"].map(_to_qlib_instrument)
    tbl = tbl.rename(columns={"date": "datetime"})
    factor_cols = [c for c in FEATURE_COLS if c in tbl.columns]
    out = tbl.set_index(["datetime", "instrument"])[factor_cols]
    out = out.add_prefix("KRONOS_")
    out = out.sort_index()
    out.to_hdf(out_path, key="data", mode="w")
    print(f"因子表已导出: {out_path}")
    print(f"  形状: {out.shape}, 因子: {list(out.columns)}")
    print(out.head())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-base")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "result.h5"))
    args = ap.parse_args()
    export_factor(args.tokenizer, args.device, args.out)
