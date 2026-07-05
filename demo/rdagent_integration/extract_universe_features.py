"""对整个股票池提取 Kronos 上午 token 特征 -> cache/universe_features.parquet。

需要 torch + 本地 Kronos tokenizer 权重 (demo/models/Kronos-Tokenizer-base)。
只调用 tokenizer.encode (不做自回归), CPU 即可。

用法:
    python extract_universe_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(DEMO_DIR.parent / "Kronos-master"))

import config  # noqa: E402
import universe  # noqa: E402
from kronos_demo.style_signal import build_feature_table  # noqa: E402

OUT = config.CACHE_DIR / "universe_features.parquet"


def main():
    tok = config.KRONOS_MODELS["kronos-small"]["tokenizer"]
    device = "cpu"
    syms = universe.UNIVERSE
    print(f"提取 Kronos 上午 token 特征: {len(syms)} 只, tokenizer={tok}, device={device}")
    tbl = build_feature_table(syms, tok, device)
    if tbl.empty:
        print("没有可用特征, 请先 build_dataset")
        return
    tbl.to_parquet(OUT)
    print(f"\n特征表已保存: {OUT}")
    print(f"  形状: {tbl.shape}, 标的数: {tbl['symbol'].nunique()}, 交易日: {tbl['date'].nunique()}")


if __name__ == "__main__":
    main()
