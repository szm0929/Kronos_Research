"""一次性提取「微调 predictor 编码器」对全样本的 832 维表征 + 元信息, 存 npz 回传本地。

编码器固定后, 下游(walk-forward 重训轻量头 / 降换手回测 / 生产预测)都只用这份表征,
无需每次上 GPU 重跑基座 —— 本地纯 CPU 即可快速迭代。

输出 npz 字段:
  repr  (N, d)   predictor decode_s1 因果隐状态最后有效位
  Y     (N, 3)   标签 [ret_pm, style_mom, sector_rot]
  dates (N,)     交易日 (str)
  syms  (N,)     股票代码
  secs  (N,)     行业

用法:
  python export_repr.py \
      --tokenizer .../finetuned/ashare95_minute/tokenizer/best_model \
      --predictor .../finetuned/ashare95_minute/basemodel/best_model \
      --out data/repr_enc95.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, os.path.join(REPO, "demo"))
sys.path.insert(0, HERE)

from model import KronosTokenizer, Kronos  # noqa: E402
import backtest_encoder as bt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels.parquet"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--min-bars", type=int, default=30, help="5 分钟数据上午仅 ~24 根, 传 18")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "repr_enc95.npz"))
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels)
    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred = Kronos.from_pretrained(args.predictor)

    REPR, Y, DATES, SYMS, SECS = bt.build_repr(tok, pred, merged, labels, device,
                                               args.max_len, min_bars=args.min_bars)

    np.savez_compressed(
        args.out,
        repr=REPR.astype(np.float32),
        Y=Y.astype(np.float32),
        dates=np.array([str(d) for d in DATES]),
        syms=SYMS.astype(str),
        secs=SECS.astype(str),
    )
    print(f"已保存 {args.out}  repr={REPR.shape}  日数={len(np.unique(DATES))}  股数={len(np.unique(SYMS))}")


if __name__ == "__main__":
    main()
