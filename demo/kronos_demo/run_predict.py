"""Kronos 1 分钟 K 线预测 demo (kronos-small / kronos-base)。

加载 HuggingFace 上的预训练权重, 用通达信本地 1 分钟数据做自回归预测,
并把预测 vs 真实的对比图保存到 output/。可在本机 WSL + RTX 4060 上运行。

用法:
    python -m kronos_demo.run_predict --model kronos-small --symbol sh600519
    python -m kronos_demo.run_predict --model kronos-base  --symbol sh600519 --lookback 360 --pred-len 60
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(DEMO_DIR.parent / "Kronos-master"))

import config  # noqa: E402
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402


def load_minute(symbol: str) -> pd.DataFrame:
    path = config.CACHE_DIR / "minute" / f"{symbol}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}, 请先运行: python -m data.build_dataset"
        )
    return pd.read_parquet(path)


def build_predictor(model_key: str, device: str) -> KronosPredictor:
    cfg = config.KRONOS_MODELS[model_key]
    print(f"加载 {model_key} ({cfg['params']}) ...")
    tokenizer = KronosTokenizer.from_pretrained(cfg["tokenizer"])
    model = Kronos.from_pretrained(cfg["model"])
    predictor = KronosPredictor(
        model, tokenizer, device=device, max_context=cfg["max_context"]
    )
    return predictor


def plot(kline_df, pred_df, title, out_path):
    pred_df = pred_df.copy()
    pred_df.index = kline_df.index[-pred_df.shape[0]:]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(kline_df.index, kline_df["close"], label="Ground Truth", color="#1f77b4", lw=1.3)
    ax1.plot(pred_df.index, pred_df["close"], label="Prediction", color="#d62728", lw=1.3)
    ax1.axvline(kline_df.index[-len(pred_df)], color="gray", ls="--", lw=1)
    ax1.set_ylabel("Close")
    ax1.set_title(title)
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(kline_df.index, kline_df["volume"], label="Ground Truth", color="#1f77b4", lw=1)
    ax2.plot(pred_df.index, pred_df["volume"], label="Prediction", color="#d62728", lw=1)
    ax2.set_ylabel("Volume"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"对比图已保存: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kronos-small", choices=list(config.KRONOS_MODELS))
    ap.add_argument("--symbol", default="sh600519")
    ap.add_argument("--lookback", type=int, default=360)
    ap.add_argument("--pred-len", type=int, default=60)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--sample-count", type=int, default=1)
    args = ap.parse_args()

    df = load_minute(args.symbol)
    lookback, pred_len = args.lookback, args.pred_len
    if len(df) < lookback + pred_len:
        raise ValueError(f"数据不足: {len(df)} < lookback+pred_len={lookback+pred_len}")

    # 取一段最近窗口做样本外预测
    seg = df.iloc[-(lookback + pred_len):].reset_index(drop=True)
    x_df = seg.loc[: lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_ts = seg.loc[: lookback - 1, "timestamps"]
    y_ts = seg.loc[lookback : lookback + pred_len - 1, "timestamps"]

    predictor = build_predictor(args.model, args.device)

    t0 = time.time()
    pred_df = predictor.predict(
        df=x_df, x_timestamp=x_ts, y_timestamp=y_ts, pred_len=pred_len,
        T=args.T, top_p=args.top_p, sample_count=args.sample_count, verbose=True,
    )
    dt = time.time() - t0
    print(f"\n预测完成, 用时 {dt:.1f}s ({args.model}, lookback={lookback}, pred_len={pred_len})")

    # 评估
    truth = seg.loc[lookback : lookback + pred_len - 1, "close"].values
    pred = pred_df["close"].values
    mae = float((abs(pred - truth)).mean())
    dir_truth = (truth[-1] - x_df["close"].iloc[-1]) > 0
    dir_pred = (pred[-1] - x_df["close"].iloc[-1]) > 0
    print(f"收盘价 MAE = {mae:.4f}; 末点方向 {'一致' if dir_truth == dir_pred else '不一致'}")

    kline_df = seg[["open", "high", "low", "close", "volume", "amount"]]
    out_path = config.OUTPUT_DIR / f"predict_{args.model}_{args.symbol}.png"
    plot(kline_df, pred_df, f"{args.model} forecast {args.symbol} ({pred_len} min)", out_path)


if __name__ == "__main__":
    main()
