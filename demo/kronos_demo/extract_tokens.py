"""用 Kronos BSQ Tokenizer 把 1 分钟 K 线离散化为 token 序列。

这是立项申请书"特征提取"环节的基础: 把连续高频 OHLCV 量化为层次离散 token
(s1 粗粒度 / s2 细粒度), 后续从 token 序列中挖掘行业风格预测特征。

不做自回归预测, 只调用 tokenizer.encode(half=True)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(DEMO_DIR.parent / "Kronos-master"))

import config  # noqa: E402
from model import KronosTokenizer  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]


def zscore_clip(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """与 KronosPredictor 内部一致的逐特征 z-score + clip 归一化。"""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    x = (x - mean) / (std + 1e-5)
    return np.clip(x, -clip, clip)


class TokenExtractor:
    def __init__(self, tokenizer_name: str, device: str = "cuda:0"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer = self.tokenizer.to(self.device).eval()
        self.s1_vocab = 2 ** self.tokenizer.s1_bits
        self.s2_vocab = 2 ** self.tokenizer.s2_bits

    @torch.no_grad()
    def encode_window(self, df_window: pd.DataFrame):
        """对一个时间窗口编码, 返回 (s1_tokens, s2_tokens), 均为 1D int 数组。"""
        x = df_window[PRICE_VOL_COLS].values.astype(np.float32)
        x = zscore_clip(x)
        xt = torch.from_numpy(x[np.newaxis, :]).to(self.device)
        z_indices = self.tokenizer.encode(xt, half=True)
        # half=True -> [s1_indices, s2_indices], each (B, T)
        s1, s2 = z_indices[0], z_indices[1]
        return s1[0].cpu().numpy().astype(np.int64), s2[0].cpu().numpy().astype(np.int64)


def iter_morning_windows(df: pd.DataFrame):
    """按交易日切分, 产出 (date, 上午窗口df, 全天df)。"""
    df = df.copy()
    df["date"] = df["timestamps"].dt.date
    df["hm"] = df["timestamps"].dt.strftime("%H:%M")
    for date, g in df.groupby("date"):
        g = g.sort_values("timestamps")
        morning = g[(g["hm"] > "09:30") & (g["hm"] <= "11:30")]
        if len(morning) < 30:  # 上午数据太少则跳过
            continue
        yield date, morning.reset_index(drop=True), g.reset_index(drop=True)


def token_features(s1: np.ndarray, s2: np.ndarray, s1_vocab: int) -> dict:
    """从 token 序列提取统计特征 (避免过拟合, 用低维稳健统计量)。"""
    n = len(s1)
    feats = {}
    # 1) 多样性 / 复杂度
    feats["s1_nunique"] = len(np.unique(s1)) / max(n, 1)
    feats["s2_nunique"] = len(np.unique(s2)) / max(n, 1)
    # 2) 熵 (符号分布的信息量)
    for name, arr, vocab in (("s1", s1, s1_vocab), ("s2", s2, 2 ** 10)):
        p = np.bincount(arr, minlength=vocab).astype(np.float64)
        p = p[p > 0] / len(arr)
        feats[f"{name}_entropy"] = float(-(p * np.log(p)).sum())
    # 3) 切换率 (相邻 token 变化频率, 反映盘中节奏切换)
    feats["s1_switch"] = float((np.diff(s1) != 0).mean()) if n > 1 else 0.0
    feats["s2_switch"] = float((np.diff(s2) != 0).mean()) if n > 1 else 0.0
    # 4) token 值的位置统计 (s1 是 coarse, 蕴含趋势性)
    feats["s1_mean"] = float(s1.mean()) / s1_vocab
    feats["s1_std"] = float(s1.std()) / s1_vocab
    feats["s1_last"] = float(s1[-1]) / s1_vocab
    # 5) 上下半段差异 (上午前 vs 后, 捕捉早盘信号演化)
    half = n // 2
    if half > 0:
        feats["s1_drift"] = float(s1[half:].mean() - s1[:half].mean()) / s1_vocab
    else:
        feats["s1_drift"] = 0.0
    return feats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="sh600519")
    ap.add_argument("--tokenizer", default=config.KRONOS_MODELS["kronos-small"]["tokenizer"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    path = config.CACHE_DIR / "minute" / f"{args.symbol}.parquet"
    df = pd.read_parquet(path)
    ext = TokenExtractor(args.tokenizer, args.device)
    print(f"tokenizer s1_vocab={ext.s1_vocab}, s2_vocab={ext.s2_vocab}, device={ext.device}")

    rows = []
    for date, morning, full in iter_morning_windows(df):
        s1, s2 = ext.encode_window(morning)
        feats = token_features(s1, s2, ext.s1_vocab)
        feats["date"] = date
        rows.append(feats)
        if len(rows) <= 3:
            print(f"\n{date} 上午 {len(morning)} 根K线 -> {len(s1)} 个token")
            print(f"  s1[:20] = {s1[:20].tolist()}")
            print(f"  特征: {{k: round(v,3) for k,v in feats.items() if k!='date'}}")
    print(f"\n共处理 {len(rows)} 个交易日的上午 token 序列")
