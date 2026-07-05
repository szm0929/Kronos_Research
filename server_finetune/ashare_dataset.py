"""多股安全的 Kronos 微调数据集。

官方 ``CustomKlineDataset`` 把单只股票的连续序列按时间排序后整体切窗口。
若把 48 只 A 股直接拼成一个 CSV/parquet, 官方实现会:
  1) 全局 ``sort_values('timestamps')`` -> 不同股票同一分钟交错;
  2) 连续切 ``lookback+predict`` 窗口 -> 一个窗口横跨多只股票 (跨股污染)。

本模块提供 ``MultiStockKlineDataset``:
  - 读取带 ``symbol`` 列的合并数据 (parquet/csv);
  - 按 symbol 分组, 每股内部独立按时间排序;
  - 每股内部按时间顺序切 train/val/test (避免未来信息泄漏);
  - 切窗口绝不跨股;
  - 用 ``stride`` 下采样, 避免分钟级样本爆炸;
  - 归一化 / 时间特征 / 返回格式与官方完全一致 -> 可直接 monkey-patch 接入官方训练循环。

接入方式 (见 run_finetune.py):
    import finetune_base_model, finetune_tokenizer
    from ashare_dataset import MultiStockKlineDataset
    MultiStockKlineDataset.stride = 16
    finetune_base_model.CustomKlineDataset = MultiStockKlineDataset
    finetune_tokenizer.CustomKlineDataset = MultiStockKlineDataset
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FEATURE_LIST = ["open", "high", "low", "close", "volume", "amount"]
TIME_FEATURE_LIST = ["minute", "hour", "weekday", "day", "month"]


def _read_any(path: str) -> pd.DataFrame:
    if path.endswith(".parquet") or path.endswith(".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


class MultiStockKlineDataset(Dataset):
    """与官方 CustomKlineDataset 签名兼容的多股版本。

    通过类属性配置 (因为官方 create_dataloaders 不会传这些参数):
        stride      : 窗口起点采样步长 (分钟). 越大样本越少, 训练越快.
        symbol_col  : 合并数据中标识股票的列名.
    """

    # ---- 类级配置 (run_finetune.py 里按需覆盖) ----
    stride: int = 16
    symbol_col: str = "symbol"

    def __init__(
        self,
        data_path: str,
        data_type: str = "train",
        lookback_window: int = 256,
        predict_window: int = 48,
        clip: float = 5.0,
        seed: int = 100,
        train_ratio: float = 0.9,
        val_ratio: float = 0.1,
        test_ratio: float = 0.0,
    ):
        self.data_path = data_path
        self.data_type = data_type
        self.lookback_window = lookback_window
        self.predict_window = predict_window
        self.window = lookback_window + predict_window + 1
        self.clip = clip
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        self.feature_list = FEATURE_LIST
        self.time_feature_list = TIME_FEATURE_LIST
        self.py_rng = random.Random(seed)
        self.current_epoch = 0

        # 每股一段连续数组; 样本索引记录 (该股在 self._blocks 的下标, 段内起点)
        self._blocks: list[np.ndarray] = []        # 特征 (T, 6)
        self._stamp_blocks: list[np.ndarray] = []   # 时间特征 (T, 5)
        self._index: list[tuple[int, int]] = []     # (block_id, start_idx)

        self._load_and_build()

    # ------------------------------------------------------------------
    def _load_and_build(self) -> None:
        df = _read_any(self.data_path)
        if self.symbol_col not in df.columns:
            raise ValueError(
                f"合并数据缺少 '{self.symbol_col}' 列; 现有列: {list(df.columns)}"
            )
        df["timestamps"] = pd.to_datetime(df["timestamps"])

        symbols = sorted(df[self.symbol_col].unique().tolist())
        kept_samples = 0
        for sym in symbols:
            sub = df[df[self.symbol_col] == sym].sort_values("timestamps").reset_index(drop=True)

            # 每股内部按时间切 train/val/test (时序, 不打乱)
            n = len(sub)
            tr_end = int(n * self.train_ratio)
            va_end = int(n * (self.train_ratio + self.val_ratio))
            if self.data_type == "train":
                seg = sub.iloc[:tr_end]
            elif self.data_type == "val":
                seg = sub.iloc[tr_end:va_end]
            else:
                seg = sub.iloc[va_end:]
            seg = seg.reset_index(drop=True)
            if len(seg) < self.window:
                continue

            ts = seg["timestamps"]
            feat = seg[self.feature_list].astype(np.float32).values
            stamp = np.stack(
                [
                    ts.dt.minute.values,
                    ts.dt.hour.values,
                    ts.dt.weekday.values,
                    ts.dt.day.values,
                    ts.dt.month.values,
                ],
                axis=1,
            ).astype(np.float32)

            block_id = len(self._blocks)
            self._blocks.append(feat)
            self._stamp_blocks.append(stamp)

            max_start = len(seg) - self.window
            # train/val/test 统一用 stride 下采样, 避免分钟级样本爆炸 (验证集顺序遍历, 可复现)
            step = max(1, self.stride)
            for start in range(0, max_start + 1, step):
                self._index.append((block_id, start))
                kept_samples += 1

        self.n_samples = len(self._index)
        print(
            f"[{self.data_type.upper()}] 股票数={len(self._blocks)} "
            f"样本数={self.n_samples} (window={self.window}, stride={self.stride})"
        )
        if self.n_samples == 0:
            raise ValueError(
                "无可用样本: 检查数据长度是否 >= lookback+predict+1, 以及 ratio 设置"
            )

    # ------------------------------------------------------------------
    def set_epoch_seed(self, epoch: int) -> None:
        # 训练循环会调用; 这里仅用于打乱起点顺序 (DataLoader shuffle 已负责), 保留接口兼容
        self.current_epoch = epoch
        self.py_rng.seed(self.seed + epoch)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        block_id, start = self._index[idx]
        end = start + self.window
        x = self._blocks[block_id][start:end]              # (window, 6)
        x_stamp = self._stamp_blocks[block_id][start:end]   # (window, 5)

        # per-window z-score + clip (与官方一致)
        x_mean = np.mean(x, axis=0)
        x_std = np.std(x, axis=0)
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.clip, self.clip).astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(x_stamp.astype(np.float32))
