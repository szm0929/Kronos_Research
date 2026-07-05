"""A 股 Kronos 微调入口 (替代 zero-shot)。

复用官方 finetune_csv 的完整训练循环 (tokenizer -> predictor), 仅用 monkey-patch
把数据集替换成多股安全版 MultiStockKlineDataset, 不改动官方任何源码。

单卡:
    python run_finetune.py --config config_ashare.yaml --stride 16

多卡 (本节点 1 卡, 多卡时):
    DIST_BACKEND=nccl torchrun --standalone --nproc_per_node=1 \
        run_finetune.py --config config_ashare.yaml --stride 16
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
KRONOS = os.path.join(REPO, "Kronos-master")
FINETUNE_CSV = os.path.join(KRONOS, "finetune_csv")

# 让官方代码可被 import: model/ 在 Kronos-master, 训练脚本在 finetune_csv
sys.path.insert(0, KRONOS)
sys.path.insert(0, FINETUNE_CSV)
sys.path.insert(0, HERE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config_ashare.yaml"))
    ap.add_argument("--stride", type=int, default=16,
                    help="训练样本窗口起点步长 (分钟); 越大越快、样本越少")
    ap.add_argument("--skip-tokenizer", action="store_true")
    ap.add_argument("--skip-basemodel", action="store_true")
    args = ap.parse_args()

    # 1) 注入多股数据集 (必须在任何 create_dataloaders 之前)
    import finetune_base_model
    import finetune_tokenizer
    from ashare_dataset import MultiStockKlineDataset

    MultiStockKlineDataset.stride = args.stride
    finetune_base_model.CustomKlineDataset = MultiStockKlineDataset
    finetune_tokenizer.CustomKlineDataset = MultiStockKlineDataset
    print(f"[patch] 已用 MultiStockKlineDataset 替换官方 dataset (stride={args.stride})")

    # 2) 跑官方串联训练
    from train_sequential import SequentialTrainer

    trainer = SequentialTrainer(args.config)
    if args.skip_tokenizer:
        trainer.config.train_tokenizer = False
    if args.skip_basemodel:
        trainer.config.train_basemodel = False

    ok = trainer.run_training()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
