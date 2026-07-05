#!/usr/bin/env bash
# 任务 A: 2 年 5 分钟 + 更长 lookback(384) 微调 -> 表征 -> walk-forward+bootstrap -> 下游IC。
# screen -dmS night2 bash -c 'bash run_long5min.sh > /tmp/long5min.log 2>&1; echo __EXIT__ >> /tmp/long5min.log'
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
EXP=ashare5min_long
TOK=$ROOT/finetuned/$EXP/tokenizer/best_model
PRED=$ROOT/finetuned/$EXP/basemodel/best_model
MERGED=$ROOT/data/ashare_5min.parquet
LABELS=$ROOT/data/labels_5min.parquet

date; echo "STAGE1_FINETUNE_START"
$PY run_finetune.py --config config_long5min.yaml --stride 10
echo "STAGE1_FINETUNE_DONE rc=$?"

date; echo "STAGE2_EXPORT_REPR_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_long5min.npz"
echo "STAGE2_EXPORT_REPR_DONE rc=$?"

date; echo "STAGE3_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$ROOT/data/repr_long5min.npz" \
    --merged "$MERGED" --labels "$LABELS" --top-k 2 --min-hold 3 --tag long5min
echo "STAGE3_WFBT_DONE rc=$?"

date; echo "STAGE4_DOWNSTREAM_IC_START"
$PY compare_ic.py "$ROOT/data/repr_long5min.npz"
echo "STAGE4_DOWNSTREAM_IC_DONE rc=$?"

date; echo "ALL_LONG5MIN_DONE"
