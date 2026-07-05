#!/usr/bin/env bash
# 全市场扩池任务: 微调(378股) -> 表征 -> walk-forward+bootstrap -> 信号融合 -> 下游IC。
# screen -dmS market bash -c 'bash run_market.sh > /tmp/market.log 2>&1; echo __EXIT__ >> /tmp/market.log'
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
EXP=ashare_market
TOK=$ROOT/finetuned/$EXP/tokenizer/best_model
PRED=$ROOT/finetuned/$EXP/basemodel/best_model
MERGED=$ROOT/data/ashare_market_5min.parquet
LABELS=$ROOT/data/labels_market_5min.parquet

date; echo "STAGE1_FINETUNE_START"
$PY run_finetune.py --config config_market.yaml --stride 20
echo "STAGE1_FINETUNE_DONE rc=$?"

date; echo "STAGE2_EXPORT_REPR_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_market.npz"
echo "STAGE2_EXPORT_REPR_DONE rc=$?"

date; echo "STAGE3_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$ROOT/data/repr_market.npz" \
    --merged "$MERGED" --labels "$LABELS" --top-k 3 --min-hold 3 --tag market
echo "STAGE3_WFBT_DONE rc=$?"

date; echo "STAGE4_FUSION_START"
$PY fusion_strategy.py --repr "$ROOT/data/repr_market.npz" \
    --merged "$MERGED" --labels "$LABELS" --with-gbdt --tag market
echo "STAGE4_FUSION_DONE rc=$?"

date; echo "STAGE5_DOWNSTREAM_IC_START"
$PY compare_ic.py "$ROOT/data/repr_market.npz"
echo "STAGE5_DOWNSTREAM_IC_DONE rc=$?"

date; echo "ALL_MARKET_DONE"
