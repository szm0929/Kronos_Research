#!/usr/bin/env bash
# 续跑: 全市场 lookback384 微调在 basemodel epoch6/18 被平台 SIGKILL, 但 best_model 已落盘。
# 跳过训练(STAGE1), 用现有 6-epoch checkpoint 跑完 表征->回测->融合->稳健性->IC->lookback对比。
# 启动(集群):
#   screen -dmS mktlong2 bash -c 'bash run_market_long_resume.sh > /tmp/mktlong2.log 2>&1; echo __EXIT__ >> /tmp/mktlong2.log'
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
EXP=ashare_market_long
TOK=$ROOT/finetuned/$EXP/tokenizer/best_model
PRED=$ROOT/finetuned/$EXP/basemodel/best_model
MERGED=$ROOT/data/ashare_market_5min.parquet
LABELS=$ROOT/data/labels_market_5min.parquet
REPR=$ROOT/data/repr_market_long.npz

date; echo "STAGE2_EXPORT_REPR_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$REPR"
echo "STAGE2_EXPORT_REPR_DONE rc=$?"

date; echo "STAGE3_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$REPR" \
    --merged "$MERGED" --labels "$LABELS" --top-k 3 --min-hold 3 --tag market_long
echo "STAGE3_WFBT_DONE rc=$?"

date; echo "STAGE4_FUSION_START"
$PY fusion_strategy.py --repr "$REPR" \
    --merged "$MERGED" --labels "$LABELS" --with-gbdt --tag market_long
echo "STAGE4_FUSION_DONE rc=$?"

date; echo "STAGE5_ROBUSTNESS_START"
$PY robustness_sweep.py --repr "$REPR" --merged "$MERGED" --tag market_long --with-gbdt
echo "STAGE5_ROBUSTNESS_DONE rc=$?"

date; echo "STAGE6_DOWNSTREAM_IC_START"
$PY compare_ic.py "$REPR"
echo "STAGE6_DOWNSTREAM_IC_DONE rc=$?"

date; echo "STAGE7_LOOKBACK_COMPARE_START"
if [ -f "$ROOT/data/repr_market.npz" ]; then
    $PY compare_ic.py "$ROOT/data/repr_market.npz" 2>&1 | sed 's/^/[L192] /'
fi
$PY compare_ic.py "$REPR" 2>&1 | sed 's/^/[L384] /'
echo "STAGE7_LOOKBACK_COMPARE_DONE rc=$?"

date; echo "ALL_MARKET_LONG_RESUME_DONE"
