#!/usr/bin/env bash
# 全市场深度长任务(预计 8h+): lookback384 + 更深训练 -> 表征 -> walk-forward+bootstrap
#   -> 信号融合(Ridge+GBDT) -> 大规模稳健性扫描 -> 下游IC -> lookback192 vs 384 增益对比。
# 设计: 每阶段 echo rc + date; 任一步失败不影响已落盘结果; 末尾 sentinel 用于完整性校验。
# 启动(在集群上):
#   screen -dmS mktlong bash -c 'bash run_market_long.sh > /tmp/mktlong.log 2>&1; echo __EXIT__ >> /tmp/mktlong.log'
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

date; echo "STAGE1_FINETUNE_START"
$PY run_finetune.py --config config_market_long.yaml --stride 20
echo "STAGE1_FINETUNE_DONE rc=$?"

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

# Stage 7: lookback192(旧 repr_market) vs lookback384(新) 下游IC对比, 量化更长上下文增益
date; echo "STAGE7_LOOKBACK_COMPARE_START"
if [ -f "$ROOT/data/repr_market.npz" ]; then
    $PY compare_ic.py "$ROOT/data/repr_market.npz" 2>&1 | sed 's/^/[L192] /'
fi
$PY compare_ic.py "$REPR" 2>&1 | sed 's/^/[L384] /'
echo "STAGE7_LOOKBACK_COMPARE_DONE rc=$?"

date; echo "ALL_MARKET_LONG_DONE"
