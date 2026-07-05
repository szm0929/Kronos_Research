#!/usr/bin/env bash
# 整夜任务(2 年 5 分钟数据): 微调 -> 提取编码器表征 -> walk-forward + bootstrap + T+1/涨跌停回测。
# 每阶段打印 STAGE 标记便于隔天定位进度; 微调/表征产物落盘, 即使末阶段失败也保留主要成果。
#
# 在服务器用 screen 启动:
#   screen -dmS night bash -c 'bash run_overnight.sh > /tmp/overnight.log 2>&1; echo __EXIT__ >> /tmp/overnight.log'
set -x
cd "$(dirname "$0")"

PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
EXP=ashare5min_minute
TOK=$ROOT/finetuned/$EXP/tokenizer/best_model
PRED=$ROOT/finetuned/$EXP/basemodel/best_model
MERGED=$ROOT/data/ashare_5min.parquet
LABELS=$ROOT/data/labels_5min.parquet

date; echo "STAGE1_FINETUNE_START"
$PY run_finetune.py --config config_5min.yaml --stride 10
echo "STAGE1_FINETUNE_DONE rc=$?"

date; echo "STAGE2_EXPORT_REPR_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_5min.npz"
echo "STAGE2_EXPORT_REPR_DONE rc=$?"

date; echo "STAGE3_WFBT_START"
# 主配置: 最优低换手(持有3天); 脚本内部同时跑「每天调仓」对照 + bootstrap
$PY walk_forward_bootstrap.py --repr "$ROOT/data/repr_5min.npz" \
    --merged "$MERGED" --labels "$LABELS" --top-k 2 --min-hold 3 --tag 5min
echo "STAGE3_WFBT_DONE rc=$?"

date; echo "STAGE4_DOWNSTREAM_IC_START"
# 下游 mean IC(5 分钟 2 年, 与历史 1 分钟版对比)
$PY compare_ic.py "$ROOT/data/repr_5min.npz"
echo "STAGE4_DOWNSTREAM_IC_DONE rc=$?"

date; echo "ALL_OVERNIGHT_DONE"
