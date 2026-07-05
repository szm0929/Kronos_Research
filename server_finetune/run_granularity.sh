#!/usr/bin/env bash
# P2 粒度消融: 同一 95 标的 / ~128 天(2025-11~2026-06)上, 比较从零 TF 的
# 5min 输入(T=22) vs 1min 输入(T=120)。短窗单 regime -> 只比信号质量(RankIC)+ GP 净夏普, 不作显著性。
# 注: 1min 历史仅 ~128 天, 做不了长窗 DSR; 这是受数据约束下可行的粒度对照。
set -u
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
D=data
MIN1=$D/ashare_minute.parquet      # 1 分钟
MIN5=$D/ashare_5min.parquet        # 5 分钟(覆盖同期)
LAB=$D/labels.parquet              # 1min 同期标签(95 标的)
LOGD=logs/granul
mkdir -p "$LOGD"
date; echo "GRANUL_START"

# 短走窗 + 8 种子深度集成(沿用 #16 赢家配方)
G="--labels $LAB --seeds 0,1,2,3,4,5,6,7 --train-min 60 --retrain-every 10 --epochs 40 --patience 6 --bs 256 --d 64 --layers 2 --heads 4"

$PY bench_tf_scratch.py $G --merged $MIN5 --tfix 22  --device cuda:0 --tag granul_5min  > "$LOGD/5min.log"  2>&1
echo "5min rc=$?"
$PY bench_tf_scratch.py $G --merged $MIN1 --tfix 120 --device cuda:0 --tag granul_1min  > "$LOGD/1min.log"  2>&1
echo "1min rc=$?"

# 评估(用 5min K 线构建行业收益, 两信号同口径比较)
$PY eval_granularity.py --merged $MIN5 --labels $LAB \
    --sig-5min $D/benchsig_granul_5min.parquet --sig-1min $D/benchsig_granul_1min.parquet \
    --cost-bps 1.5 --tag mkt95
date; echo "GRANUL_COMPLETE"
