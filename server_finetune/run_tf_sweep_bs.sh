#!/usr/bin/env bash
# P0 架构放大: 在 6.4 年个股市场数据上, 用 4×4090-48GB 并行做
# 「从零 Transformer」容量放大 + 深度集成(4 种子) sweep。
# 沿用已验证的提速参数(retrain 60 / epochs / bs1024 / max-train 15万),
# 仅放大模型容量, 看更大模型能否把净 Sharpe 顶高、DSR 在更宽 N 下也稳过 0.95。
set -u
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
D=data
M=$D/ashare_market_5min_bs.parquet
L=$D/labels_market_5min_bs.parquet
CACHE=$D/seqcache_market_bs.npz
LOGD=logs/tfsweep
mkdir -p "$LOGD"

date; echo "TF_SWEEP_BS_START"

# 1) 共享序列缓存(只构建一次, 4 进程复用, 免 4 次 groupby)
if [ ! -f "$CACHE" ]; then
  echo "[cache] building $CACHE ..."
  $PY - <<PY
import numpy as np, pandas as pd
from bench_tf_scratch import build_seq
SEQ,Y,dates,secs = build_seq(pd.read_parquet("$M"), pd.read_parquet("$L"))
np.savez("$CACHE", SEQ=SEQ, Y=Y, dates=dates, secs=secs)
print("cache saved", SEQ.shape)
PY
fi
echo "[cache] ready"

COMMON="--merged $M --labels $L --seq-cache $CACHE --seeds 0,1,2,3 \
  --retrain-every 60 --epochs 20 --patience 5 --bs 1024 --max-train 150000"

# 2) 4 卡并行: 每卡一个容量配置, 全部 4 种子深度集成
$PY bench_tf_scratch.py $COMMON --device cuda:0 --d 64  --layers 2 --heads 4 \
    --tag market_bs_d64L2  > "$LOGD/d64L2.log"  2>&1 &
P0=$!
$PY bench_tf_scratch.py $COMMON --device cuda:1 --d 128 --layers 3 --heads 4 \
    --tag market_bs_d128L3 > "$LOGD/d128L3.log" 2>&1 &
P1=$!
$PY bench_tf_scratch.py $COMMON --device cuda:2 --d 192 --layers 3 --heads 6 \
    --tag market_bs_d192L3 > "$LOGD/d192L3.log" 2>&1 &
P2=$!
$PY bench_tf_scratch.py $COMMON --device cuda:3 --d 256 --layers 4 --heads 8 \
    --tag market_bs_d256L4 > "$LOGD/d256L4.log" 2>&1 &
P3=$!

echo "launched pids: $P0 $P1 $P2 $P3"
wait $P0; echo "d64L2 rc=$?"
wait $P1; echo "d128L3 rc=$?"
wait $P2; echo "d192L3 rc=$?"
wait $P3; echo "d256L4 rc=$?"

date; echo "TF_SWEEP_BS_COMPLETE"
