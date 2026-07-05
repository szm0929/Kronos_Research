#!/usr/bin/env bash
# ① 市场 6.4y: 把"赢家"d64L2 深度集成种子加到 8/16, 看 DSR 是否进一步抬升(GP 1.5bps + DSR N=12)。
# ② ETF v2(1.5bps): 把"小模型+深度集成+GP"范式回搬, 8/16 种子 -> gp_etf 可成交收尾(344天单regime, 只报净CI)。
# 4×4090-48GB 并行: GPU0/1=市场 s8/s16, GPU2/3=ETF v2 s8/s16。
set -u
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
D=data
MKT=$D/ashare_market_5min_bs.parquet
MKL=$D/labels_market_5min_bs.parquet
CACHE=$D/seqcache_market_bs.npz
ETF=$D/ashare_etf_5min_v2.parquet
ETL=$D/labels_etf_5min_v2.parquet
LOGD=logs/ensmore
mkdir -p "$LOGD"

date; echo "ENS_MORE_START"

# ---- 训练(4 卡并行) ----
# 市场: d64L2(赢家容量), 复用序列缓存, 沿用提速参数
MCOMMON="--merged $MKT --labels $MKL --seq-cache $CACHE --d 64 --layers 2 --heads 4 \
  --retrain-every 60 --epochs 20 --patience 5 --bs 1024 --max-train 150000"
$PY bench_tf_scratch.py $MCOMMON --device cuda:0 --seeds 0,1,2,3,4,5,6,7 \
    --tag market_bs_d64L2_s8  > "$LOGD/mkt_s8.log"  2>&1 &
P0=$!
$PY bench_tf_scratch.py $MCOMMON --device cuda:1 --seeds 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    --tag market_bs_d64L2_s16 > "$LOGD/mkt_s16.log" 2>&1 &
P1=$!
# ETF v2: 默认容量(=d64L2), 数据小用默认 retrain/epochs
ECOMMON="--merged $ETF --labels $ETL"
$PY bench_tf_scratch.py $ECOMMON --device cuda:2 --seeds 0,1,2,3,4,5,6,7 \
    --tag tfscratch_etf_v2_s8  > "$LOGD/etf_s8.log"  2>&1 &
P2=$!
$PY bench_tf_scratch.py $ECOMMON --device cuda:3 --seeds 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    --tag tfscratch_etf_v2_s16 > "$LOGD/etf_s16.log" 2>&1 &
P3=$!
echo "launched: $P0 $P1 $P2 $P3"
wait $P0; echo "mkt_s8 rc=$?"
wait $P1; echo "mkt_s16 rc=$?"
wait $P2; echo "etf_s8 rc=$?"
wait $P3; echo "etf_s16 rc=$?"
date; echo "ENS_MORE_TRAIN_DONE"

# ---- 评估 ----
# ① 市场: GP(1.5bps) + DSR(N=12 窄域)
for tag in d64L2_s8 d64L2_s16; do
  echo "======== MKT $tag ========"
  $PY cost_aware_opt.py --external-signal $D/benchsig_market_bs_$tag.parquet \
      --merged $MKT --labels $MKL --cost-bps 1.5 --tag mbs_$tag
  $PY deflated_sharpe.py --harvest $D/costopt_mbs_$tag.json --robustness "" --fusion "" --tag mbs_$tag
done
# ② ETF v2: gp_etf 1.5bps(含 kronos_fuse3 / tf_scratch / ens_zavg 对比), 只报可成交净CI
for tag in s8 s16; do
  echo "======== ETF $tag ========"
  $PY gp_etf.py --tf $D/benchsig_tfscratch_etf_v2_$tag.parquet --cost-bps 1.5 --tag etf_v2_$tag
done
date; echo "ENS_MORE_COMPLETE"
