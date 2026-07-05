#!/usr/bin/env bash
# P0 架构: 域内自监督预训(MAE 掩码重建, 因果 date<120) + 任务对齐(成对排序损失)。
# 在 #16 赢家配方(d64L2 / 8 种子 / GP 1.5bps)上做 2×2 析因(预训×排序) + 排序单格,
# 看 SSL 先验 / 任务对齐能否突破 #16 的"信号上限"(净夏普 1.58 / DSR 0.999)。
# 4×4090-48GB 并行。基线 (no-pt, mse) 复用 benchsig_market_bs_d64L2_s8。
set -u
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
D=data
MKT=$D/ashare_market_5min_bs.parquet
MKL=$D/labels_market_5min_bs.parquet
CACHE=$D/seqcache_market_bs.npz
CKPT=$D/ptenc_market_d64L2.pt
LOGD=logs/p0arch
mkdir -p "$LOGD"

date; echo "P0ARCH_START"

# 1) 自监督预训(因果, 仅 date<120 历史; 不接触下午收益标签) —— 单卡快, 先做
$PY pretrain_tf.py --seq-cache $CACHE --cutoff-di 120 --d 64 --layers 2 --heads 4 \
    --epochs 60 --bs 1024 --device cuda:0 --out $CKPT > "$LOGD/pretrain.log" 2>&1
echo "pretrain rc=$? ckpt=$(ls -la $CKPT 2>/dev/null | awk '{print $5}')"

COMMON="--merged $MKT --labels $MKL --seq-cache $CACHE --d 64 --layers 2 --heads 4 \
  --seeds 0,1,2,3,4,5,6,7 --retrain-every 60 --epochs 20 --patience 5 --bs 1024 --max-train 150000"

# 2) 2×2 析因 + 排序单格(4 卡并行)
$PY bench_tf_scratch.py $COMMON --device cuda:0 --init-from $CKPT --loss mse \
    --tag market_bs_pt_mse   > "$LOGD/pt_mse.log"   2>&1 &
P0=$!
$PY bench_tf_scratch.py $COMMON --device cuda:1 --init-from $CKPT --loss both --rank-lambda 0.3 \
    --tag market_bs_pt_both  > "$LOGD/pt_both.log"  2>&1 &
P1=$!
$PY bench_tf_scratch.py $COMMON --device cuda:2 --loss both --rank-lambda 0.3 \
    --tag market_bs_both     > "$LOGD/both.log"     2>&1 &
P2=$!
$PY bench_tf_scratch.py $COMMON --device cuda:3 --loss rank \
    --tag market_bs_rank     > "$LOGD/rank.log"     2>&1 &
P3=$!
echo "launched: $P0 $P1 $P2 $P3"
wait $P0; echo "pt_mse rc=$?"
wait $P1; echo "pt_both rc=$?"
wait $P2; echo "both rc=$?"
wait $P3; echo "rank rc=$?"
date; echo "P0ARCH_TRAIN_DONE"

# 3) 评估: GP(1.5bps) + DSR(N=12)
for tag in pt_mse pt_both both rank; do
  echo "======== $tag ========"
  $PY cost_aware_opt.py --external-signal $D/benchsig_market_bs_$tag.parquet \
      --merged $MKT --labels $MKL --cost-bps 1.5 --tag mbs_$tag
  $PY deflated_sharpe.py --harvest $D/costopt_mbs_$tag.json --robustness "" --fusion "" --tag mbs_$tag
done
date; echo "P0ARCH_COMPLETE"
