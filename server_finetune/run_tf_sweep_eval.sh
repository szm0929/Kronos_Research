#!/usr/bin/env bash
# 对 TF 容量 sweep 产出的各信号(+单种子基线)统一跑 GP 成本感知优化(1.5bps) + DSR(N=12 窄域),
# 与基线净 Sharpe 1.18 对比, 看放大容量/深度集成能否把净夏普顶高、DSR 在窄域稳过 0.95。
set -u
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
D=data
M=$D/ashare_market_5min_bs.parquet
L=$D/labels_market_5min_bs.parquet

date; echo "TF_EVAL_START"
# tag -> 信号 parquet
declare -A SIG=(
  [base_s0]=$D/benchsig_market_bs.parquet
  [d64L2]=$D/benchsig_market_bs_d64L2.parquet
  [d128L3]=$D/benchsig_market_bs_d128L3.parquet
  [d192L3]=$D/benchsig_market_bs_d192L3.parquet
  [d256L4]=$D/benchsig_market_bs_d256L4.parquet
)
for tag in base_s0 d64L2 d128L3 d192L3 d256L4; do
  echo "================ $tag ================"
  $PY cost_aware_opt.py --external-signal "${SIG[$tag]}" --merged "$M" --labels "$L" \
      --cost-bps 1.5 --tag mbs_$tag
  $PY deflated_sharpe.py --harvest $D/costopt_mbs_$tag.json --robustness "" --fusion "" --tag mbs_$tag
done
date; echo "TF_EVAL_COMPLETE"
