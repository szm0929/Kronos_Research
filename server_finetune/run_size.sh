#!/bin/bash
# small-vs-base 门控对比: 同 tokenizer, 预训练 small vs base 的不确定性特征 -> 门控 -> robust_gate
# X/STAMP 只建一次(--xcache 复用)。参照: 现有 base 微调版 robust_gate_bs_kro.json。
set -e
cd /root/autodl-tmp/kronos_research/server_finetune
PY=/root/miniconda3/bin/python
TOK=hfmodels/Kronos-Tokenizer-base
MG=data/ashare_market_5min_bs.parquet
FEAT=data/factor_feats_bs.parquet
EVO=data/llm_factor_evolve_bs_kro.json

echo "=== [1/6] small 不确定性特征(建X缓存) $(date) ==="
$PY kronos_unc_feats.py --merged $MG --feats $FEAT --tokenizer $TOK \
  --predictor hfmodels/Kronos-small --device cuda:0 \
  --xcache data/xstamp_bs.npz --out data/kronos_unc_bs_small.parquet

echo "=== [2/6] base(预训练) 不确定性特征(复用X缓存) $(date) ==="
$PY kronos_unc_feats.py --merged $MG --feats $FEAT --tokenizer $TOK \
  --predictor hfmodels/Kronos-base --device cuda:0 \
  --xcache data/xstamp_bs.npz --out data/kronos_unc_bs_basePT.parquet

echo "=== [3/6] 合并 small $(date) ==="
$PY merge_kro_feats.py --feats $FEAT --unc data/kronos_unc_bs_small.parquet \
  --out data/factor_feats_bs_kro_small.parquet
echo "=== [4/6] 合并 basePT $(date) ==="
$PY merge_kro_feats.py --feats $FEAT --unc data/kronos_unc_bs_basePT.parquet \
  --out data/factor_feats_bs_kro_basePT.parquet

echo "=== [5/6] robust_gate small $(date) ==="
$PY robust_gate.py --feats data/factor_feats_bs_kro_small.parquet --evolve $EVO \
  --topk 8 --span 30 --cost-bps 5 --tag bs_kro_small
echo "=== [6/6] robust_gate basePT $(date) ==="
$PY robust_gate.py --feats data/factor_feats_bs_kro_basePT.parquet --evolve $EVO \
  --topk 8 --span 30 --cost-bps 5 --tag bs_kro_basePT

echo "=== size 对比全部完成 $(date) ==="
