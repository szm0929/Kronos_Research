#!/usr/bin/env bash
# 大规模截面确认: 1456 股 / 13 行业(378->1456, ~4x), 冻结 market 编码器 zero-shot 编码,
# 跑完整 walk-forward + 多标签融合 + 稳健性(含 regime 子区间)。检验核心轮动信号是否随截面增强趋稳。
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
M=$ROOT/data/ashare_market_5min_big.parquet
L=$ROOT/data/labels_market_5min_big.parquet
TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
PRED=$ROOT/finetuned/ashare_market/basemodel/best_model
R=$ROOT/data/repr_market_big.npz

date; echo "BIG_EXPORT_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" --merged "$M" --labels "$L" --min-bars 18 --out "$R"
echo "BIG_EXPORT_DONE rc=$?"

date; echo "BIG_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$R" --merged "$M" --labels "$L" --top-k 3 --min-hold 3 --tag market_big
echo "BIG_WFBT_DONE rc=$?"

date; echo "BIG_FUSION_START"
$PY fusion_strategy.py --repr "$R" --merged "$M" --labels "$L" --with-gbdt --top-k 3 --tag market_big
echo "BIG_FUSION_DONE rc=$?"

date; echo "BIG_ROBUST_START"
$PY robustness_sweep.py --repr "$R" --merged "$M" --tag market_big --with-gbdt
echo "BIG_ROBUST_DONE rc=$?"

date; echo "ALL_MARKET_BIG_DONE"
