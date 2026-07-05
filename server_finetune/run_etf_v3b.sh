#!/usr/bin/env bash
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
M=$ROOT/data/ashare_etf_5min_v3b.parquet
L=$ROOT/data/labels_etf_5min_v3b.parquet
SEC=$ROOT/data/etf_sectors_v3b.json
TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
PRED=$ROOT/finetuned/ashare_market/basemodel/best_model
R=$ROOT/data/repr_etf_zs_v3b.npz
date; echo "V3B_LABELS_START"
$PY build_etf_labels.py --merged "$M" --sectors "$SEC" --out "$L"; echo "V3B_LABELS_DONE rc=$?"
date; echo "V3B_EXPORT_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" --merged "$M" --labels "$L" --min-bars 18 --out "$R"; echo "V3B_EXPORT_DONE rc=$?"
date; echo "V3B_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$R" --merged "$M" --labels "$L" --top-k 3 --min-hold 3 --tag etf_zs_v3b; echo "V3B_WFBT_DONE rc=$?"
date; echo "V3B_FUSION_START"
$PY fusion_strategy.py --repr "$R" --merged "$M" --labels "$L" --with-gbdt --top-k 3 --tag etf_zs_v3b; echo "V3B_FUSION_DONE rc=$?"
date; echo "V3B_EXEC_START"
$PY execution_backtest.py --repr "$R" --merged "$M" --labels "$L" --tag etf_zs_v3b --weights 0.2 0.3 0.5 --top-k 3 --min-hold 3; echo "V3B_EXEC_DONE rc=$?"
date; echo "V3B_ROBUST_START"
$PY robustness_sweep.py --repr "$R" --merged "$M" --tag etf_zs_v3b --with-gbdt; echo "V3B_ROBUST_DONE rc=$?"
date; echo "ALL_ETF_V3B_DONE"
