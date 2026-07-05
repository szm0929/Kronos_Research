#!/usr/bin/env bash
# P0-2 v3 拓宽行业截面: 30 只 ETF / 18 行业(新增军工/黄金/红利/煤炭/光伏/汽车/农业 + 传媒加厚),
# zero-shot(全市场编码器) 端到端。目标: 把 top-k 选择面从 11 扩到 18, 冲 CI 下界转正。
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
M=$ROOT/data/ashare_etf_5min_v3.parquet
L=$ROOT/data/labels_etf_5min_v3.parquet
SEC=$ROOT/data/etf_sectors_v3.json
TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
PRED=$ROOT/finetuned/ashare_market/basemodel/best_model
R=$ROOT/data/repr_etf_zs_v3.npz

date; echo "V3_LABELS_START"
$PY build_etf_labels.py --merged "$M" --sectors "$SEC" --out "$L"
echo "V3_LABELS_DONE rc=$?"

date; echo "V3_EXPORT_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" \
    --merged "$M" --labels "$L" --min-bars 18 --out "$R"
echo "V3_EXPORT_DONE rc=$?"

date; echo "V3_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$R" --merged "$M" --labels "$L" --top-k 3 --min-hold 3 --tag etf_zs_v3
echo "V3_WFBT_DONE rc=$?"

date; echo "V3_FUSION_START"
$PY fusion_strategy.py --repr "$R" --merged "$M" --labels "$L" --with-gbdt --top-k 3 --tag etf_zs_v3
echo "V3_FUSION_DONE rc=$?"

date; echo "V3_EXEC_START"
$PY execution_backtest.py --repr "$R" --merged "$M" --labels "$L" --tag etf_zs_v3 \
    --weights 0.2 0.3 0.5 --top-k 3 --min-hold 3
echo "V3_EXEC_DONE rc=$?"

date; echo "V3_ROBUST_START"
$PY robustness_sweep.py --repr "$R" --merged "$M" --tag etf_zs_v3 --with-gbdt
echo "V3_ROBUST_DONE rc=$?"

date; echo "ALL_ETF_V3_DONE"
