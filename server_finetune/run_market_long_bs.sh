#!/usr/bin/env bash
# 鲁棒性检验(数据到位后一键起跑): baostock 扩展 2020->2026(~5年/多 regime)股票行业轮动,
# 用冻结的域微调市场编码器 zero-shot 编码(2020-2023 对编码器为真 OOS), 跑 walk-forward + 多标签融合 + 稳健性,
# 看 +12% 头条是否跨 regime 稳健、bootstrap CI 下界能否过 0。
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
D=$ROOT/data
TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
PRED=$ROOT/finetuned/ashare_market/basemodel/best_model
M=$D/ashare_market_5min_bs.parquet
L=$D/labels_market_5min_bs.parquet
R=$D/repr_market_bs.npz

date; echo "BS_LABELS_START"
$PY build_labels_bs.py --merged "$M" --universe "$D/universe378.csv" --out "$L"
echo "BS_LABELS_DONE rc=$?"

date; echo "BS_EXPORT_START"
$PY export_repr.py --tokenizer "$TOK" --predictor "$PRED" --merged "$M" --labels "$L" --min-bars 18 --out "$R"
echo "BS_EXPORT_DONE rc=$?"

date; echo "BS_WFBT_START"
$PY walk_forward_bootstrap.py --repr "$R" --merged "$M" --labels "$L" --top-k 3 --min-hold 3 --tag market_bs
echo "BS_WFBT_DONE rc=$?"

date; echo "BS_FUSION_START"
$PY fusion_strategy.py --repr "$R" --merged "$M" --labels "$L" --with-gbdt --top-k 3 --tag market_bs
echo "BS_FUSION_DONE rc=$?"

date; echo "BS_ROBUST_START"
$PY robustness_sweep.py --repr "$R" --merged "$M" --tag market_bs --with-gbdt
echo "BS_ROBUST_DONE rc=$?"

date; echo "ALL_MARKET_BS_DONE"
