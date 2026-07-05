#!/usr/bin/env bash
# P1 任务对齐微调全流程(GPU 重活):
#   冻结 tokenizer 缓存 token -> 在 1456 股前 60% 时段端到端微调 predictor+head(双 seed) ->
#   同一份缓存 token 分别用「原始」「微调」predictor 导出表征(受控对比) ->
#   市场 post-cut 严格 OOS + ETF v2 全段 zero-shot OOS 双轨回测。
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
D=$ROOT/data
TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
BASE=$ROOT/finetuned/ashare_market/basemodel/best_model

MKT=$D/ashare_market_5min_big.parquet
MKL=$D/labels_market_5min_big.parquet
ETF=$D/ashare_etf_5min_v2.parquet
ETL=$D/labels_etf_5min_v2.parquet
MKC=$D/task_tokens_market.npz
ETC=$D/task_tokens_etf.npz
TS0=$ROOT/finetuned/ashare_market_task_s0
TS1=$ROOT/finetuned/ashare_market_task_s1

date; echo "STAGE0_TOKENIZE_MARKET_START"
$PY task_finetune.py --phase tokenize --merged "$MKT" --labels "$MKL" --tokenizer "$TOK" --cache "$MKC"
echo "STAGE0_DONE rc=$?"

date; echo "STAGE1_TOKENIZE_ETF_START"
$PY task_finetune.py --phase tokenize --merged "$ETF" --labels "$ETL" --tokenizer "$TOK" --cache "$ETC"
echo "STAGE1_DONE rc=$?"

date; echo "STAGE2_FINETUNE_S0_START"
$PY task_finetune.py --phase finetune --cache "$MKC" --predictor "$BASE" \
    --train-frac 0.6 --epochs 80 --patience 12 --batch-size 512 --lr 2e-4 --seed 0 --out-pred "$TS0"
echo "STAGE2_DONE rc=$?"

date; echo "STAGE3_FINETUNE_S1_START"
$PY task_finetune.py --phase finetune --cache "$MKC" --predictor "$BASE" \
    --train-frac 0.6 --epochs 80 --patience 12 --batch-size 512 --lr 2e-4 --seed 1 --out-pred "$TS1"
echo "STAGE3_DONE rc=$?"

CUT=$($PY -c "import torch;print(torch.load('$TS0/head.pt',map_location='cpu')['cut'])")
echo "ENCODER_CUT=$CUT"

date; echo "STAGE4_EXPORT_MARKET_BASE_START"
$PY task_finetune.py --phase export --cache "$MKC" --predictor "$BASE" --out "$D/repr_market_base_ft.npz"
echo "STAGE4_DONE rc=$?"

date; echo "STAGE5_EXPORT_MARKET_TASK_START"
$PY task_finetune.py --phase export --cache "$MKC" --predictor "$TS0" --out "$D/repr_market_task_s0.npz"
echo "STAGE5_DONE rc=$?"

date; echo "STAGE6_EXPORT_ETF_BASE_START"
$PY task_finetune.py --phase export --cache "$ETC" --predictor "$BASE" --out "$D/repr_etf_v2_base_ft.npz"
echo "STAGE6_DONE rc=$?"

date; echo "STAGE7_EXPORT_ETF_TASK_S0_START"
$PY task_finetune.py --phase export --cache "$ETC" --predictor "$TS0" --out "$D/repr_etf_v2_task_s0.npz"
echo "STAGE7_DONE rc=$?"

date; echo "STAGE8_EXPORT_ETF_TASK_S1_START"
$PY task_finetune.py --phase export --cache "$ETC" --predictor "$TS1" --out "$D/repr_etf_v2_task_s1.npz"
echo "STAGE8_DONE rc=$?"

# ===== 回测对比 =====
date; echo "STAGE9_BT_MARKET_BASE_START"
$PY fusion_strategy.py --repr "$D/repr_market_base_ft.npz" --merged "$MKT" --labels "$MKL" \
    --with-gbdt --top-k 3 --min-date "$CUT" --tag mkt_base_ft
echo "BT_MARKET_BASE_DONE rc=$?"

date; echo "STAGE10_BT_MARKET_TASK_START"
$PY fusion_strategy.py --repr "$D/repr_market_task_s0.npz" --merged "$MKT" --labels "$MKL" \
    --with-gbdt --top-k 3 --min-date "$CUT" --tag mkt_task_s0
echo "BT_MARKET_TASK_DONE rc=$?"

date; echo "STAGE11_BT_ETF_BASE_START"
$PY fusion_strategy.py --repr "$D/repr_etf_v2_base_ft.npz" --merged "$ETF" --labels "$ETL" \
    --with-gbdt --top-k 3 --tag etf_base_ft
echo "BT_ETF_BASE_DONE rc=$?"

date; echo "STAGE12_BT_ETF_TASK_S0_START"
$PY fusion_strategy.py --repr "$D/repr_etf_v2_task_s0.npz" --merged "$ETF" --labels "$ETL" \
    --with-gbdt --top-k 3 --tag etf_task_s0
echo "BT_ETF_TASK_S0_DONE rc=$?"

date; echo "STAGE13_BT_ETF_TASK_S1_START"
$PY fusion_strategy.py --repr "$D/repr_etf_v2_task_s1.npz" --merged "$ETF" --labels "$ETL" \
    --with-gbdt --top-k 3 --tag etf_task_s1
echo "BT_ETF_TASK_S1_DONE rc=$?"

date; echo "ALL_TASK_FT_DONE"
