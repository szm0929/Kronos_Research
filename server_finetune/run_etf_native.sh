#!/usr/bin/env bash
# ETF 原生端到端任务: 在真实可成交标的(17 行业 ETF)上重训信号, 回答
# 「成分股->ETF 迁移失效」是口径错配(换原生载体可救) 还是 信号本身无效。
#
# 设计: zero-shot 对照最先跑(保证至少有 ETF 原生 zero-shot 结论), 微调分支作增量;
#       每阶段 echo rc, 任一步失败不影响已落盘结果。全程复用已验证脚本
#       (export_repr / walk_forward_bootstrap / fusion_strategy / compare_ic)。
#
# 启动:
#   screen -dmS etfnat bash -c 'bash run_etf_native.sh > /tmp/etfnat.log 2>&1; echo __EXIT__ >> /tmp/etfnat.log'
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
ROOT=/root/autodl-tmp/kronos_research/server_finetune
MERGED=$ROOT/data/ashare_etf_5min.parquet
LABELS=$ROOT/data/labels_etf_5min.parquet
MKT_TOK=$ROOT/finetuned/ashare_market/tokenizer/best_model
MKT_PRED=$ROOT/finetuned/ashare_market/basemodel/best_model

run_signals () {  # $1=repr_path $2=tag
    local R=$1 T=$2
    date; echo "WFBT_${T}_START"
    $PY walk_forward_bootstrap.py --repr "$R" --merged "$MERGED" --labels "$LABELS" \
        --top-k 3 --min-hold 3 --tag "$T"
    echo "WFBT_${T}_DONE rc=$?"
    date; echo "FUSION_${T}_START"
    $PY fusion_strategy.py --repr "$R" --merged "$MERGED" --labels "$LABELS" \
        --with-gbdt --top-k 3 --tag "$T"
    echo "FUSION_${T}_DONE rc=$?"
    date; echo "IC_${T}_START"
    $PY compare_ic.py "$R"
    echo "IC_${T}_DONE rc=$?"
}

# ---------- STAGE 0: ETF 标签 ----------
date; echo "STAGE0_LABELS_START"
$PY build_etf_labels.py --merged "$MERGED" --sectors "$ROOT/data/etf_sectors.json" --out "$LABELS"
echo "STAGE0_LABELS_DONE rc=$?"

# ---------- STAGE 1: zero-shot 对照(market predictor 编码 ETF), 最先出结论 ----------
date; echo "STAGE1_ZS_EXPORT_START"
$PY export_repr.py --tokenizer "$MKT_TOK" --predictor "$MKT_PRED" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_etf_zs.npz"
echo "STAGE1_ZS_EXPORT_DONE rc=$?"
run_signals "$ROOT/data/repr_etf_zs.npz" etf_zs

# ---------- STAGE 2: ETF 原生微调 lookback192 ----------
date; echo "STAGE2_FT192_FINETUNE_START"
$PY run_finetune.py --config config_etf.yaml --stride 20
echo "STAGE2_FT192_FINETUNE_DONE rc=$?"
date; echo "STAGE2_FT192_EXPORT_START"
$PY export_repr.py --tokenizer "$ROOT/finetuned/ashare_etf/tokenizer/best_model" \
    --predictor "$ROOT/finetuned/ashare_etf/basemodel/best_model" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_etf_ft192.npz"
echo "STAGE2_FT192_EXPORT_DONE rc=$?"
run_signals "$ROOT/data/repr_etf_ft192.npz" etf_ft192

# ---------- STAGE 3: ETF 原生微调 lookback384 ----------
date; echo "STAGE3_FT384_FINETUNE_START"
$PY run_finetune.py --config config_etf_long.yaml --stride 20
echo "STAGE3_FT384_FINETUNE_DONE rc=$?"
date; echo "STAGE3_FT384_EXPORT_START"
$PY export_repr.py --tokenizer "$ROOT/finetuned/ashare_etf_long/tokenizer/best_model" \
    --predictor "$ROOT/finetuned/ashare_etf_long/basemodel/best_model" \
    --merged "$MERGED" --labels "$LABELS" --min-bars 18 --out "$ROOT/data/repr_etf_ft384.npz"
echo "STAGE3_FT384_EXPORT_DONE rc=$?"
run_signals "$ROOT/data/repr_etf_ft384.npz" etf_ft384

date; echo "ALL_ETF_NATIVE_DONE"
