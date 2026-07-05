#!/usr/bin/env bash
# 下游多标签对比矩阵 (多 seed + 早停):
#   zs_token   : zero-shot tokenizer + 小Transformer
#   ft_token   : 微调 tokenizer    + 小Transformer
#   ft_kronos  : 微调 tokenizer    + 微调 predictor 编码器
#
# 用法: bash run_compare.sh [EXP_NAME]   (默认 ashare_base_minute, 即 48 股微调权重)
#   微调完 95 股后: bash run_compare.sh ashare95_minute
set -e
cd "$(dirname "$0")"

EXP="${1:-ashare_base_minute}"
PY="${PY:-/root/miniconda3/bin/python}"
ROOT=/root/autodl-tmp/kronos_research
SEEDS="${SEEDS:-0,1,2}"

TOK_ZS="$ROOT/demo/models/Kronos-Tokenizer-base"
TOK_FT="$ROOT/server_finetune/finetuned/$EXP/tokenizer/best_model"
PRED_FT="$ROOT/server_finetune/finetuned/$EXP/basemodel/best_model"

echo "########## [1/3] zero-shot tokenizer + token-transformer ##########"
"$PY" train_downstream.py --encoder token --tokenizer "$TOK_ZS" --seeds "$SEEDS" --tag "zs_token"

echo "########## [2/3] 微调 tokenizer($EXP) + token-transformer ##########"
"$PY" train_downstream.py --encoder token --tokenizer "$TOK_FT" --seeds "$SEEDS" --tag "ft_token_$EXP"

echo "########## [3/3] 微调 tokenizer + 微调 predictor 编码器($EXP) ##########"
"$PY" train_downstream.py --encoder kronos --tokenizer "$TOK_FT" --predictor "$PRED_FT" --seeds "$SEEDS" --tag "ft_kronos_$EXP"

echo "ALL_DONE_COMPARE"
