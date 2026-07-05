#!/usr/bin/env bash
# 端到端跑一遍 demo: 数据 -> Kronos预测 -> 上午token->下午强弱预测
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

echo "==================== 1. 构建通达信 1 分钟数据集 ===================="
python -m data.build_dataset

echo
echo "==================== 2. Kronos-small 预测 demo ===================="
python -m kronos_demo.run_predict --model kronos-small --symbol sh600519 --lookback 360 --pred-len 60

echo
echo "==================== 3. Kronos-base 预测 demo ===================="
python -m kronos_demo.run_predict --model kronos-base --symbol sh600519 --lookback 360 --pred-len 60

echo
echo "==================== 4. 立项书核心: 上午token -> 下午相对强弱 ===================="
python -m kronos_demo.style_signal --tokenizer NeoQuasar/Kronos-Tokenizer-base

echo
echo "全部完成! 输出在 demo/output/"
