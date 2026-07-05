#!/bin/bash
# Task B 链: Kronos 不确定性特征 -> 合并入词表 -> 第二轮成本感知演化(告知 LLM 新特征)
set -e
cd /root/autodl-tmp/kronos_research/server_finetune
PY=/root/miniconda3/bin/python
set -a; . ./ds_key.env; set +a

echo "=== [1/3] 生成 Kronos 不确定性特征 $(date) ==="
$PY kronos_unc_feats.py --merged data/ashare_market_5min_bs.parquet \
  --feats data/factor_feats_bs.parquet \
  --tokenizer finetuned/ashare5min_long/tokenizer/best_model \
  --predictor finetuned/ashare5min_long/basemodel/best_model \
  --device cuda:0 --out data/kronos_unc_bs.parquet

echo "=== [2/3] 合并入因子词表 $(date) ==="
$PY merge_kro_feats.py --feats data/factor_feats_bs.parquet \
  --unc data/kronos_unc_bs.parquet --out data/factor_feats_bs_kro.parquet

echo "=== [3/3] 第二轮 LLM 演化(含 Kronos 特征) $(date) ==="
EXTRA="【新增 Kronos 概率头特征(测试其是否带来正交增益)】: kro_ent=下一token预测熵(越高越不确定), kro_mxp=最大概率(置信度), kro_cn=上下文隐状态范数; 对应截面z版本 csz_kro_ent/csz_kro_mxp/csz_kro_cn。可尝试用它们做置信度门控(低置信度降暴露)或与 tf 交互。"
$PY llm_factor_evolve.py --feats data/factor_feats_bs_kro.parquet \
  --rounds 30 --cost-bps 5 --tag bs_kro --extra-doc "$EXTRA"

echo "=== Task B 全部完成 $(date) ==="
