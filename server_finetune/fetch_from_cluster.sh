#!/usr/bin/env bash
# 增量回传集群实验数据到本地(只拉本地缺失/更新的, 不重复传已有 3.7G)。
# 用法: bash fetch_from_cluster.sh [ssh别名]   默认 h800
set -uo pipefail

HOST="${1:-h800}"
RD="/root/autodl-tmp/kronos_research/server_finetune"     # 集群目录
LD="/home/szm1149/kronos_research/server_finetune"        # 本地目录
mkdir -p "$LD/data" "$LD/logs"

echo "===== 从 $HOST 增量回传 ====="
ssh -o ConnectTimeout=15 "$HOST" 'echo 连接OK' || { echo "连不上 $HOST, 先在控制台开机并确认端口"; exit 1; }

# rsync 通用参数: 压缩 + 只传本地没有的(--ignore-existing 防止覆盖本地新图/文档), 显示进度
RS="rsync -az --info=progress2 -e ssh"

echo "--- (1) #19 里程碑结果 json (个股赢家等) ---"
$RS --include='stockxs*.json' --include='xsattn*.json' --include='e2e_*.json' \
    --include='riskoverlay*.json' --include='reeval*.json' \
    --exclude='*' "$HOST:$RD/data/" "$LD/data/"

echo "--- (2) 全部结果 json 补齐 (只拉本地缺失) ---"
$RS --ignore-existing --include='*.json' --exclude='*' "$HOST:$RD/data/" "$LD/data/"

echo "--- (3) 集成成员/基准信号 parquet (小文件, 只拉缺失) ---"
$RS --ignore-existing --include='stocksig*.parquet' --include='benchsig*.parquet' \
    --exclude='*' "$HOST:$RD/data/" "$LD/data/"

echo "--- (4) 训练/运行日志 ---"
$RS --ignore-existing "$HOST:$RD/logs/" "$LD/logs/"

echo "--- (5) 所有图 png ---"
$RS --ignore-existing --include='*.png' --exclude='*' "$HOST:$RD/data/" "$LD/data/"

echo "===== 完成. 本地 data/ 现有: ====="
echo "  json: $(ls $LD/data/*.json 2>/dev/null | wc -l)  parquet: $(ls $LD/data/*.parquet 2>/dev/null | wc -l)  png: $(ls $LD/data/*.png 2>/dev/null | wc -l)"
echo "  logs: $(ls $LD/logs/ 2>/dev/null | wc -l) 个"
echo
echo "[可选] 模型 checkpoint 很大, 论文一般不需要; 如需单独跑:"
echo "  rsync -az --info=progress2 -e ssh $HOST:$RD/finetuned/ $LD/finetuned/"
