#!/usr/bin/env bash
# 在【本地 WSL】执行: 把仓库代码 + 通达信数据 + Kronos 权重上传到 GPU 服务器。
# 排除 .venv (3.2G) 和微调用不到的 RD-Agent (747M), 实际上传约 570M。
#
# 用法:
#   bash server_finetune/upload.sh
# 若想免密(推荐): 先 ssh-copy-id, 见 GUIDE_CN.md 第 1 步。
set -e

PORT=49098
HOST="root@connect.westb.seetacloud.com"
DEST="/root/autodl-tmp/kronos_research"
SRC="$(cd "$(dirname "$0")/.." && pwd)/"

echo "源: $SRC"
echo "目标: $HOST:$DEST"

# 确保目标目录存在
ssh -p "$PORT" "$HOST" "mkdir -p $DEST"

rsync -avzP -e "ssh -p $PORT" \
    --exclude='.venv*' \
    --exclude='RD-Agent-main' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    --exclude='demo/output' \
    --exclude='*.log' \
    "$SRC" "$HOST:$DEST/"

echo "=== 上传完成 -> $HOST:$DEST ==="
