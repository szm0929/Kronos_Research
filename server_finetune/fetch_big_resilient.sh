#!/usr/bin/env bash
# 自愈式回传大文件: 连接极不稳时, 每个文件反复"重建SSH主连接 -> rsync --partial 断点续传"直到完整。
HOST=h800
RD="/root/autodl-tmp/kronos_research/server_finetune"
LD="/home/szm1149/kronos_research/server_finetune"
CP=/tmp/h800_big.sock
cd "$LD" || exit 1
mkdir -p data finetuned

ensure_master() {
  ssh -S $CP -O check $HOST 2>/dev/null && return 0
  for i in $(seq 1 30); do
    rm -f $CP
    ssh -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=6 \
        -M -S $CP -o ControlPersist=900 -fN $HOST 2>/dev/null
    ssh -S $CP -O check $HOST 2>/dev/null && { echo "  [master up, try $i]"; return 0; }
    sleep 4
  done
  return 1
}

fetch_one() {  # $1 remote-rel-path  $2 local-dir
  local rel="$1" dst="$2" base; base=$(basename "$rel")
  echo "=== 拉取 $base ($(date +%H:%M:%S)) ==="
  for attempt in $(seq 1 40); do
    if [ -f "$dst/$base" ] && ! [ -f "$dst/.$base.*" ]; then
      # 已存在且无临时块: 用 --append-verify 校验一致即跳过
      :
    fi
    ensure_master || { echo "  连接反复失败, 稍后重试"; sleep 10; continue; }
    if rsync -a --partial --append-verify --timeout=60 -e "ssh -S $CP" \
         "$HOST:$RD/$rel" "$dst/" 2>/dev/null; then
      echo "  ✓ 完成 $base"; return 0
    fi
    echo "  [断线, 第 $attempt 次重试续传...]"; sleep 6
  done
  echo "  ✗ $base 多次失败"; return 1
}

echo "########## 优先级1: 小文件 ##########"
fetch_one "data/universe1456.csv" "$LD/data"
fetch_one "dl_kronos.py" "$LD"
fetch_one "kronos_augment_fast.py" "$LD"

echo "########## 优先级2: 6.4y 主表征 ##########"
fetch_one "data/repr_market_bs_best.npz" "$LD/data"

echo "########## 优先级3: 弱池(#18)表征 ##########"
fetch_one "data/repr_market_big.npz" "$LD/data"
fetch_one "data/repr_market_big_best.npz" "$LD/data"

echo "########## 优先级4: 域微调权重 ##########"
rsync -a --partial --append-verify --timeout=60 -e "ssh -S $CP" \
    "$HOST:$RD/finetuned/" "$LD/finetuned/" 2>/dev/null && echo "  ✓ finetuned 完成" || echo "  finetuned 未完(可重跑)"

ssh -S $CP -O exit $HOST 2>/dev/null; rm -f $CP
echo "########## 全部结束 $(date +%H:%M:%S) ##########"
ls -lh data/repr_market_bs_best.npz data/repr_market_big.npz data/repr_market_big_best.npz 2>/dev/null | awk '{print $5,$9}'
