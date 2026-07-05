#!/usr/bin/env bash
# 用 curl 断点续传下载 Kronos 权重到本地 (网络不稳时比 HF python 下载器更可靠)。
# 下载到 demo/models/<repo>/, 脚本会让 from_pretrained 直接用本地路径。
set -u
cd "$(dirname "$0")"
BASE="https://huggingface.co"
MODELS_DIR="models"
mkdir -p "$MODELS_DIR"

# repo 名 -> 需要的文件
fetch() {
  local repo="$1"; shift
  local dir="$MODELS_DIR/$(basename "$repo")"
  mkdir -p "$dir"
  for f in "$@"; do
    local url="$BASE/$repo/resolve/main/$f"
    local out="$dir/$f"
    echo ">> $repo / $f"
    # --retry-all-errors + -C - 实现断线续传; 循环兜底直到文件非空且 http ok
    for attempt in $(seq 1 30); do
      curl -L --fail --retry 20 --retry-all-errors --retry-delay 3 \
           --connect-timeout 30 -C - -o "$out" "$url" && break
      echo "   重试 $attempt ..."; sleep 2
    done
    ls -la "$out"
  done
}

fetch "NeoQuasar/Kronos-Tokenizer-base" config.json model.safetensors
fetch "NeoQuasar/Kronos-small"          config.json model.safetensors
fetch "NeoQuasar/Kronos-base"           config.json model.safetensors

echo
echo "完成! 本地权重位于 demo/$MODELS_DIR/"
ls -laR "$MODELS_DIR" | grep -E "safetensors|json|/"
