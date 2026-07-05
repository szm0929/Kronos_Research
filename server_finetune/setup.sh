#!/usr/bin/env bash
# 在 GPU 服务器上准备 Kronos 微调环境 (镜像已自带 PyTorch 2.8 + CUDA 12.8)。
# 用法: bash setup.sh
set -e

PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

echo "=== 1. 校验 GPU / PyTorch ==="
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("vram(GB):", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))
PY

echo "=== 2. 安装 Kronos 微调依赖 ==="
pip install -i "$PIP_MIRROR" \
    "einops==0.8.1" "huggingface_hub==0.33.1" "safetensors==0.6.2" \
    "tqdm==4.67.1" "pandas==2.2.2" pyyaml pyarrow matplotlib scikit-learn scipy

echo "=== 3. 自检: 能否加载本地权重 + 多股数据集 ==="
REPO="$(cd "$(dirname "$0")/.." && pwd)"
python - "$REPO" <<'PY'
import sys, os
repo = sys.argv[1]
sys.path.insert(0, os.path.join(repo, "Kronos-master"))
from model import Kronos, KronosTokenizer  # noqa
print("Kronos 模型类导入成功")
tok_dir = os.path.join(repo, "demo/models/Kronos-Tokenizer-base")
base_dir = os.path.join(repo, "demo/models/Kronos-base")
print("tokenizer 权重存在:", os.path.isdir(tok_dir))
print("predictor 权重存在:", os.path.isdir(base_dir))
PY

echo "=== 环境准备完成 ==="
