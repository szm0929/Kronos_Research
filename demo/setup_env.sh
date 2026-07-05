#!/usr/bin/env bash
# 一键搭建 Kronos demo 运行环境 (WSL + RTX 4060)
# 用 uv 管理 Python 3.11 虚拟环境, torch 从 PyPI 安装 (linux wheel 自带 CUDA 12)。
set -e

cd "$(dirname "$0")"

# 1. 安装 uv (若没有)
if ! command -v uv &>/dev/null; then
  echo "[1/3] 安装 uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. 创建虚拟环境
echo "[2/3] 创建 Python 3.11 虚拟环境 ..."
uv venv --python 3.11 .venv

# 3. 安装依赖 (torch 从 pypi.org, 自带 CUDA)
echo "[3/3] 安装依赖 (torch 较大, 请耐心等待) ..."
source .venv/bin/activate
export UV_INDEX_URL="https://pypi.org/simple"
uv pip install torch numpy "pandas==2.2.2" "einops==0.8.1" \
  "huggingface_hub==0.33.1" "safetensors==0.6.2" "matplotlib==3.9.3" \
  "tqdm==4.67.1" pyarrow scikit-learn tables

echo
echo "完成! 验证 GPU:"
python -c "import torch; print('torch', torch.__version__, 'CUDA可用:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo
echo "下一步:"
echo "  source .venv/bin/activate"
echo "  python -m data.build_dataset                 # 构建数据集"
echo "  python -m kronos_demo.run_predict --model kronos-small --symbol sh600519"
echo "  python -m kronos_demo.style_signal           # 上午token->下午强弱预测"
