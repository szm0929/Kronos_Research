# Kronos × RD-Agent 日内行业风格预测 Demo

对应立项申请书《基于 Kronos 高频 Tokenizer 的日内行业风格预测与交易策略研究》。
在本机 **WSL + RTX 4060 (8GB)** 上即可跑通 `kronos-small` 与 `kronos-base`。

## 1. 这个 Demo 做了什么

完整复刻立项书「数据 → Tokenizer → 特征 → 预测 → 回测」的最小可运行版本：

```
通达信 .lc1 (1分钟K线)
   │  data/tdx_reader.py + build_dataset.py   ← 解析 + 清洗 + 日期过滤
   ▼
清洗后 OHLCV (parquet)
   │  kronos_demo/run_predict.py              ← Kronos 自回归预测 (small/base)
   │  kronos_demo/extract_tokens.py           ← BSQ Tokenizer 离散化为 token 序列
   ▼
上午 token 序列 + 统计特征
   │  kronos_demo/style_signal.py             ← 上午token 预测 下午相对强弱
   ▼
日内多空策略回测 (ACC / AUC / 净值)
   │  rdagent_integration/                    ← 接入 RD-Agent 自动迭代
   ▼
RD-Agent 因子/模型演化闭环
```

## 2. 环境要求与本机适配

| 项 | 要求 | 本机 |
|----|------|------|
| GPU | 任意 NVIDIA (推理 small/base 需 ~2-3GB 显存) | RTX 4060 8GB ✅ |
| Python | 3.10 / 3.11 | uv 自动装 3.11 ✅ |
| 内存 | ≥ 8GB | 16GB（但 **WSL 默认只分到 7.6GB**，见下方建议）|
| 网络 | 能访问 huggingface.co (下载权重) | ✅ |

> **WSL 内存建议**：当前 WSL 只看到 7.6GB。在 Windows 用户目录建 `C:\Users\<你>\.wslconfig`：
> ```ini
> [wsl2]
> memory=12GB
> swap=8GB
> ```
> 然后 `wsl --shutdown` 重启。Kronos 推理本身够用，但后续 RD-Agent + qlib 较吃内存。

## 3. 快速开始

```bash
cd demo
bash setup_env.sh            # 1. 装环境 (uv + torch CUDA + 依赖)
bash download_weights.sh     # 2. 下载 Kronos 权重到本地 (curl 断点续传, 防 HF 卡顿)
source .venv/bin/activate
bash run_demo.sh             # 3. 端到端跑一遍
```

> **为什么单独下权重**：本机直连 huggingface.co 的大文件 CDN 容易中途断流（卡在 0 字节）。
> `download_weights.sh` 用 `curl --retry --continue` 断点续传到 `demo/models/`，
> `config.py` 会自动优先用本地权重。若你的网络能直连 HF，可跳过这步（脚本会自动从 HF 拉取）。

或分步：

```bash
# 1. 构建数据集 (默认 8 只代表性个股 + 沪深300, 区间 2025-11-21 ~ 2026-06-05)
python -m data.build_dataset

# 2. Kronos 预测 (small / base)
python -m kronos_demo.run_predict --model kronos-small --symbol sh600519
python -m kronos_demo.run_predict --model kronos-base  --symbol sh600519

# 3. 看单只股票上午 token 序列
python -m kronos_demo.extract_tokens --symbol sh600519

# 4. 上午 token -> 下午相对强弱预测 + 日内多空回测
python -m kronos_demo.style_signal
```

输出（图/回测）保存在 `demo/output/`。

## 4. 模型变体

| 模型 | 参数量 | Tokenizer | 上下文 | 4060 推理 | 4060 微调 |
|------|--------|-----------|--------|-----------|-----------|
| kronos-mini | 4.1M | Kronos-Tokenizer-2k | 2048 | 轻松 | 可 |
| **kronos-small** | 24.7M | Kronos-Tokenizer-base | 512 | 轻松 (~1-2GB) | 可 (小 batch) |
| **kronos-base** | 102.3M | Kronos-Tokenizer-base | 512 | 可 (~3-4GB) | 勉强/需技巧 |

## 5. 与立项书的对应

| 立项书 | 实现位置 |
|--------|----------|
| 构建高频 K 线数据库 | `data/tdx_reader.py`, `data/build_dataset.py` |
| 解析 Kronos Tokenizer / 生成 token | `kronos_demo/extract_tokens.py` |
| Token 金融语义 / 特征工程 | `extract_tokens.py::token_features` |
| 行业强弱预测模型 (盘中预测盘后) | `kronos_demo/style_signal.py` |
| 日内轮动策略回测 | `style_signal.py::long_short_backtest` |
| 自动化 R&D 迭代 | `rdagent_integration/` + RD-Agent |

## 6. 进一步扩展规模 / 租服务器

见仓库根目录或下方「服务器选型建议」。本机适合 **跑通 + 调试 + 小规模实验**；
要做全市场（5000+ 标的）微调与大规模回测，需要租用更高显存的云 GPU。
