# Kronos A 股 GPU 微调 · 上手指南

把本地仓库 + 通达信分钟数据上传到 GPU 集群, 在 GPU 上完成:
1. **Kronos 微调**(替代 zero-shot) —— 用 48 只 A 股分钟 K 线微调 tokenizer + predictor;
2. **token 序列端到端时序模型** —— 在微调后的离散 token 上训练 Transformer;
3. **多标签** —— 同时预测 下午收益 / 风格暴露(横截面动量) / 行业轮动。

节点(AutoDL 风格): `vGPU-48GB ×1, 25 vCPU, 92GB RAM`; 镜像 `PyTorch 2.8 / Python 3.12 / CUDA 12.8`;
系统盘 30G(小) + 数据盘 50G(`/root/autodl-tmp`, **代码与产出都放这里**);
`ssh -p 49098 root@connect.westb.seetacloud.com`。

---

## 第 0 步 · 本机准备
所有脚本在 `server_finetune/` 下。上传约 **570MB**(已排除 3.2G 的 `.venv` 和 747M 的 RD-Agent)。

## 第 1 步 · 配置免密(可选但推荐)
```bash
ssh-keygen -t ed25519        # 若本机还没有密钥, 一路回车
ssh-copy-id -p 49098 root@connect.westb.seetacloud.com   # 输一次密码
```
之后 rsync/ssh 不再要密码。

## 第 2 步 · 上传代码 + 数据 + 权重(本机执行)
```bash
bash server_finetune/upload.sh
```
内容: `Kronos-master/`(含官方微调代码)、`demo/models/`(已下好的 small/base/tokenizer 权重)、
`demo/cache/minute/`(48 股分钟 parquet)、`server_finetune/`(本套脚本)。
目标: `/root/autodl-tmp/kronos_research/`。

> 数据更大时(扩到全市场)单独 rsync `demo/cache/minute/`, 断点续传: `rsync -avzP --append-verify ...`。

## 第 3 步 · 登录 + 装环境
```bash
ssh -p 49098 root@connect.westb.seetacloud.com
cd /root/autodl-tmp/kronos_research/server_finetune
bash setup.sh        # 校验 GPU, 装 einops/safetensors/pyyaml/pyarrow/sklearn 等
```
镜像自带 PyTorch+CUDA, 只补 Kronos 轻量依赖。脚本末尾会自检能否加载本地权重。

> 长任务务必在 `tmux` 里跑, 断线不丢: `tmux new -s ft` (重连 `tmux a -t ft`)。

## 第 4 步 · 数据准备
```bash
cd /root/autodl-tmp/kronos_research/server_finetune
python prepare_data.py     # 48 股分钟 -> data/ashare_minute.parquet (含 symbol 列)
python labels.py           # -> data/labels.parquet (ret_pm/style_mom/sector_rot)
```

## 第 5 步 · 微调 Kronos(替代 zero-shot)
核心: 官方 `finetune_csv` 默认把单 CSV 整体切窗口, 多股拼接会**跨股污染**。
`run_finetune.py` 用 `MultiStockKlineDataset` 做 monkey-patch —— 按股票分组、绝不跨股切窗,
**不改官方任何源码**, 直接复用官方"先 tokenizer 后 predictor"的串联训练。
```bash
# 完整微调 (tokenizer 8 epoch + predictor 8 epoch), 单卡
python run_finetune.py --config config_ashare.yaml --stride 16

# 只微调 predictor(已有微调 tokenizer 时)
python run_finetune.py --config config_ashare.yaml --skip-tokenizer
```
产出:
- tokenizer: `finetuned/ashare_base_minute/tokenizer/best_model/`
- predictor: `finetuned/ashare_base_minute/basemodel/best_model/`

> 参数在 `config_ashare.yaml`: `lookback_window=256, predict_window=48, batch_size=32`。
> 显存有余可调大 `batch_size` 到 64; `--stride` 调小(如 8)样本更密、更慢。
> 多卡时: `DIST_BACKEND=nccl torchrun --standalone --nproc_per_node=N run_finetune.py ...`。

## 第 6 步 · 端到端多标签时序模型
在微调后的 token 上训练, 并与 zero-shot tokenizer 对比:
```bash
# 微调后 tokenizer
python train_downstream.py \
    --tokenizer finetuned/ashare_base_minute/tokenizer/best_model

# 基线: 官方 zero-shot tokenizer
python train_downstream.py \
    --tokenizer /root/autodl-tmp/kronos_research/demo/models/Kronos-Tokenizer-base
```
输出每个标签的验证集 IC(Spearman) 与最佳 mean IC; 预测存 `data/downstream_pred.parquet`。
对比两者 IC 即可量化"微调 vs zero-shot"的增益。

---

## 关键注意
- **盘位**: 一切放 `/root/autodl-tmp`(50G 数据盘); 系统盘只有 30G, 别把权重/产出写到 `/root`。
- **断线**: 用 `tmux`; 微调日志在 `finetuned/ashare_base_minute/logs/`。
- **显存**: base 模型 + batch32 + len256 远低于 48G; OOM 时先降 batch。
- **扩量路线**: 当前 48 股是验证规模。扩到数百股只需把更多分钟 parquet 放进
  `demo/cache/minute/` 并加进 `demo/universe.py`, 重跑第 4~6 步; dataset 已按股分组, 天然支持。
- **多标签可扩**: `labels.py` 里再加列(如波动率风格、隔夜跳空), `train_downstream.py` 的
  `TASKS` 同步加入即可多一个预测头。

## 脚本清单
| 文件 | 作用 | 运行位置 |
|------|------|----------|
| `upload.sh` | rsync 上传仓库+数据+权重 | 本机 |
| `setup.sh` | 装依赖 + GPU/权重自检 | 服务器 |
| `prepare_data.py` | 48 股分钟 -> 合并 parquet | 服务器 |
| `labels.py` | 构造下午收益/风格/行业三标签 | 服务器 |
| `ashare_dataset.py` | 多股安全 dataset(不跨股切窗) | (被 import) |
| `run_finetune.py` | monkey-patch 接官方串联微调 | 服务器 GPU |
| `config_ashare.yaml` | 微调超参/路径 | 配置 |
| `train_downstream.py` | token 序列端到端多标签模型 | 服务器 GPU |
