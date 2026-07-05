# RD-Agent × Kronos 集成说明

本目录展示如何把 Kronos 接入微软 RD-Agent 的量化自动研发闭环。

## RD-Agent 是什么

RD-Agent 是 LLM 驱动的「自动量化工厂」：用大模型自动完成
**提出假设 → 写因子/模型代码 → qlib 回测 → 读反馈 → 迭代** 的研发循环。
对应命令：

| 命令 | 作用 |
|------|------|
| `rdagent fin_factor` | 自动挖掘/迭代**因子** |
| `rdagent fin_model`  | 自动迭代**模型** |
| `rdagent fin_quant`  | 因子+模型联合演化 |

## 两条接入路径

### 路径 A（推荐先做）：Kronos 作为「因子」

把 Kronos BSQ tokenizer 对上午高频数据生成的 token 统计量（熵、切换率、漂移等）
导出为 qlib 因子表，作为 RD-Agent 因子演化的起点（base factors），让 LLM 在其上迭代。

```bash
# 1. 先在 demo 环境生成因子表 (result.h5)
cd ../   # 回到 demo/
source .venv/bin/activate
python rdagent_integration/kronos_factor.py --out output/result.h5
```

产出的 `result.h5` 为 `MultiIndex(datetime, instrument)` + `KRONOS_*` 因子列，
正是 RD-Agent 因子场景要求的格式，可放到
`git_ignore_folder/factor_implementation_source_data/` 作为 SOTA 因子。

### 路径 B：Kronos 作为「模型」

`kronos_qlib_model.py` 是符合 RD-Agent `fin_model` 接口的 `model.py` 模板
（`torch.nn.Module` 子类 + `model_cls` + `model_type="TimeSeries"`）。
文件末尾注释给出了如何加载**冻结的 Kronos 预训练 tokenizer** 做特征提取再接预测头。

## 在本机跑 RD-Agent（注意事项）

RD-Agent 比纯 Kronos demo 重，要求：

1. **Python 3.10/3.11** + `pip install rdagent`
2. **一个 LLM API**（需 ChatCompletion + json_mode + embedding）——见 `.env.example`
3. **执行环境**：默认用 Docker；本机若无 Docker，可设 `MODEL_CoSTEER_env_type=conda`
   走 conda 环境 `rdagent4qlib`（首次自动装 qlib + 下载 A 股数据）
4. qlib 默认是**日频**数据；要做立项书的**日内高频**，需要把通达信 1 分钟数据
   转成 qlib 高频格式（qlib 支持 1min freq），或用路径 A 的因子表绕开 qlib 原生 dump

```bash
# 安装 (建议独立 conda/venv, python<=3.11)
pip install rdagent
cp demo/rdagent_integration/.env.example RD-Agent-main/.env   # 填 key
cd RD-Agent-main
rdagent health_check          # 检查 docker / LLM / 端口
rdagent fin_factor            # 启动因子演化
rdagent ui --port 19899 --log-dir log/   # 看演化过程
```

## 完整研究路线落地映射（对应立项书）

| 立项书阶段 | 本仓库实现 |
|------------|-----------|
| 数据准备 (高频 K 线库) | `demo/data/tdx_reader.py` + `build_dataset.py` |
| Tokenizer 应用 (生成 token) | `demo/kronos_demo/extract_tokens.py` |
| 特征工程 + 预测模型 | `demo/kronos_demo/style_signal.py` |
| 策略回测 | `style_signal.py` 内的日内多空回测 |
| 自动化迭代 (R&D Loop) | 本目录: `kronos_factor.py` / `kronos_qlib_model.py` + RD-Agent |
