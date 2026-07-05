"""RD-Agent fin_model 场景的 Kronos 模型适配模板 (model.py)。

RD-Agent 模型场景要求生成的 model.py 满足:
  - 定义一个 torch.nn.Module 子类
  - 设置模块级变量 model_cls = <你的类>
  - 时序模型输入形状 (B, T, F): B=批, T=时间步, F=特征数
  - model_type = "TimeSeries"

本模板把 Kronos 思想"轻量化"为一个可在 qlib 工作流里训练的时序模型:
用一个小型 Transformer encoder 模拟 Kronos 的 token-序列建模, 输出截面预测分数。
真正接 Kronos 预训练权重时, 可在 __init__ 里加载冻结的 KronosTokenizer 做特征提取,
再接可训练的预测头 (见文末注释)。

放到 RD-Agent 模型 workspace 后, qlib 通过 pt_model_uri="model.model_cls" 加载。
"""
from __future__ import annotations

import torch
import torch.nn as nn

model_type = "TimeSeries"


class KronosLikeTSModel(nn.Module):
    def __init__(self, num_features: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        if x.dim() == 2:  # qlib 有时传 (B, T*F)，需还原
            raise ValueError("期望 (B, T, F) 时序输入, 请确认 step_len 配置")
        h = self.input_proj(x)
        h = self.encoder(h)
        h = h[:, -1, :]          # 取最后时间步表征
        return self.head(h).squeeze(-1)


# RD-Agent / qlib 通过该变量实例化模型
model_cls = KronosLikeTSModel


# ============================================================
# 接入真实 Kronos 预训练 Tokenizer 的方式 (生产级):
#
# from model import KronosTokenizer
# class KronosFrozenEncoderModel(nn.Module):
#     def __init__(self, num_features, ...):
#         super().__init__()
#         self.tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
#         for p in self.tok.parameters():   # 冻结
#             p.requires_grad_(False)
#         self.head = nn.Linear(self.tok.s1_bits + self.tok.s2_bits, 1)
#     def forward(self, x):
#         with torch.no_grad():
#             s1, s2 = self.tok.encode(x, half=True)   # token 序列
#         feat = build_token_features(s1, s2)          # 见 kronos_demo/extract_tokens.py
#         return self.head(feat).squeeze(-1)
# model_cls = KronosFrozenEncoderModel
# ============================================================
