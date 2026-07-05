"""P0 架构: 从零 Transformer 编码器的「域内自监督预训练」(MAE 式掩码重建)。

动机: #16 证明该任务受"信号上限"约束。自监督预训给编码器一个价格形态先验,
看能否在不引入未来收益信息的前提下抬升下游信号。

严格防泄露: 预训练只用"上午 OHLCVA 序列 x"重建被掩码的时间步(不接触下午收益标签),
且只在 date < cutoff(默认=首个 OOS 日)的历史序列上预训, 对后续 walk-forward 因果安全。
产出编码器权重 ckpt, 交给 bench_tf_scratch.py --init-from 暖启动每个滚动窗口的微调。

用法:
  python pretrain_tf.py --seq-cache data/seqcache_market_bs.npz --cutoff-di 120 \
      --d 64 --layers 2 --heads 4 --epochs 60 --device cuda:0 --out data/ptenc_market_d64L2.pt
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from bench_tf_scratch import TinyTransformer, T_FIX, build_seq, set_seed


class MAEHead(nn.Module):
    """轻量重建解码: 对每个时间步隐状态映射回 6 维 OHLCVA。"""
    def __init__(self, d, d_in=6):
        super().__init__()
        self.dec = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_in))

    def forward(self, h):
        return self.dec(h)


def encode_tokens(model: TinyTransformer, x):
    """复用 TinyTransformer 的 proj+pos+enc, 返回逐时间步隐状态(不做 mean pool)。"""
    return model.enc(model.proj(x) + model.pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-cache", required=True)
    ap.add_argument("--cutoff-di", type=int, default=120,
                    help="只用 date 序号 < cutoff 的序列预训(因果安全), 对齐 walk-forward TRAIN_MIN")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mask-ratio", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)

    z = np.load(args.seq_cache, allow_pickle=True)
    SEQ, dates = z["SEQ"], z["dates"]
    uniq = np.array(sorted(np.unique(dates)))
    code = {d: i for i, d in enumerate(uniq)}
    drow = np.array([code[d] for d in dates], dtype=np.int64)
    mask_train = drow < args.cutoff_di                        # 因果: 仅历史
    X = torch.as_tensor(SEQ[mask_train], device=device)
    n = X.shape[0]
    print(f"预训样本 {n} (date<{args.cutoff_di}, 占全量 {n/len(SEQ):.1%}) device={device} "
          f"d={args.d} L={args.layers} mask={args.mask_ratio}", flush=True)

    enc = TinyTransformer(d=args.d, n_heads=args.heads, n_layers=args.layers,
                          dropout=args.dropout, seq_len=T_FIX).to(device)
    dec = MAEHead(args.d).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()),
                            lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    idx = np.arange(n)
    import time as _t
    t0 = _t.time()
    for ep in range(args.epochs):
        enc.train(); dec.train(); rng.shuffle(idx)
        tot = 0.0
        for i in range(0, n, args.bs):
            b = torch.as_tensor(idx[i:i + args.bs], device=device)
            xb = X[b]                                         # (B,T,6)
            B = xb.shape[0]
            m = (torch.rand(B, T_FIX, device=device) < args.mask_ratio)  # 掩码位置
            xin = xb.clone()
            xin[m] = 0.0                                      # 掩码置零
            h = encode_tokens(enc, xin)                       # (B,T,d)
            rec = dec(h)                                      # (B,T,6)
            if m.sum() == 0:
                continue
            loss = ((rec - xb)[m] ** 2).mean()                # 只在掩码位置算重建
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * B
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"  [ep {ep}] recon_mse={tot/n:.5f} {_t.time()-t0:.0f}s", flush=True)

    # 只存编码器(proj/pos/enc), 与 TinyTransformer 键名一致, 便于 --init-from 加载
    enc_state = {k: v for k, v in enc.state_dict().items()
                 if k.startswith(("proj.", "pos", "enc."))}
    torch.save({"state": enc_state, "d": args.d, "layers": args.layers,
                "heads": args.heads, "cutoff_di": args.cutoff_di}, args.out)
    print(f"已保存编码器权重 {args.out} (keys={len(enc_state)})")


if __name__ == "__main__":
    main()
