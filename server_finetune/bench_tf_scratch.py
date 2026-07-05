"""非预训练深度 baseline(论文最强对照范式): 从零训练的小型 Transformer 编码器
直接在「上午 OHLCVA 序列 -> 下午三标签」上 walk-forward 监督训练(无任何预训练),
对照预训练 Kronos。产出行业分数表 data/benchsig_<tag>.parquet([date,sector,score]),
交给 benchmark_baselines.py --extra-signals 统一评估。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
TASKS = ["ret_pm", "style_mom", "sector_rot"]
MORNING_START, MORNING_END = "09:30", "11:30"
T_FIX = 22
TRAIN_MIN, RETRAIN = 120, 20


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def build_seq(merged, labels, t_fix=T_FIX):
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])
    SEQ, Y, DATES, SECS = [], [], [], []
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < t_fix:
            continue
        m = m.iloc[-t_fix:]
        SEQ.append(zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32)))
        row = lab.loc[(sym, date)]
        Y.append([float(row[t]) for t in TASKS])
        DATES.append(date); SECS.append(str(row["sector"]))
    return np.asarray(SEQ, np.float32), np.asarray(Y, np.float32), np.array(DATES), np.array(SECS)


class TinyTransformer(nn.Module):
    def __init__(self, d_in=6, d=64, n_heads=4, n_layers=2, n_out=3, dropout=0.1, seq_len=T_FIX):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        layer = nn.TransformerEncoderLayer(d, n_heads, d * 4, dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, x):
        h = self.enc(self.proj(x) + self.pos)
        return self.head(h.mean(1))


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def pairwise_rank_loss(pred, targ):
    """批内成对排序损失(任务对齐): 用随机配对近似 listwise, 对每个目标维度做 hinge,
    推动模型把高/低收益排对——与下游截面 RankIC 评估对齐。pred/targ: (B, n_out)。"""
    B = pred.shape[0]
    if B < 2:
        return pred.sum() * 0.0
    perm = torch.randperm(B, device=pred.device)
    dp = pred - pred[perm]                                     # (B, n_out)
    dy = targ - targ[perm]
    sgn = torch.sign(dy)
    return torch.nn.functional.softplus(-dp * sgn).mean()


def train_window(xt, yt, tr_idx, device, epochs=40, patience=6, bs=256, lr=1e-3, seed=0,
                 d=64, n_heads=4, n_layers=2, dropout=0.1,
                 init_state=None, loss_mode="mse", rank_lambda=0.3, seq_len=T_FIX):
    """xt, yt 已在 GPU 上(整份数据), tr_idx 为本窗口训练样本下标。
    init_state: 自监督预训编码器权重(暖启动); loss_mode: mse/rank/both。"""
    set_seed(seed)
    n = len(tr_idx)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    va = tr_idx[perm[:max(1, int(0.15 * n))]]
    tr = tr_idx[perm[int(0.15 * n):]]
    model = TinyTransformer(d=d, n_heads=n_heads, n_layers=n_layers, dropout=dropout,
                            seq_len=seq_len).to(device)
    if init_state is not None:                                # 自监督预训暖启动(只载编码器)
        model.load_state_dict(init_state, strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train(); rng.shuffle(tr)
        for i in range(0, len(tr), bs):
            b = torch.as_tensor(tr[i:i + bs], device=device)
            out = model(xt[b])
            mse = lossf(out, yt[b])
            if loss_mode == "mse":
                loss = mse
            elif loss_mode == "rank":
                loss = pairwise_rank_loss(out, yt[b])
            else:                                             # both
                loss = mse + rank_lambda * pairwise_rank_loss(out, yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vb = torch.as_tensor(va, device=device)
            vl = lossf(model(xt[vb]), yt[vb]).item()
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tag", default="etf_v2")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--retrain-every", type=int, default=RETRAIN)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-train", type=int, default=0,
                    help="每窗口训练样本上限(取最近 N 个, 0=不限), 用于大规模提速")
    ap.add_argument("--device", default="cuda:0", help="指定 GPU, 如 cuda:0/cuda:1, 用于多卡并行")
    ap.add_argument("--d", type=int, default=64, help="模型隐维度(容量放大)")
    ap.add_argument("--layers", type=int, default=2, help="Transformer 层数")
    ap.add_argument("--heads", type=int, default=4, help="注意力头数")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seq-cache", default="", help="序列缓存 npz 路径; 存在则直接加载, 否则构建后保存(多进程共享, 免重复 groupby)")
    ap.add_argument("--init-from", default="", help="自监督预训编码器 ckpt(pretrain_tf.py 产出), 暖启动每窗口微调")
    ap.add_argument("--loss", default="mse", choices=["mse", "rank", "both"], help="任务对齐损失")
    ap.add_argument("--rank-lambda", type=float, default=0.3)
    ap.add_argument("--tfix", type=int, default=T_FIX, help="上午序列长度(5min=22, 1min=120); 粒度消融用")
    ap.add_argument("--train-min", type=int, default=TRAIN_MIN, help="walk-forward 起始训练天数(短史调小)")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]
    train_min = args.train_min

    init_state = None
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device)
        init_state = {k: v.to(device) for k, v in ck["state"].items()}
        print(f"[init] 暖启动编码器 {args.init_from} (keys={len(init_state)}, d={ck.get('d')} L={ck.get('layers')})", flush=True)

    if args.seq_cache and os.path.exists(args.seq_cache):
        z = np.load(args.seq_cache, allow_pickle=True)
        SEQ, Y, dates, secs = z["SEQ"], z["Y"], z["dates"], z["secs"]
        print(f"[cache] 加载序列 {args.seq_cache} 样本 {len(Y)}", flush=True)
    else:
        SEQ, Y, dates, secs = build_seq(pd.read_parquet(args.merged), pd.read_parquet(args.labels), t_fix=args.tfix)
        if args.seq_cache:
            np.savez(args.seq_cache, SEQ=SEQ, Y=Y, dates=dates, secs=secs)
            print(f"[cache] 已保存序列 {args.seq_cache}", flush=True)
    print(f"样本 {len(Y)} device={device} d={args.d} layers={args.layers} heads={args.heads} "
          f"retrain={args.retrain_every} epochs={args.epochs} "
          f"bs={args.bs} max_train={args.max_train} seeds={seeds}", flush=True)
    uniq = np.array(sorted(np.unique(dates)))

    # 整份数据一次性上 GPU(避免每次重训重复搬运 -> 大规模关键提速)
    date_code = {d: i for i, d in enumerate(uniq)}
    drow = np.array([date_code[d] for d in dates], dtype=np.int64)  # 每样本所属交易日序号
    xt = torch.as_tensor(SEQ, device=device)
    yt_full = torch.as_tensor(Y, device=device)
    mu_g = sd_g = None

    rows = []
    last = -10**9
    models = None
    import time as _t
    t0 = _t.time()
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        if models is None or (di - last) >= args.retrain_every:
            tr_idx = np.where(drow < di)[0]
            if args.max_train and len(tr_idx) > args.max_train:
                tr_idx = tr_idx[-args.max_train:]            # 最近 N 个样本
            mu = Y[tr_idx].mean(0); sd = Y[tr_idx].std(0) + 1e-8
            mu_g = torch.as_tensor(mu, device=device); sd_g = torch.as_tensor(sd, device=device)
            yt = (yt_full - mu_g) / sd_g
            models = [train_window(xt, yt, tr_idx, device, epochs=args.epochs,
                                   patience=args.patience, bs=args.bs, lr=args.lr, seed=s,
                                   d=args.d, n_heads=args.heads, n_layers=args.layers,
                                   dropout=args.dropout, init_state=init_state,
                                   loss_mode=args.loss, rank_lambda=args.rank_lambda,
                                   seq_len=args.tfix)
                      for s in seeds]
            last = di
            print(f"  [retrain di={di}/{len(uniq)} {d}] tr={len(tr_idx)} {_t.time()-t0:.0f}s", flush=True)
        cur = np.where(drow == di)[0]
        if len(cur) == 0:
            continue
        with torch.no_grad():
            cb = torch.as_tensor(cur, device=device)
            pv = np.mean([m(xt[cb]).cpu().numpy() for m in models], axis=0)  # (n_cur, 3)
        for j, idx in enumerate(cur):
            rows.append((d, secs[idx], pv[j, 0], pv[j, 1], pv[j, 2]))

    df = pd.DataFrame(rows, columns=["date", "sector", "p0", "p1", "p2"])
    # 三标签: 各自行业聚合 + 日内 z, 等权融合
    def agg_z(col):
        S = df.groupby(["date", "sector"])[col].mean().unstack("sector").sort_index()
        return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)
    Sf = agg_z("p0") + agg_z("p1") + agg_z("p2")
    long = Sf.stack().rename("score").reset_index()
    long.columns = ["date", "sector", "score"]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"benchsig_{args.tag}.parquet")
    long.to_parquet(out)
    print(f"已保存 {out}  形状 {long.shape}")


if __name__ == "__main__":
    main()
