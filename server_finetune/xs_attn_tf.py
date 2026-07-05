"""#4 截面注意力 TF: 时序编码每只个股上午序列 -> 当日跨股票(截面)注意力 -> 个股分数。
个股得分依赖当日整个截面(建模板块传染/龙头扩散), 对照独立编码的 stock_xs_tf。
按"日"成批训练(每批=当日全部个股), walk-forward 多 seed, 复用个股级回测。

用法:
  python xs_attn_tf.py --seq-cache data/seqcache_bs_stock.npz --seeds 0,1,2,3 \
      --retrain-every 120 --epochs 15 --cost-bps 5 --device cuda:2 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from bench_tf_scratch import T_FIX, set_seed, pairwise_rank_loss
from stock_xs_tf import backtest_stock, daily_xs_z

TRADING_DAYS_YEAR = 242


class XSAttnTransformer(nn.Module):
    """时序编码(共享) + 截面注意力(当日跨股) -> 个股多任务分数。"""
    def __init__(self, d_in=6, d=64, heads=4, t_layers=2, x_layers=1, n_out=3, dropout=0.1, seq_len=T_FIX):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        tl = nn.TransformerEncoderLayer(d, heads, d * 4, dropout, batch_first=True, activation="gelu")
        self.tenc = nn.TransformerEncoder(tl, t_layers)
        xl = nn.TransformerEncoderLayer(d, heads, d * 4, dropout, batch_first=True, activation="gelu")
        self.xenc = nn.TransformerEncoder(xl, x_layers)   # 无位置编码 -> 排列不变
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, n_out))

    def forward(self, x):            # x: (n_stocks, T, d_in) 当日全部个股
        h = self.tenc(self.proj(x) + self.pos).mean(1)     # (n_stocks, d)
        h = self.xenc(h.unsqueeze(0)).squeeze(0)           # 截面注意力: 视为 1×n_stocks 序列
        return self.head(h)                                # (n_stocks, n_out)


def _ann_sharpe(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 and sd > 0 else 0.0


def train_xs(xt, yt, day_idx, tr_days, device, seed, d, heads, t_layers, x_layers, dropout,
             lr, epochs, patience, loss_mode, rank_lambda):
    set_seed(seed)
    model = XSAttnTransformer(d=d, heads=heads, t_layers=t_layers, x_layers=x_layers,
                             dropout=dropout, seq_len=T_FIX).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()
    rng = np.random.default_rng(seed)
    n = len(tr_days); vc = max(1, int(0.15 * n))
    va_days = tr_days[-vc:]; fit_days = tr_days[:-vc]
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train(); order = list(fit_days); rng.shuffle(order)
        for di in order:
            idx = day_idx[di]
            if len(idx) < 20:
                continue
            out = model(xt[idx]); tgt = yt[idx]
            loss = mse(out, tgt)
            if loss_mode in ("rank", "both"):
                rl = pairwise_rank_loss(out, tgt)
                loss = rl if loss_mode == "rank" else loss + rank_lambda * rl
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0; c = 0
            for di in va_days:
                idx = day_idx[di]
                if len(idx) < 20:
                    continue
                vl += mse(model(xt[idx]), yt[idx]).item(); c += 1
            vl = vl / max(c, 1)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-cache", required=True)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--retrain-every", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--t-layers", type=int, default=2)
    ap.add_argument("--x-layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", default="both", choices=["mse", "rank", "both"])
    ap.add_argument("--rank-lambda", type=float, default=0.3)
    ap.add_argument("--train-min", type=int, default=120)
    ap.add_argument("--max-days", type=int, default=500)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]

    z = np.load(args.seq_cache, allow_pickle=True)
    SEQ, Y = z["SEQ"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms = z["syms"].astype(str)
    uniq = np.array(sorted(set(dates))); dcode = {d: i for i, d in enumerate(uniq)}
    drow = np.array([dcode[d] for d in dates], dtype=np.int64)
    print(f"样本 {len(Y)} | 股 {len(set(syms))} | 日 {len(uniq)} | seeds={seeds}", flush=True)

    xt = torch.as_tensor(SEQ, device=device)
    yt_full = torch.as_tensor(Y, device=device)
    day_idx = {di: torch.as_tensor(np.where(drow == di)[0], device=device) for di in range(len(uniq))}

    import time as _t
    t0 = _t.time(); rows = []; last = -10**9; models = None
    for di in range(len(uniq)):
        if di < args.train_min:
            continue
        if models is None or (di - last) >= args.retrain_every:
            tr_days = [d for d in range(di) if len(day_idx[d]) >= 20]
            if args.max_days and len(tr_days) > args.max_days:
                tr_days = tr_days[-args.max_days:]
            trs = np.concatenate([day_idx[d].cpu().numpy() for d in tr_days])
            mu = Y[trs].mean(0); sd = Y[trs].std(0) + 1e-8
            yt = (yt_full - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
            models = [train_xs(xt, yt, day_idx, tr_days, device, s, args.d, args.heads,
                               args.t_layers, args.x_layers, args.dropout, args.lr, args.epochs,
                               args.patience, args.loss, args.rank_lambda) for s in seeds]
            last = di
            print(f"  [retrain di={di}/{len(uniq)}] tr_days={len(tr_days)} {_t.time()-t0:.0f}s", flush=True)
        idx = day_idx[di]
        if len(idx) < 20:
            continue
        with torch.no_grad():
            pv = np.mean([m(xt[idx]).cpu().numpy() for m in models], axis=0)
        sc = daily_xs_z(pv[:, 0]) + daily_xs_z(pv[:, 1])
        ii = idx.cpu().numpy()
        for j, gi in enumerate(ii):
            rows.append((uniq[di], syms[gi], float(sc[j]), float(Y[gi, 0])))

    sig = pd.DataFrame(rows, columns=["date", "symbol", "score", "ret_pm"])
    sig.to_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                f"stocksig_xsattn_{args.tag}.parquet"))
    res = backtest_stock(sig["score"].values, sig["ret_pm"].values, sig["date"].values,
                         sig["symbol"].values, args.cost_bps, k=args.decile)
    res["tag"] = args.tag; res["cost_bps"] = args.cost_bps; res["model"] = "xs_attn"
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                    f"xsattn_{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
    lo, ls = res["long_only"], res["long_short"]
    print("\n===== 截面注意力 TF =====", flush=True)
    print(f"RankIC={res['rank_ic']:.4f}(t={res['rank_ic_t']:.2f})", flush=True)
    print(f"多头top{int(args.decile*100)}%: netSh={lo['net_sharpe']:.2f} CIlo={lo['ci_lo']:+.3f} P>0={lo['p_gt0']:.2f}", flush=True)
    print(f"多空decile: netSh={ls['net_sharpe']:.2f} CIlo={ls['ci_lo']:+.3f} P>0={ls['p_gt0']:.2f}", flush=True)


if __name__ == "__main__":
    main()
