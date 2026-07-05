"""#2 端到端可微交易层: TF 出个股 alpha -> 可微聚合到行业 -> 日频 z-中性组合权重 ->
净收益 = 组合收益 - 成本×换手 -> 直接以(负)净夏普为损失反传。对照两段式"预测+GP"(净夏普 1.58)。
用连续日块(block)分批训练, 图仅跨一个 block(H800 显存内可载); 块间换手用 detach 的上一权重。

用法:
  python e2e_trade_tf.py --seq-cache data/seqcache_bs_stock.npz --seeds 0,1,2,3 \
      --retrain-every 120 --block-days 60 --cost-bps 5 --device cuda:1 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from bench_tf_scratch import TinyTransformer, set_seed, T_FIX
from walk_forward_bootstrap import block_bootstrap

TRADING_DAYS_YEAR = 242


def _ann_sharpe(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 and sd > 0 else 0.0


def day_weights(alpha, sec_idx, n_sec):
    """alpha:(n_stocks,) 个股分数; 聚合到行业均值 -> z-中性 -> sum|w|=1。返回 (n_sec,) 权重。"""
    s = torch.zeros(n_sec, device=alpha.device)
    cnt = torch.zeros(n_sec, device=alpha.device)
    s = s.index_add(0, sec_idx, alpha)
    cnt = cnt.index_add(0, sec_idx, torch.ones_like(alpha))
    sec_score = s / cnt.clamp(min=1)
    valid = cnt > 0
    m = sec_score[valid].mean()
    sd = sec_score[valid].std() + 1e-6
    w = torch.where(valid, (sec_score - m) / sd, torch.zeros_like(sec_score))
    w = w / (w.abs().sum() + 1e-6)
    return w


def sector_realized(rets, sec_idx, n_sec):
    r = torch.zeros(n_sec); c = torch.zeros(n_sec)
    r = r.index_add(0, sec_idx, rets); c = c.index_add(0, sec_idx, torch.ones_like(rets))
    return (r / c.clamp(min=1)), (c > 0)


def train_e2e(xt, day_samples, day_secidx, day_ret_sec, tr_days, device, n_sec, cost,
              seed, d, heads, layers, dropout, lr, epochs, block_days, patience):
    set_seed(seed)
    model = TinyTransformer(d=d, n_heads=heads, n_layers=layers, dropout=dropout, n_out=1,
                            seq_len=T_FIX).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr_days)
    va_cut = max(1, int(0.15 * n))
    va_days = tr_days[-va_cut:]; fit_days = tr_days[:-va_cut]
    best, best_state, wait = -1e9, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        starts = list(range(0, len(fit_days) - 2, block_days))
        rng.shuffle(starts)
        for st in starts:
            blk = fit_days[st:st + block_days]
            if len(blk) < 5:
                continue
            nets = []; prev_w = None
            for di in blk:
                idx = day_samples[di]
                if len(idx) < 20:
                    continue
                a = model(xt[idx]).squeeze(-1)
                w = day_weights(a, day_secidx[di].to(device), n_sec)
                rsec = day_ret_sec[di].to(device)
                gross = (w * rsec).sum()
                turn = (w - prev_w).abs().sum() if prev_w is not None else w.abs().sum()
                nets.append(gross - cost * turn)
                prev_w = w.detach()
            if len(nets) < 5:
                continue
            net = torch.stack(nets)
            sharpe = net.mean() / (net.std() + 1e-6)
            loss = -sharpe
            opt.zero_grad(); loss.backward(); opt.step()
        # val sharpe (no grad)
        model.eval()
        with torch.no_grad():
            vs = eval_days(model, xt, day_samples, day_secidx, day_ret_sec, va_days, device, n_sec, cost)
        if vs > best + 1e-4:
            best, wait = vs, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def eval_days(model, xt, day_samples, day_secidx, day_ret_sec, days, device, n_sec, cost,
              return_series=False):
    nets = []; prev_w = None
    for di in days:
        idx = day_samples[di]
        if len(idx) < 20:
            continue
        a = model(xt[idx]).squeeze(-1)
        w = day_weights(a, day_secidx[di].to(device), n_sec)
        rsec = day_ret_sec[di].to(device)
        gross = (w * rsec).sum()
        turn = (w - prev_w).abs().sum() if prev_w is not None else w.abs().sum()
        nets.append(float((gross - cost * turn).cpu())); prev_w = w
    if not nets:
        return (0.0, []) if return_series else 0.0
    s = _ann_sharpe(nets)
    return (s, nets) if return_series else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-cache", required=True)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--retrain-every", type=int, default=120)
    ap.add_argument("--block-days", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--train-min", type=int, default=250)
    ap.add_argument("--max-days", type=int, default=500, help="每窗口最多用最近 N 个 IS 交易日")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]
    cost = args.cost_bps / 1e4

    z = np.load(args.seq_cache, allow_pickle=True)
    SEQ, Y = z["SEQ"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    secs = z["secs"].astype(str)
    uniq = np.array(sorted(set(dates)))
    sec_names = np.array(sorted(set(secs))); n_sec = len(sec_names)
    sec2i = {s: i for i, s in enumerate(sec_names)}
    sec_id = np.array([sec2i[s] for s in secs], dtype=np.int64)
    dcode = {d: i for i, d in enumerate(uniq)}
    drow = np.array([dcode[d] for d in dates], dtype=np.int64)
    ret = Y[:, 0].astype(np.float32)   # ret_pm
    print(f"样本 {len(Y)} | 股 {len(set(z['syms']))} | 日 {len(uniq)} | 行业 {n_sec} | seeds={seeds}", flush=True)

    xt = torch.as_tensor(SEQ, device=device)
    day_samples, day_secidx, day_ret_sec = {}, {}, {}
    for di in range(len(uniq)):
        idx = np.where(drow == di)[0]
        day_samples[di] = torch.as_tensor(idx, device=device)
        si = torch.as_tensor(sec_id[idx])
        day_secidx[di] = si
        rr, _ = sector_realized(torch.as_tensor(ret[idx]), si, n_sec)
        day_ret_sec[di] = rr

    import time as _t
    t0 = _t.time()
    all_days = list(range(len(uniq)))
    oos_series = {}; last = -10**9; models = None
    for di in all_days:
        if di < args.train_min:
            continue
        if models is None or (di - last) >= args.retrain_every:
            tr_days = [d for d in range(di) if len(day_samples[d]) >= 20]
            if args.max_days and len(tr_days) > args.max_days:
                tr_days = tr_days[-args.max_days:]
            models = [train_e2e(xt, day_samples, day_secidx, day_ret_sec, tr_days, device, n_sec,
                                cost, s, args.d, args.heads, args.layers, args.dropout, args.lr,
                                args.epochs, args.block_days, args.patience) for s in seeds]
            last = di
            print(f"  [retrain di={di}/{len(uniq)}] tr_days={len(tr_days)} {_t.time()-t0:.0f}s", flush=True)
        # OOS 当日净收益(种子平均权重)
        idx = day_samples[di]
        if len(idx) < 20:
            continue
        with torch.no_grad():
            ws = []
            for m in models:
                a = m(xt[idx]).squeeze(-1)
                ws.append(day_weights(a, day_secidx[di].to(device), n_sec))
            w = torch.stack(ws).mean(0)
            rsec = day_ret_sec[di].to(device)
            oos_series[di] = (w, rsec)

    # 串接 OOS 净收益(按日, 换手用前一交易日权重)
    days_sorted = sorted(oos_series.keys())
    nets = []; prev_w = None
    for di in days_sorted:
        w, rsec = oos_series[di]
        gross = float((w * rsec).sum().cpu())
        turn = float((w - prev_w).abs().sum().cpu()) if prev_w is not None else float(w.abs().sum().cpu())
        nets.append(gross - cost * turn); prev_w = w
    nets = np.array(nets)
    bb = block_bootstrap(nets)
    res = {"tag": args.tag, "cost_bps": args.cost_bps, "n_days": int(len(nets)),
           "net_sharpe": _ann_sharpe(nets), "net_ann": float(nets.mean() * TRADING_DAYS_YEAR),
           "ci_lo": bb["ann_excess_ci95"][0], "ci_hi": bb["ann_excess_ci95"][1], "p_gt0": bb["p_ann_gt0"]}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                    f"e2e_{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
    print("\n===== 端到端可微交易层 =====", flush=True)
    print(f"净夏普={res['net_sharpe']:.2f} 净年化={res['net_ann']:+.4f} "
          f"CI=[{res['ci_lo']:+.3f},{res['ci_hi']:+.3f}] P>0={res['p_gt0']:.2f} | {res['n_days']}天", flush=True)


if __name__ == "__main__":
    main()
