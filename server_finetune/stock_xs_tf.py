"""#1 股票级截面: 从零 TF walk-forward 训练, 产出个股级分数, 做截面多头(top decile 超额)+
多空(top-bottom decile, 美元中性)回测, 含换手成本/RankIC/块自助 CI。
对照当前 13 行业轮动(净夏普 1.58): 看把截面维度从 13 提到 ~376 只能否显著抬高信号。

复用 bench_tf_scratch 的 TinyTransformer/train_window/损失; 赢家配方 d64L2 + loss=both + 深度集成。

用法:
  python stock_xs_tf.py --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --seq-cache data/seqcache_bs_stock.npz \
      --seeds 0,1,2,3,4,5,6,7 --d 64 --layers 2 --loss both --retrain-every 60 \
      --max-train 200000 --cost-bps 5 --device cuda:0 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from bench_tf_scratch import (MORNING_END, MORNING_START, PRICE_VOL_COLS, TASKS, T_FIX,
                              train_window, zscore_clip)
from walk_forward_bootstrap import block_bootstrap

TRADING_DAYS_YEAR = 242


def build_seq_stock(merged, labels, t_fix=T_FIX):
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])
    SEQ, Y, DATES, SYMS, SECS = [], [], [], [], []
    n = 0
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
        DATES.append(date); SYMS.append(str(sym)); SECS.append(str(row["sector"]))
        n += 1
        if n % 50000 == 0:
            print(f"  build_seq {n}", flush=True)
    return (np.asarray(SEQ, np.float32), np.asarray(Y, np.float32),
            np.array(DATES), np.array(SYMS), np.array(SECS))


def _ann_sharpe(x):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 and sd > 0 else 0.0


def daily_xs_z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def backtest_stock(scores, rets, dates, syms, cost_bps, k=0.1):
    """scores/rets/dates/syms: 逐样本(个股·日)。多头 top-k 超额 + 多空 top-bottom(美元中性), 含换手成本。
    换手按持仓「股票代码」集合跨日变化计算(不能用行索引: 每日为不同行)。"""
    from scipy.stats import spearmanr
    df = pd.DataFrame({"score": scores, "ret": rets, "date": dates, "sym": syms})
    lo_ret, ls_ret, ics = [], [], []
    prev_long, prev_short = set(), set()
    lo_turn, ls_turn = [], []
    cost = cost_bps / 1e4
    for d, g in df.groupby("date"):
        if len(g) < 20:
            continue
        ic, _ = spearmanr(g["score"], g["ret"])
        if np.isfinite(ic):
            ics.append(ic)
        nk = max(1, int(round(len(g) * k)))
        gs = g.sort_values("score", ascending=False)
        longs = set(gs.head(nk)["sym"]); shorts = set(gs.tail(nk)["sym"])
        bench = g["ret"].mean()
        long_ret = gs.head(nk)["ret"].mean(); short_ret = gs.tail(nk)["ret"].mean()
        # 换手(单边名单变化占比)
        lt = 1 - len(longs & prev_long) / max(len(longs), 1)
        stt = 1 - len(shorts & prev_short) / max(len(shorts), 1)
        lo_turn.append(lt); ls_turn.append((lt + stt) / 2)
        # 多头超额(净): 成本按多头换手*2(买卖)
        lo_ret.append((long_ret - bench) - lt * 2 * cost)
        # 多空(净, 美元中性): 双边换手*2
        ls_ret.append((long_ret - short_ret) - (lt + stt) * 2 * cost)
        prev_long, prev_short = longs, shorts
    lo_ret = np.array(lo_ret); ls_ret = np.array(ls_ret)
    ic = np.array(ics)
    def stat(x, turn):
        bb = block_bootstrap(x)
        return {"net_sharpe": _ann_sharpe(x), "net_ann": float(x.mean() * TRADING_DAYS_YEAR),
                "ci_lo": bb["ann_excess_ci95"][0], "p_gt0": bb["p_ann_gt0"],
                "turnover": float(np.mean(turn)), "n_days": int(len(x))}
    return {
        "rank_ic": float(np.nanmean(ic)),
        "rank_ic_t": float(np.nanmean(ic) / (np.nanstd(ic, ddof=1) + 1e-9) * np.sqrt(len(ic))),
        "long_only": stat(lo_ret, lo_turn),
        "long_short": stat(ls_ret, ls_turn),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seq-cache", default="")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--retrain-every", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--max-train", type=int, default=200000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", default="both", choices=["mse", "rank", "both"])
    ap.add_argument("--rank-lambda", type=float, default=0.3)
    ap.add_argument("--train-min", type=int, default=120)
    ap.add_argument("--cost-bps", type=float, default=5.0, help="个股单边成本 bps")
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.seq_cache and os.path.exists(args.seq_cache):
        z = np.load(args.seq_cache, allow_pickle=True)
        SEQ, Y = z["SEQ"], z["Y"]
        dates = z["dates"]; syms = z["syms"].astype(str); secs = z["secs"].astype(str)
        print(f"[cache] 加载 {args.seq_cache} 样本 {len(Y)}", flush=True)
    else:
        SEQ, Y, dates, syms, secs = build_seq_stock(pd.read_parquet(args.merged),
                                                    pd.read_parquet(args.labels))
        if args.seq_cache:
            np.savez(args.seq_cache, SEQ=SEQ, Y=Y,
                     dates=np.array([str(d) for d in dates]), syms=syms, secs=secs)
            print(f"[cache] 已保存 {args.seq_cache}", flush=True)
    dates = np.array([pd.to_datetime(d).date() if not hasattr(d, "year") else d for d in dates])
    print(f"样本 {len(Y)} | 股 {len(set(syms))} | 日 {len(set(dates))} | seeds={seeds}", flush=True)

    uniq = np.array(sorted(set(dates)))
    dcode = {d: i for i, d in enumerate(uniq)}
    drow = np.array([dcode[d] for d in dates], dtype=np.int64)
    xt = torch.as_tensor(SEQ, device=device)
    yt_full = torch.as_tensor(Y, device=device)

    import time as _t
    t0 = _t.time()
    rows = []
    last = -10**9; models = None
    for di, d in enumerate(uniq):
        if di < args.train_min:
            continue
        if models is None or (di - last) >= args.retrain_every:
            tr_idx = np.where(drow < di)[0]
            if args.max_train and len(tr_idx) > args.max_train:
                tr_idx = tr_idx[-args.max_train:]
            mu = Y[tr_idx].mean(0); sd = Y[tr_idx].std(0) + 1e-8
            mu_g = torch.as_tensor(mu, device=device); sd_g = torch.as_tensor(sd, device=device)
            yt = (yt_full - mu_g) / sd_g
            models = [train_window(xt, yt, tr_idx, device, epochs=args.epochs, patience=args.patience,
                                   bs=args.bs, lr=args.lr, seed=s, d=args.d, n_heads=args.heads,
                                   n_layers=args.layers, dropout=args.dropout, init_state=None,
                                   loss_mode=args.loss, rank_lambda=args.rank_lambda, seq_len=T_FIX)
                      for s in seeds]
            last = di
            print(f"  [retrain di={di}/{len(uniq)} {d}] tr={len(tr_idx)} {_t.time()-t0:.0f}s", flush=True)
        cur = np.where(drow == di)[0]
        if len(cur) == 0:
            continue
        with torch.no_grad():
            cb = torch.as_tensor(cur, device=device)
            pv = np.mean([m(xt[cb]).cpu().numpy() for m in models], axis=0)  # (n_cur,3)
        # 个股分数 = 截面 z(p0 ret_pm) + z(p1 style_mom)
        sc = daily_xs_z(pv[:, 0]) + daily_xs_z(pv[:, 1])
        for j, idx in enumerate(cur):
            rows.append((d, syms[idx], float(sc[j]), float(Y[idx, 0])))

    sig = pd.DataFrame(rows, columns=["date", "symbol", "score", "ret_pm"])
    sig.to_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                f"stocksig_{args.tag}.parquet"))
    res = backtest_stock(sig["score"].values, sig["ret_pm"].values, sig["date"].values,
                         sig["symbol"].values, args.cost_bps, k=args.decile)
    res["tag"] = args.tag; res["cost_bps"] = args.cost_bps; res["decile"] = args.decile
    res["n_stocks"] = int(len(set(syms)))
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                    f"stockxs_{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
    print("\n===== 股票级截面结果 =====", flush=True)
    print(f"RankIC={res['rank_ic']:.4f}(t={res['rank_ic_t']:.2f})", flush=True)
    lo, ls = res["long_only"], res["long_short"]
    print(f"多头top{int(args.decile*100)}%: netSh={lo['net_sharpe']:.2f} netAnn={lo['net_ann']:+.4f} "
          f"CIlo={lo['ci_lo']:+.3f} P>0={lo['p_gt0']:.2f} turn={lo['turnover']:.2f}", flush=True)
    print(f"多空decile: netSh={ls['net_sharpe']:.2f} netAnn={ls['net_ann']:+.4f} "
          f"CIlo={ls['ci_lo']:+.3f} P>0={ls['p_gt0']:.2f} turn={ls['turnover']:.2f}", flush=True)


if __name__ == "__main__":
    main()
