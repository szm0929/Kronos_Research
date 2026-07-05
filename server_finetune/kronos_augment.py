"""E Kronos 生成式数据增强(最有论文价值的翻盘路): 小样本 regime 下, 用 KronosPredictor 条件
生成合成「上午序列 + 下午收益」训练样本, 增强从零 TF, 看能否提升真实测试集的个股信号。

设定(诚实的小样本实验):
  - 稀缺训练窗 = 前 train-days 交易日 × 随机 n-stocks 只(模拟数据稀缺);
  - 测试窗 = 其后 test-days 真实交易日(全真实, 不含合成);
  - 目标 = 下午收益 = 当日收盘/上午末收盘 - 1 (真实与合成同一口径, 保证公平);
  - 生成: 以每样本上午前 ctx 根为上下文, Kronos 自回归生成 上午剩余 + 下午 K 线,
    sample_count=aug-mult 次 -> 合成上午序列(前ctx真实++生成) + 合成下午收益;
  - 对照: TF 训练于 (真实) vs (真实+合成), 同一真实测试集比 RankIC / 多空净夏普。

用法:
  python kronos_augment.py --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet \
      --tokenizer <tok_dir> --predictor <pred_dir> \
      --train-days 100 --n-stocks 120 --test-days 300 --ctx 11 --aug-mult 2 --device cuda:3 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, os.path.join(REPO, "demo"))

from bench_tf_scratch import PRICE_VOL_COLS, T_FIX, set_seed, zscore_clip  # noqa: E402
from stock_bt import smooth_score  # noqa: E402
from stock_xs_tf import backtest_stock, daily_xs_z  # noqa: E402

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]
MORNING_END = "11:30"
NOON_START = "13:00"


class TF1(nn.Module):
    def __init__(self, d_in=6, d=64, heads=4, layers=2, dropout=0.1, seq_len=T_FIX):
        super().__init__()
        self.proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        l = nn.TransformerEncoderLayer(d, heads, d * 4, dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(l, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        return self.head(self.enc(self.proj(x) + self.pos).mean(1)).squeeze(-1)


def train_tf(X, y, device, seeds=(0, 1, 2, 3), epochs=30, patience=6, bs=512, lr=1e-3):
    Xg = torch.as_tensor(X, device=device); yg = torch.as_tensor(y, device=device)
    n = len(X); models = []
    for s in seeds:
        set_seed(s)
        rng = np.random.default_rng(s); perm = rng.permutation(n)
        va = perm[:max(1, int(0.15 * n))]; tr = perm[int(0.15 * n):]
        m = TF1().to(device); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.MSELoss(); best, bstate, wait = 1e9, None, 0
        for ep in range(epochs):
            m.train(); rng.shuffle(tr)
            for i in range(0, len(tr), bs):
                b = torch.as_tensor(tr[i:i + bs], device=device)
                loss = lossf(m(Xg[b]), yg[b])
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vb = torch.as_tensor(va, device=device)
                vl = lossf(m(Xg[vb]), yg[vb]).item()
            if vl < best - 1e-6:
                best, wait = vl, 0
                bstate = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        m.load_state_dict(bstate); m.eval(); models.append(m)
    return models


def predict(models, X, device, bs=4096):
    Xg = torch.as_tensor(X, device=device); outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            p = np.mean([m(Xg[i:i + bs]).cpu().numpy() for m in models], axis=0)
            outs.append(p)
    return np.concatenate(outs)


def build_day_samples(by_date, uniq, day_idx):
    """返回该日样本 dict: sym -> (morning_raw(22,6), morning_last_close, aft_close_end, aft_ts, morn_ts)."""
    date = uniq[day_idx]
    day = by_date.get(date)
    if day is None:
        return date, {}
    morn = day[day["hm"] <= MORNING_END]
    aft = day[day["hm"] > MORNING_END]
    aft_by_sym = {s: g for s, g in aft.groupby("symbol")}   # 预分组, 免逐股 O(day) 过滤
    samples = {}
    for sym, g in morn.groupby("symbol"):
        gm = g.sort_values("timestamps")
        if len(gm) < T_FIX:
            continue
        gm = gm.iloc[-T_FIX:]
        ga = aft_by_sym.get(sym)
        if ga is None or len(ga) < 2:
            continue
        ga = ga.sort_values("timestamps")
        samples[sym] = {
            "morn_raw": gm[PRICE_COLS].values.astype(np.float32),
            "morn_close": float(gm["close"].values[-1]),
            "aft_close_end": float(ga["close"].values[-1]),
            "morn_ts": pd.Series(gm["timestamps"].values),
            "aft_ts": pd.Series(ga["timestamps"].values),
        }
    return date, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--train-days", type=int, default=100)
    ap.add_argument("--n-stocks", type=int, default=120)
    ap.add_argument("--test-days", type=int, default=300)
    ap.add_argument("--start-day", type=int, default=0, help="训练窗起始交易日下标(多切片: 不同年份)")
    ap.add_argument("--stock-seed", type=int, default=0, help="训练股票子集随机种子(多切片: 不同截面)")
    ap.add_argument("--test-mode", default="all", choices=["all", "disjoint", "same", "sector"],
                    help="测试股票池: all=全市场; disjoint=训练未见股; same=仅训练股; "
                         "sector=训练/测试行业互斥(新板块迁移, 最硬)")
    ap.add_argument("--holdout-frac", type=float, default=0.3,
                    help="test-mode=sector 时, 作为 held-out(测试)行业的比例")
    ap.add_argument("--ctx", type=int, default=11, help="上午上下文根数(其余生成)")
    ap.add_argument("--aug-mult", type=int, default=4, help="每真实样本生成的独立随机路径数")
    ap.add_argument("--temps", default="0.9,1.0,1.1,1.2", help="逐路径轮换的采样温度(多样性)")
    ap.add_argument("--label", default="ret", choices=["ret", "rank"],
                    help="训练标签: ret=下午收益; rank=当日截面秩(尺度不变, 绕开生成低离散度)")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    uniq = np.array(sorted(merged["date"].unique()))
    by_date = {d: g for d, g in merged.groupby("date")}   # 预分组, 免每日全表扫描
    s0 = args.start_day
    tr_range = range(s0, s0 + args.train_days)
    te_range = range(s0 + args.train_days, min(s0 + args.train_days + args.test_days, len(uniq)))
    rng = np.random.default_rng(args.stock_seed)
    all_syms = merged["symbol"].unique()
    # 行业映射(用于 sector held-out 迁移)
    lab = pd.read_parquet(args.labels)
    sym2sec = dict(zip(lab["symbol"].astype(str), lab["sector"].astype(str)))
    train_secs, holdout_secs, cand_syms = None, None, all_syms
    if args.test_mode == "sector":
        secs = np.array(sorted({sym2sec.get(str(s)) for s in all_syms} - {None, "nan"}))
        rng.shuffle(secs)
        n_hold = max(1, int(round(len(secs) * args.holdout_frac)))
        holdout_secs = set(secs[:n_hold]); train_secs = set(secs[n_hold:])
        cand_syms = np.array([s for s in all_syms if sym2sec.get(str(s)) in train_secs])
        print(f"行业迁移: 训练行业 {len(train_secs)} / held-out 测试行业 {len(holdout_secs)} "
              f"| 候选训练股 {len(cand_syms)}", flush=True)
    keep = set(rng.choice(cand_syms, size=min(args.n_stocks, len(cand_syms)), replace=False))
    print(f"切片: start={s0}({uniq[s0]}) 训练{args.train_days}天×{len(keep)}股 seed={args.stock_seed} "
          f"| 测试{len(te_range)}天 mode={args.test_mode}", flush=True)

    # ---- 真实训练样本 ----
    Xr, yr, Dr = [], [], []
    day_cache = {}
    for di in tr_range:
        date, samples = build_day_samples(by_date, uniq, di)
        day_cache[di] = (date, {s: v for s, v in samples.items() if s in keep})
        for s, v in day_cache[di][1].items():
            Xr.append(zscore_clip(v["morn_raw"]))
            yr.append(v["aft_close_end"] / (v["morn_close"] + 1e-9) - 1.0)
            Dr.append(di)
    Xr = np.asarray(Xr, np.float32); yr = np.asarray(yr, np.float32); Dr = np.asarray(Dr)
    print(f"真实训练样本 {len(Xr)}", flush=True)

    # ---- Kronos 生成合成样本 ----
    from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402
    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    mdl = Kronos.from_pretrained(args.predictor)
    predictor = KronosPredictor(mdl, tok, device=device, max_context=512)

    ctx = args.ctx
    gen_morn = T_FIX - ctx                       # 需生成的上午根数
    temps = [float(t) for t in args.temps.split(",")]
    Xs, ys, Ds = [], [], []
    import time as _t
    t0 = _t.time()
    for di in tr_range:
        date, samples = day_cache[di]
        if not samples:
            continue
        aft_fix = int(np.median([len(v["aft_ts"]) for v in samples.values()]))
        pred_len = gen_morn + aft_fix
        df_list, xts, yts, metas = [], [], [], []
        for s, v in samples.items():
            if len(v["aft_ts"]) < aft_fix:
                continue
            df_list.append(pd.DataFrame(v["morn_raw"][:ctx], columns=PRICE_COLS))
            xts.append(v["morn_ts"].iloc[:ctx].reset_index(drop=True))
            fut_ts = pd.concat([v["morn_ts"].iloc[ctx:], v["aft_ts"].iloc[:aft_fix]], ignore_index=True)
            yts.append(fut_ts.iloc[:pred_len].reset_index(drop=True))
            metas.append((s, v["morn_raw"][:ctx]))
        if not df_list:
            continue
        # 关键: 每条路径独立随机采样(sample_count=1, 不做内部平均) + 温度轮换 -> 标签有真实离散度
        for k in range(args.aug_mult):
            T = temps[k % len(temps)]
            try:
                preds = predictor.predict_batch(df_list, xts, yts, pred_len=pred_len,
                                                T=T, top_p=0.9, sample_count=1, verbose=False)
            except Exception as e:
                print(f"  {date} 路径{k} 生成跳过: {e}", flush=True)
                continue
            for (s, ctx_raw), pdf in zip(metas, preds):
                gm = pdf[PRICE_COLS].values.astype(np.float32)   # (pred_len,6) 单条随机路径
                if len(gm) < gen_morn + 1:
                    continue
                syn_morn = np.concatenate([ctx_raw, gm[:gen_morn]], axis=0)[-T_FIX:]
                morn_close = float(gm[gen_morn - 1, 3]) if gen_morn > 0 else float(ctx_raw[-1, 3])
                aft_close_end = float(gm[-1, 3])
                Xs.append(zscore_clip(syn_morn))
                ys.append(aft_close_end / (morn_close + 1e-9) - 1.0)
                Ds.append(di)
        if di % 20 == 0:
            print(f"  gen {di}/{args.train_days} date={date} 累计合成 {len(Xs)} {_t.time()-t0:.0f}s", flush=True)
    Xs = np.asarray(Xs, np.float32) if Xs else np.zeros((0, T_FIX, 6), np.float32)
    ys = np.asarray(ys, np.float32) if len(ys) else np.zeros((0,), np.float32)
    Ds = np.asarray(Ds) if len(Ds) else np.zeros((0,), int)
    print(f"合成训练样本 {len(Xs)} | 收益std 真实={yr.std():.4f} 合成={ys.std() if len(ys) else 0:.4f}", flush=True)

    # 秩标签: 逐日截面 rank(尺度不变) -> 绕开 Kronos 生成收益低离散度的瓶颈
    def to_rank(y, days):
        if len(y) == 0:
            return y
        s = pd.Series(y)
        return (s.groupby(pd.Series(days)).rank(pct=True) - 0.5).values.astype(np.float32)

    # ---- 测试真实样本(可选新股迁移: disjoint 只测训练未见股) ----
    Xte, yte, te_sym, te_date = [], [], [], []
    for di in te_range:
        date, samples = build_day_samples(by_date, uniq, di)
        for s, v in samples.items():
            if args.test_mode == "disjoint" and s in keep:
                continue
            if args.test_mode == "same" and s not in keep:
                continue
            if args.test_mode == "sector" and sym2sec.get(str(s)) not in holdout_secs:
                continue
            Xte.append(zscore_clip(v["morn_raw"]))
            yte.append(v["aft_close_end"] / (v["morn_close"] + 1e-9) - 1.0)
            te_sym.append(s); te_date.append(date)
    Xte = np.asarray(Xte, np.float32); yte = np.asarray(yte, np.float32)
    n_test_days = len(set(te_date))
    print(f"真实测试样本 {len(Xte)} | 测试交易日 {n_test_days} | 测试股 {len(set(te_sym))}", flush=True)

    def eval_set(Xtr, ytr, name):
        mu, sd = ytr.mean(), ytr.std() + 1e-8
        models = train_tf(Xtr, (ytr - mu) / sd, device)
        pred = predict(models, Xte, device)
        df = pd.DataFrame({"date": te_date, "symbol": te_sym, "pred": pred, "ret_pm": yte})
        df["score"] = df.groupby("date")["pred"].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))
        sm = smooth_score(df[["date", "symbol", "score", "ret_pm"]], 30)
        r = backtest_stock(sm["score"].values, sm["ret_pm"].values, sm["date"].values,
                           sm["symbol"].values, 5.0, k=0.1)
        ls = r["long_short"]
        print(f"[{name}] n_train={len(Xtr)} RankIC={r['rank_ic']:.4f}(t={r['rank_ic_t']:.1f}) "
              f"LS netSh={ls['net_sharpe']:+.2f} ann={ls['net_ann']:+.3f} CIlo={ls['ci_lo']:+.3f} "
              f"P>0={ls['p_gt0']:.2f}", flush=True)
        return r

    # 一次生成, 两种标签(收益 vs 秩)各做 real vs real+synth 的 A/B
    out = {"tag": args.tag, "n_real": int(len(Xr)), "n_synth": int(len(Xs)),
           "n_test": int(len(Xte)), "n_test_days": n_test_days,
           "train_days": args.train_days, "n_stocks": len(keep),
           "start_day": args.start_day, "start_date": str(uniq[s0]),
           "stock_seed": args.stock_seed, "test_mode": args.test_mode, "test_days": args.test_days,
           "n_train_sec": len(train_secs) if train_secs else None,
           "n_holdout_sec": len(holdout_secs) if holdout_secs else None,
           "synth_ret_std": float(ys.std()) if len(ys) else 0.0, "real_ret_std": float(yr.std()),
           "results": {}}
    rngc = np.random.default_rng(123)
    for mode in ["ret", "rank"]:
        ytr = to_rank(yr, Dr) if mode == "rank" else yr
        yts = (to_rank(ys, Ds) if mode == "rank" else ys) if len(ys) else ys
        print(f"\n===== E 生成增强 A/B [label={mode}] =====", flush=True)
        res = {"real_only": eval_set(Xr, ytr, f"{mode}:real_only")}
        if len(Xs):
            Xaug = np.concatenate([Xr, Xs])
            res["real_plus_synth"] = eval_set(Xaug, np.concatenate([ytr, yts]), f"{mode}:real+synth")
            # 对照1: 打乱合成标签(逐日内) -> 检验 Kronos 生成的 x->y 映射是否携带信息
            ys_shuf = pd.Series(yts).groupby(pd.Series(Ds)).transform(
                lambda v: rngc.permutation(v.values)).values
            res["real_plus_synth_shuffled"] = eval_set(Xaug, np.concatenate([ytr, ys_shuf]),
                                                       f"{mode}:real+synth_SHUF")
            # 对照2: 真实序列加噪(标签不变) -> 通用增强基线(非 Kronos)
            reps = max(1, len(Xs) // max(1, len(Xr)))
            Xn = np.repeat(Xr, reps, axis=0).astype(np.float32)
            Xn = Xn + rngc.normal(0, 0.1, Xn.shape).astype(np.float32)
            yn = np.repeat(ytr, reps)
            res["real_plus_noise"] = eval_set(np.concatenate([Xr, Xn]),
                                              np.concatenate([ytr, yn]), f"{mode}:real+noise")
        out["results"][mode] = res
    p = os.path.join(HERE, "data", f"kronos_augment_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
