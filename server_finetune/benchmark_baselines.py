"""基线对标台:在完全相同的「上午 OHLCVA -> 下午行业轮动」任务上横比多种方法,
统一报告 论文同款指标 —— IC / RankIC(预测质量,行业截面日度均值) + AER/IR(可成交) + bootstrap P/CI。

对应 Kronos 论文 Figure 4(b 收益预测 IC/RankIC)+(e 投资模拟 AER/IR)与四大 baseline 范式:
  - 朴素        : naive_ar(上午动量延续, 无训练)
  - 非预训练线性: linear_seq(上午序列展平 Ridge, DLinear 代理)
  - 非预训练树  : lgbm_feat(手工因子 LightGBM, 立项书点名)
  - 通用/域内 Kronos: 任意 repr npz(现成 base zero-shot / large zero-shot / 域微调) -> 三标签等权融合
  - 外部信号    : --extra-signals(从零 Transformer / 生成式 rollout 等 GPU 方法产出的 [date,sector,score] 表)

所有学习型方法统一: walk-forward(train_min=120, retrain_every=20)+ 三标签等权融合, 同口径回测。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import walk_forward_bootstrap as wfb  # noqa: E402

TASKS = ["ret_pm", "style_mom", "sector_rot"]
MORNING_START, MORNING_END = "09:30", "11:30"
PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
T_FIX = 22
TRAIN_MIN, RETRAIN = 120, 20


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


# --------------------------- 样本构造(原始上午序列 + 手工因子) ---------------------------
def build_samples(merged, labels):
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])
    SEQZ, FEAT, Y, DATES, SYMS, SECS = [], [], [], [], [], []
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < T_FIX:
            continue
        m = m.iloc[-T_FIX:]
        raw = m[PRICE_VOL_COLS].values.astype(np.float64)
        SEQZ.append(zscore_clip(raw.astype(np.float32)).reshape(-1))
        FEAT.append(handcraft(raw))
        row = lab.loc[(sym, date)]
        Y.append([float(row[t]) for t in TASKS])
        DATES.append(date); SYMS.append(sym); SECS.append(str(row["sector"]))
    return (np.asarray(SEQZ, np.float32), np.asarray(FEAT, np.float32), np.asarray(Y, np.float32),
            np.array(DATES), np.array(SYMS), np.array(SECS))


def handcraft(raw):
    """从原始上午 OHLCVA 提取手工因子(立项书所述特征工程)。"""
    o, h, l, c, v, a = raw.T
    r = np.diff(np.log(c + 1e-9))  # 5min 对数收益
    rng = (h - l) / (c + 1e-9)
    pos = (c - l) / (h - l + 1e-9)  # 收盘在区间位置
    n = len(c)
    tt = np.arange(n)
    vol_trend = np.corrcoef(tt, v)[0, 1] if v.std() > 0 else 0.0
    feats = [
        c[-1] / o[0] - 1.0,                      # 上午总收益
        np.mean(r), np.std(r) + 1e-9,            # 收益均值/波动
        (np.mean((r - r.mean())**3) / (np.std(r)**3 + 1e-9)) if n > 2 else 0.0,  # 偏度
        np.mean(rng), np.max(rng),               # 区间幅度
        np.mean(pos), pos[-1],                   # 收盘位置
        c[-1] / c[-7] - 1.0 if n >= 7 else 0.0,  # 末30min动量
        np.corrcoef(r[:-1], r[1:])[0, 1] if n > 3 and r[:-1].std() > 0 else 0.0,  # AR(1)
        vol_trend,                               # 量能趋势
        np.log(a.sum() + 1.0),                   # 成交额(对数)
    ]
    return np.array(feats, np.float32)


# --------------------------- walk-forward 单目标预测(任意特征矩阵) ---------------------------
def wf_target(X, y, dates, secs, model="ridge"):
    from sklearn.linear_model import Ridge
    uniq = np.array(sorted(np.unique(dates)))
    rows = []
    est = mu = sd = None
    last = -10**9
    for di, d in enumerate(uniq):
        if di < TRAIN_MIN:
            continue
        if est is None or (di - last) >= RETRAIN:
            tr = np.isin(dates, uniq[:di])
            Xtr, ytr = X[tr], y[tr]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            Xs = (Xtr - mu) / sd
            if model == "lgbm":
                import lightgbm as lgb
                est = lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                                        reg_lambda=1.0, n_jobs=4, verbose=-1)
                est.fit(Xs, ytr)
            else:
                est = Ridge(alpha=10.0).fit(Xs, ytr)
            last = di
        cur = dates == d
        if cur.any():
            pred = est.predict((X[cur] - mu) / sd)
            for s, p in zip(secs[cur], pred):
                rows.append((d, s, float(p)))
    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


def zdaily(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def fuse3(X, Y, dates, secs, model):
    """三标签等权融合(与主流水线一致)。"""
    return sum(zdaily(wf_target(X, Y[:, i], dates, secs, model)) for i in range(3))


def naive_ar(FEAT, dates, secs):
    """上午动量延续: 用手工因子的第 0 维(上午总收益)直接当分数, 无训练。"""
    df = pd.DataFrame({"date": dates, "sector": secs, "score": FEAT[:, 0]})
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


# --------------------------- 评估: IC/RankIC + 回测 + bootstrap ---------------------------
def daily_ic(S, R):
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    ics, rics = [], []
    for d in common:
        s, r = S.loc[d, cols], R.loc[d, cols]
        ok = s.notna() & r.notna()
        if ok.sum() < 3:
            continue
        ics.append(s[ok].corr(r[ok], method="pearson"))
        rics.append(s[ok].corr(r[ok], method="spearman"))
    return float(np.nanmean(ics)), float(np.nanmean(rics))


def evaluate(S, R, B, tag, top_k, min_hold):
    ic, ric = daily_ic(S, R)
    exc, m, _ = wfb.backtest_holding(S, R, B, top_k=top_k, smooth=1, min_hold=min_hold, thresh=0.0)
    boot = wfb.block_bootstrap(exc, block=5, n=5000)
    return {"tag": tag, "ic": ic, "rank_ic": ric,
            "aer": m["ann_excess_wc"], "ir": m["sharpe_excess"], "win_rate": m["win_rate"],
            "turnover": m["avg_turnover"], "n_days": m["n_days"],
            "p_gt0": boot["p_ann_gt0"], "boot_ci": boot["ann_excess_ci95"]}


def repr_fuse_signal(npz_path, secs_ref=None):
    z = np.load(npz_path, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    secs = z["secs"].astype(str)
    return fuse3(repr_, Y, dates, secs, "ridge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--repr-ft", help="域微调 Kronos 编码器 repr npz(我们的最佳)")
    ap.add_argument("--repr-small", help="现成 Kronos-small(24.7M) zero-shot repr npz")
    ap.add_argument("--repr-base", help="现成 Kronos-base(102.3M) zero-shot repr npz")
    ap.add_argument("--repr-large", help="Kronos-large zero-shot repr npz")
    ap.add_argument("--extra-signals", default="", help="tag:path,tag:path, 每个 path 为 [date,sector,score] parquet")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--tag", default="etf_v2")
    args = ap.parse_args()

    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels)
    SEQZ, FEAT, Y, dates, syms, secs = build_samples(merged, labels)
    sym2sec = dict(zip(syms, secs))
    R, B = wfb.build_sector_returns(merged, sym2sec)
    print(f"样本 {len(Y)} | 行业 {len(set(secs))} | R {R.shape}")

    results = []
    # 1) 朴素动量延续
    results.append(evaluate(naive_ar(FEAT, dates, secs), R, B, "naive_ar_morning", args.top_k, args.min_hold))
    # 2) 非预训练线性(DLinear 代理): 上午序列展平 Ridge
    results.append(evaluate(fuse3(SEQZ, Y, dates, secs, "ridge"), R, B, "linear_seq_ridge", args.top_k, args.min_hold))
    # 3) 非预训练树: 手工因子 LightGBM
    results.append(evaluate(fuse3(FEAT, Y, dates, secs, "lgbm"), R, B, "lgbm_handcraft", args.top_k, args.min_hold))
    # 4) Kronos 各档(三标签等权融合; small/base 同 Tokenizer-base -> 纯 scaling 对照)
    if args.repr_small:
        results.append(evaluate(repr_fuse_signal(args.repr_small), R, B, "kronos_small24M_zeroshot", args.top_k, args.min_hold))
    if args.repr_base:
        results.append(evaluate(repr_fuse_signal(args.repr_base), R, B, "kronos_base102M_zeroshot", args.top_k, args.min_hold))
    if args.repr_large:
        results.append(evaluate(repr_fuse_signal(args.repr_large), R, B, "kronos_large_zeroshot", args.top_k, args.min_hold))
    if args.repr_ft:
        results.append(evaluate(repr_fuse_signal(args.repr_ft), R, B, "kronos_finetuned_OURS", args.top_k, args.min_hold))
    # 5) 外部 GPU 方法信号
    if args.extra_signals:
        for item in args.extra_signals.split(","):
            tag, path = item.split(":", 1)
            sig = pd.read_parquet(path)
            S = sig.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()
            S.index = [pd.to_datetime(d).date() for d in S.index]
            results.append(evaluate(S, R, B, tag, args.top_k, args.min_hold))

    df = pd.DataFrame(results)
    pd.set_option("display.width", 220)
    print("\n===== 基线对标(IC/RankIC=预测质量, AER/IR=可成交; top%d 持有>=%d天, T+1/涨跌停/5bps) =====" % (args.top_k, args.min_hold))
    print(df[["tag", "ic", "rank_ic", "aer", "ir", "win_rate", "turnover", "p_gt0", "boot_ci"]].to_string(index=False))
    out = os.path.join(HERE, "data", f"benchmark_{args.tag}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
