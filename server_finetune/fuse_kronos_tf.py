"""方向③: Kronos × 从零 TF 的学习式融合(替代 z 均值)。
在 (date,sector) 级别对两路信号做: kronos单独 / tf单独 / z均值 / walk-forward 学习式 stacking(Ridge) /
置信度门控(按各自滚动 RankIC 加权), 各报截面 RankIC + GP 1.5bps 净夏普 + bootstrap CI。
严格 walk-forward: stacking 元模型只用 date<d 的历史拟合。

用法:
  python fuse_kronos_tf.py --repr data/repr_market_big.npz --merged data/ashare_market_5min_big.parquet \
      --labels data/labels_market_5min_big.parquet --tf data/benchsig_market_big_tf.parquet --tag market_big
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import daily_rank_ic, summarize, walk_forward_scores_fast
from cost_aware_opt import _ann_sharpe, run_dynamic
from walk_forward_bootstrap import TASKS, block_bootstrap, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def daily_z(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def stack_walk_forward(Zk, Ztf, R, train_min=120, retrain_every=20, alpha=5.0):
    """逐日扩窗 Ridge stacking: [Zk,Ztf] -> R, 只用历史拟合, 预测当日融合分。"""
    from sklearn.linear_model import Ridge
    common = Zk.index.intersection(Ztf.index).intersection(R.index)
    cols = [c for c in Zk.columns if c in Ztf.columns and c in R.columns]
    Zk, Ztf, R = Zk.loc[common, cols], Ztf.loc[common, cols], R.loc[common, cols]
    dates = list(common)
    out = pd.DataFrame(index=common, columns=cols, dtype=float)
    model = None; last = -10**9
    # 预堆历史长表
    def rows_upto(idx):
        a = Zk.iloc[:idx].values.ravel(); b = Ztf.iloc[:idx].values.ravel()
        y = R.iloc[:idx].values.ravel()
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
        return np.column_stack([a[m], b[m]]), y[m]
    for i, d in enumerate(dates):
        if i < train_min:
            out.loc[d] = ((Zk.loc[d] + Ztf.loc[d]) / 2).values     # 暖启动前用 z 均值
            continue
        if model is None or (i - last) >= retrain_every:
            X, y = rows_upto(i)
            model = Ridge(alpha=alpha).fit(X, y); last = i
        a = Zk.loc[d].values; b = Ztf.loc[d].values
        pred = model.predict(np.column_stack([np.nan_to_num(a), np.nan_to_num(b)]))
        out.loc[d] = pred
    return daily_z(out)


def gate_by_ic(Zk, Ztf, R, win=60):
    """置信度门控: 按各自过去 win 天滚动 RankIC 动态加权(>0 才计权)。"""
    common = Zk.index.intersection(Ztf.index).intersection(R.index)
    cols = [c for c in Zk.columns if c in Ztf.columns and c in R.columns]
    Zk, Ztf, R = Zk.loc[common, cols], Ztf.loc[common, cols], R.loc[common, cols]
    ick = daily_rank_ic(Zk, R).reindex(common).fillna(0.0)
    ictf = daily_rank_ic(Ztf, R).reindex(common).fillna(0.0)
    wk = ick.rolling(win, min_periods=10).mean().clip(lower=0).shift(1).fillna(0.5)
    wtf = ictf.rolling(win, min_periods=10).mean().clip(lower=0).shift(1).fillna(0.5)
    tot = (wk + wtf).replace(0, np.nan)
    F = Zk.mul(wk / tot, axis=0).add(Ztf.mul(wtf / tot, axis=0)).fillna((Zk + Ztf) / 2)
    return daily_z(F)


def eval_sig(name, S, R, B, cost, out):
    ic = daily_rank_ic(S, R); icr = summarize(ic)
    best = None
    for k in [0.1, 0.2, 0.3, 0.5]:
        net, gross, turn, du = run_dynamic(S, R, B, cost / 1e4, "signal", k, shrink=0.0)
        b = block_bootstrap(net)
        sh = _ann_sharpe(net)
        if best is None or sh > best[1]:
            best = (f"signal_k{k}", sh, float(net.mean() * 242), b["ann_excess_ci95"][0], b["p_ann_gt0"])
    out[name] = {"rank_ic": icr["mean_ic"], "rank_ic_t": icr["t_stat"], "best_gp": best[0],
                 "net_sharpe": best[1], "net_ann": best[2], "net_ci_lo": best[3], "net_p_gt0": best[4]}
    print(f"[{name:13s}] RankIC={icr['mean_ic']:.4f}(t={icr['t_stat']:.2f}) "
          f"netSh={best[1]:+.2f} netAnn={best[2]:+.4f} CIlo={best[3]:+.3f} P>0={best[4]:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--tag", default="market_big")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    secs = z["secs"].astype(str); syms = z["syms"].astype(str)
    uniq = np.array(sorted(set(dates))); d2c = {d: i for i, d in enumerate(uniq)}
    date_codes = np.array([d2c[d] for d in dates], dtype=np.int64)
    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, dict(zip(syms, secs)))

    Sk = walk_forward_scores_fast(repr_, Y, date_codes, secs, target_idx=2, retrain_every=20)
    Sk.index = [uniq[c] for c in Sk.index]
    tf = pd.read_parquet(args.tf); tf["date"] = pd.to_datetime(tf["date"]).dt.date
    Stf = tf.pivot_table(index="date", columns="sector", values="score").sort_index()

    common = Sk.index.intersection(Stf.index)
    cols = [c for c in Sk.columns if c in Stf.columns]
    Zk, Ztf = daily_z(Sk.loc[common, cols]), daily_z(Stf.loc[common, cols])
    print(f"对齐 {len(common)} 天 × {len(cols)} 行业 | cost={args.cost_bps}bps", flush=True)

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "signals": {}}
    eval_sig("kronos_only", Zk, R, B, args.cost_bps, out["signals"])
    eval_sig("tf_only", Ztf, R, B, args.cost_bps, out["signals"])
    eval_sig("z_avg", daily_z((Zk + Ztf) / 2), R, B, args.cost_bps, out["signals"])
    eval_sig("stack_wf", stack_walk_forward(Zk, Ztf, R), R, B, args.cost_bps, out["signals"])
    eval_sig("gate_ic", gate_by_ic(Zk, Ztf, R), R, B, args.cost_bps, out["signals"])

    p = os.path.join(HERE, "data", f"fusion_kt_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
