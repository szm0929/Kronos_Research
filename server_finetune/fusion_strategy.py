"""信号融合(B): 在 Kronos 编码器表征上融合多目标 + 多模型, 增强微弱的行业轮动信号。

复用 walk_forward_bootstrap 的严谨框架(walk-forward 样本外 + T+1/涨跌停 + 5bps + block bootstrap),
只把「信号生成」从单一 Ridge-sector_rot 升级为:
  - 多目标融合: 分别预测 ret_pm / style_mom / sector_rot, 各自行业聚合+日内标准化后加权;
  - 多模型集成: Ridge + GBDT 预测取平均(降方差)。

对比若干配置的含成本年化超额 + bootstrap P(>0), 看融合是否优于单一信号基线。

用法:
  python fusion_strategy.py --repr data/repr_5min.npz \
      --merged data/ashare_5min.parquet --labels data/labels_5min.parquet --tag 5min
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["ret_pm", "style_mom", "sector_rot"]


def walk_forward_pred(repr_, Y, dates, syms, secs, target_idx, model="ridge",
                      train_min=120, retrain_every=20, alpha=10.0):
    """walk-forward 预测个股 target, 行业聚合 -> S[date,sector]。model: ridge|gbdt。"""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor

    uniq = np.array(sorted(np.unique(dates)))
    rows = []
    est = mu = sd = None
    last = -10**9
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        if est is None or (di - last) >= retrain_every:
            tr = np.isin(dates, uniq[:di])
            X, y = repr_[tr], Y[tr, target_idx]
            mu, sd = X.mean(0), X.std(0) + 1e-8
            Xs = (X - mu) / sd
            if model == "gbdt":
                est = HistGradientBoostingRegressor(max_iter=120, max_depth=3,
                                                    learning_rate=0.06, l2_regularization=1.0)
            else:
                est = Ridge(alpha=alpha)
            est.fit(Xs, y)
            last = di
        cur = dates == d
        if cur.any():
            pred = est.predict((repr_[cur] - mu) / sd)
            for s, p in zip(secs[cur], pred):
                rows.append((d, s, p))
    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


def zdaily(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


_TOPK = 2


def evaluate(S, R, B, tag):
    exc, m, _ = wfb.backtest_holding(S, R, B, top_k=_TOPK, smooth=1, min_hold=3, thresh=0.0)
    boot = wfb.block_bootstrap(exc, block=5, n=5000)
    return {"tag": tag, "ann_excess_wc": m["ann_excess_wc"], "sharpe": m["sharpe_excess"],
            "win_rate": m["win_rate"], "turnover": m["avg_turnover"], "n_days": m["n_days"],
            "boot_ann": boot["ann_excess_mean"], "boot_ci": boot["ann_excess_ci95"],
            "p_gt0": boot["p_ann_gt0"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_5min.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_5min.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_5min.parquet"))
    ap.add_argument("--with-gbdt", action="store_true", help="加 GBDT 集成(慢)")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--min-date", default=None, help="只保留 >= 该日期的行(编码器 OOS 防泄露)")
    ap.add_argument("--tag", default="5min")
    args = ap.parse_args()
    global _TOPK
    _TOPK = args.top_k

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    if args.min_date:
        md = pd.to_datetime(args.min_date).date()
        keep = dates >= md
        repr_, Y, dates, syms, secs = repr_[keep], Y[keep], dates[keep], syms[keep], secs[keep]
        print(f"min-date={md} 过滤后 {keep.sum()}/{len(keep)} 行, 日数 {len(np.unique(dates))}")
    sym2sec = dict(zip(syms, secs))
    merged = pd.read_parquet(args.merged)
    R, B = wfb.build_sector_returns(merged, sym2sec)
    print(f"R {R.shape} B {B.shape}")

    # 各目标 Ridge 信号
    Sr = {t: zdaily(walk_forward_pred(repr_, Y, dates, syms, secs, i, "ridge"))
          for i, t in enumerate(TASKS)}
    results = []
    # 基线: 单一 sector_rot ridge
    results.append(evaluate(Sr["sector_rot"], R, B, "baseline_sector_ridge"))
    # 融合1: 三目标等权
    results.append(evaluate(Sr["ret_pm"] + Sr["style_mom"] + Sr["sector_rot"], R, B, "fuse_equal3"))
    # 融合2: sector 主导加权 (0.5/0.2/0.3)
    fw = 0.2 * Sr["ret_pm"] + 0.3 * Sr["style_mom"] + 0.5 * Sr["sector_rot"]
    results.append(evaluate(fw, R, B, "fuse_weighted"))

    if args.with_gbdt:
        Sg = {t: zdaily(walk_forward_pred(repr_, Y, dates, syms, secs, i, "gbdt"))
              for i, t in enumerate(TASKS)}
        # 集成: 每目标 ridge+gbdt 平均, 再三目标等权
        ens = sum(0.5 * (Sr[t] + Sg[t]) for t in TASKS)
        results.append(evaluate(ens, R, B, "fuse_ensemble_rg"))
        results.append(evaluate(zdaily(0.5 * (Sr["sector_rot"] + Sg["sector_rot"])), R, B,
                                "sector_ridge_gbdt"))

    df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print("\n===== 信号融合对比 (top2 持有>=3天, T+1/涨跌停/5bps, 327 天样本外) =====")
    print(df[["tag", "ann_excess_wc", "sharpe", "win_rate", "turnover", "p_gt0", "boot_ci"]].to_string(index=False))
    json.dump(results, open(os.path.join(HERE, "data", f"fusion_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"\n已保存 data/fusion_{args.tag}.json")


if __name__ == "__main__":
    main()
