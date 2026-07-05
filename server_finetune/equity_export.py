"""在集群侧复用 fusion_strategy 逻辑, 导出关键配置的样本外净值序列(含成本超额),
便于本地画净值曲线。只输出日期 + 各策略 cum_excess, 不传大文件。"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb
import fusion_strategy as fs

HERE = os.path.dirname(os.path.abspath(__file__))


def equity(S, R, B, top_k):
    exc, m, _ = wfb.backtest_holding(S, R, B, top_k=top_k, smooth=1, min_hold=3, thresh=0.0)
    cum = np.cumprod(1.0 + np.asarray(exc)).tolist()
    return cum, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min.parquet"))
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--tag", default="market")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))
    merged = pd.read_parquet(args.merged)
    R, B = wfb.build_sector_returns(merged, sym2sec)

    Sr = {t: fs.zdaily(fs.walk_forward_pred(repr_, Y, dates, syms, secs, i, "ridge"))
          for i, t in enumerate(fs.TASKS)}

    out = {}
    cum, m = equity(Sr["sector_rot"], R, B, args.top_k)
    out["baseline_sector_ridge"] = {"cum": cum, "ann": m["ann_excess_wc"], "sharpe": m["sharpe_excess"]}
    cum, m = equity(Sr["ret_pm"] + Sr["style_mom"] + Sr["sector_rot"], R, B, args.top_k)
    out["fuse_equal3"] = {"cum": cum, "ann": m["ann_excess_wc"], "sharpe": m["sharpe_excess"]}

    # 取与 backtest_holding 对齐的日期(去掉前 train_min 之后的样本外日期)
    uniq = np.array(sorted(np.unique(dates)))
    oos_dates = [str(d) for d in uniq[120:]]  # train_min=120
    out["dates"] = oos_dates[-len(out["fuse_equal3"]["cum"]):]

    json.dump(out, open(os.path.join(HERE, "data", f"equity_{args.tag}.json"), "w"))
    print("saved", f"data/equity_{args.tag}.json", "len", len(out["fuse_equal3"]["cum"]))


if __name__ == "__main__":
    main()
