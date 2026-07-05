"""P2 粒度消融评估: 对 5min / 1min 输入产出的从零 TF 信号, 在同一 95 标的/短窗上比较
信号质量(逐日截面 RankIC + Newey-West t)与 GP 1.5bps 可成交净夏普。短窗单 regime, 不作显著性结论。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import daily_rank_ic, summarize
from cost_aware_opt import _ann_sharpe, run_dynamic
from walk_forward_bootstrap import block_bootstrap, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def eval_one(name, sig_path, merged, labels, cost_bps, out):
    lab = pd.read_parquet(labels)
    sym2sec = dict(zip(lab["symbol"].astype(str), lab["sector"].astype(str)))
    R, B = build_sector_returns(pd.read_parquet(merged), sym2sec)
    sig = pd.read_parquet(sig_path)
    sig["date"] = pd.to_datetime(sig["date"]).dt.date
    S = sig.pivot_table(index="date", columns="sector", values="score").sort_index()
    ic = daily_rank_ic(S, R)
    icr = summarize(ic)
    best = None
    cfgs = {}
    for aim in ["signal", "mv"]:
        for k in [0.1, 0.2, 0.3, 0.5]:
            net, gross, turn, du = run_dynamic(S, R, B, cost_bps / 1e4, aim, k,
                                               shrink=0.6 if aim == "mv" else 0.0)
            b = block_bootstrap(net)
            cfgs[f"{aim}_k{k}"] = {"net_sharpe": _ann_sharpe(net),
                                   "net_ci_lo": b["ann_excess_ci95"][0], "net_p_gt0": b["p_ann_gt0"]}
            if best is None or _ann_sharpe(net) > best[1]:
                best = (f"{aim}_k{k}", _ann_sharpe(net), b["ann_excess_ci95"][0], b["p_ann_gt0"])
    out[name] = {"n_days": int(S.shape[0]), "n_sectors": int(S.shape[1]),
                 "rank_ic_mean": icr["mean_ic"], "rank_ic_t": icr["t_stat"],
                 "best_gp": best[0], "best_net_sharpe": best[1],
                 "best_net_ci_lo": best[2], "best_net_p_gt0": best[3], "configs": cfgs}
    print(f"[{name:10s}] {S.shape[0]}天×{S.shape[1]}行业 RankIC={icr['mean_ic']:.4f}(t={icr['t_stat']:.2f}) "
          f"bestGP={best[0]} netSh={best[1]:+.2f} CIlo={best[2]:+.3f} P>0={best[3]:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="用于构建行业收益的 K 线(5min, 覆盖同期)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sig-5min", required=True)
    ap.add_argument("--sig-1min", required=True)
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--tag", default="granularity")
    args = ap.parse_args()
    out = {"tag": args.tag, "cost_bps": args.cost_bps, "signals": {}}
    eval_one("5min_T22", args.sig_5min, args.merged, args.labels, args.cost_bps, out["signals"])
    eval_one("1min_T120", args.sig_1min, args.merged, args.labels, args.cost_bps, out["signals"])
    p = os.path.join(HERE, "data", f"granularity_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
