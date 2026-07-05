"""B2: Kronos × 从零 Transformer 信号集成。

基线 #11 显示「从零小 Transformer」在同一日内任务上 RankIC(0.039)最高, 与域微调 Kronos
旗鼓相当/略胜。两者归纳偏置不同(预训练表征 probing vs 端到端监督), 误差相关性低 ->
秩集成有望抬升 IC-IR 与净夏普, 且是用已有产物的低成本增益(不再训练)。

  S_kronos : repr_etf_zs_v2 三标签 walk-forward Ridge -> 各自日内 z -> 等权和(对齐 TF 口径)
  S_tf     : benchsig_tfscratch_etf_v2.parquet(已是三标签 z 和)
  集成: rank 平均 / z 平均 / 权重扫描 w·kronos+(1-w)·tf

每种信号都用同一引擎在 ETF v2(可成交, 1.5bps)上回测 long_only_topk(可成交口径)
与 z_neutral(信号质量口径), 并报逐日截面 RankIC, 直接看集成是否优于单一来源。

用法:
  python ensemble_signal.py --repr data/repr_etf_zs_v2.npz --merged data/ashare_etf_5min_v2.parquet \
      --labels data/labels_etf_5min_v2.parquet --tf data/benchsig_tfscratch_etf_v2.parquet \
      --cost-bps 1.5 --tag etf_v2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import daily_rank_ic, summarize, walk_forward_scores_fast
from harvest_ic import _metrics, run_construction
from walk_forward_bootstrap import TASKS, block_bootstrap, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def daily_z(S: pd.DataFrame) -> pd.DataFrame:
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def daily_rank(S: pd.DataFrame) -> pd.DataFrame:
    """逐日横截面排名居中(-0.5~0.5 量级), 供 rank 集成。"""
    r = S.rank(axis=1)
    return r.sub(r.mean(1), axis=0).div(r.count(1).clip(lower=1), axis=0)


def eval_signal(name, S, R, B, cost, out):
    """对一个信号跑 long_only(可成交)+ z_neutral(信号质量)+ RankIC。"""
    one_way = cost / 1e4
    rec = {}
    for cons, sm, rb in [("long_only_topk", 5, 5), ("z_neutral", 5, 5)]:
        net, gross, turn, du = run_construction(cons, S, R, B, top_k=3, smooth=sm,
                                                 rebal_every=rb, one_way=one_way)
        b = block_bootstrap(net)
        m = _metrics(net, turn)
        rec[cons] = {"net_ann": m["ann"], "net_sharpe": m["sharpe"],
                     "net_p_gt0": b["p_ann_gt0"], "net_ci95": b["ann_excess_ci95"],
                     "avg_turnover": m["avg_turnover"]}
    ic = daily_rank_ic(S, R)
    rec["rank_ic"] = summarize(ic)
    out[name] = rec
    lo = rec["long_only_topk"]; zn = rec["z_neutral"]
    print(f"[{name:16s}] longNet={lo['net_ann']:+.4f}/Sh{lo['net_sharpe']:+.2f}/P{lo['net_p_gt0']:.2f}"
          f" | zneutNet={zn['net_ann']:+.4f}/Sh{zn['net_sharpe']:+.2f}/P{zn['net_p_gt0']:.2f}"
          f" | RankIC={rec['rank_ic']['mean_ic']:.4f} t={rec['rank_ic']['t_stat']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min_v2.parquet"))
    ap.add_argument("--tf", default=os.path.join(HERE, "data", "benchsig_tfscratch_etf_v2.parquet"))
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--tag", default="etf_v2")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))
    uniq_dates = np.array(sorted(set(dates)))
    date2code = {d: i for i, d in enumerate(uniq_dates)}
    date_codes = np.array([date2code[d] for d in dates], dtype=np.int64)

    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, sym2sec)

    # Kronos 三标签 z 和(对齐 TF 口径)
    Sk = None
    for t in TASKS:
        s = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                     target_idx=TASKS.index(t), retrain_every=args.retrain_every)
        s.index = [uniq_dates[c] for c in s.index]
        Sk = daily_z(s) if Sk is None else Sk.add(daily_z(s), fill_value=0.0)

    # 从零 TF 信号表
    tf = pd.read_parquet(args.tf)
    tf["date"] = pd.to_datetime(tf["date"]).dt.date
    Stf = tf.pivot_table(index="date", columns="sector", values="score").sort_index()

    common = Sk.index.intersection(Stf.index)
    cols = [c for c in Sk.columns if c in Stf.columns]
    Sk, Stf = Sk.loc[common, cols], Stf.loc[common, cols]
    print(f"对齐: {len(common)} 天 × {len(cols)} 行业")

    Zk, Ztf = daily_z(Sk), daily_z(Stf)
    Rk, Rtf = daily_rank(Sk), daily_rank(Stf)

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "signals": {}}
    sig = out["signals"]
    eval_signal("kronos", Zk, R, B, args.cost_bps, sig)
    eval_signal("tf_scratch", Ztf, R, B, args.cost_bps, sig)
    eval_signal("ens_zavg", (Zk + Ztf) / 2.0, R, B, args.cost_bps, sig)
    eval_signal("ens_rankavg", (Rk + Rtf) / 2.0, R, B, args.cost_bps, sig)
    for w in [0.3, 0.5, 0.7]:
        eval_signal(f"ens_w{w}", w * Zk + (1 - w) * Ztf, R, B, args.cost_bps, sig)

    # 简报: 谁的 z_neutral 净夏普/RankIC 最高
    best_ic = max(sig.items(), key=lambda kv: kv[1]["rank_ic"]["mean_ic"])
    best_net = max(sig.items(), key=lambda kv: kv[1]["z_neutral"]["net_sharpe"])
    out["best_rank_ic"] = best_ic[0]; out["best_net_sharpe"] = best_net[0]
    print(f"\n最高 RankIC: {best_ic[0]} ({best_ic[1]['rank_ic']['mean_ic']:.4f}, t={best_ic[1]['rank_ic']['t_stat']:.2f})")
    print(f"最高净夏普(z_neutral): {best_net[0]} (Sh {best_net[1]['z_neutral']['net_sharpe']:.2f})")

    p = os.path.join(HERE, "data", f"ensemble_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}")


if __name__ == "__main__":
    main()
