"""A2: 组合对称交叉验证(CSCV)→ 回测过拟合概率(PBO, Bailey et al. 2014)。

DSR 校正"挑最好那个"的选择偏差; PBO 从另一角度量化过拟合: 把样本切成 S 个等长块,
枚举所有"一半块做 IS / 另一半做 OOS"的组合, 看「IS 选出的最优策略」在 OOS 里的相对排名。
若 IS 最优在 OOS 常常掉到中位数以下 -> 该策略选择是过拟合的。

  PBO = P( logit(IS最优的OOS相对排名) <= 0 ) = P(OOS 排名 < 中位数)

同时输出:
  - IS 最优策略的 OOS 夏普分布(均值/P(OOS夏普<0))
  - 性能衰减: OOS夏普 对 IS夏普 的 OLS 斜率(<1 即衰减, 越小越过拟合)

策略宇宙 = 我们真正搜过的"信号兑现构造"网格(构造×平滑×再平衡频率); 每个构造在相同可交易日上
产出对齐的净收益序列(跳过条件与配置无关 -> 列天然对齐), 堆成 T×N 矩阵。

用法:
  python cpcv_pbo.py --repr data/repr_market_bs.npz --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --cost-bps 1.5 --n-blocks 16 --tag market_bs_c1p5
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import combinations

import numpy as np
import pandas as pd

from analyze_ic import walk_forward_scores_fast
from harvest_ic import run_construction
from walk_forward_bootstrap import TASKS, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, float)
    if len(r) < 2 or r.std(ddof=1) < 1e-12:
        return 0.0
    return float(r.mean() / r.std(ddof=1))


def cscv_pbo(M: np.ndarray, n_blocks: int = 16):
    """M: (T, N) 策略净收益矩阵。返回 PBO 及衰减诊断。"""
    T, N = M.shape
    # 切成 n_blocks 个尽量等长的连续块
    bounds = np.array_split(np.arange(T), n_blocks)
    S = len(bounds)
    half = S // 2
    logits, is_best, oos_sh_best, is_sh_best = [], [], [], []
    oos_sh_all, is_sh_all = [], []
    combos = list(combinations(range(S), half))
    for is_sel in combos:
        is_mask = np.zeros(S, bool); is_mask[list(is_sel)] = True
        is_idx = np.concatenate([bounds[i] for i in range(S) if is_mask[i]])
        oos_idx = np.concatenate([bounds[i] for i in range(S) if not is_mask[i]])
        is_sh = np.array([sharpe(M[is_idx, j]) for j in range(N)])
        oos_sh = np.array([sharpe(M[oos_idx, j]) for j in range(N)])
        n_star = int(np.argmax(is_sh))                       # IS 最优
        # OOS 相对排名 (0,1): 越大越好
        rank = (np.sum(oos_sh <= oos_sh[n_star])) / (N + 1.0)
        rank = min(max(rank, 1.0 / (N + 1.0)), N / (N + 1.0))
        logits.append(np.log(rank / (1.0 - rank)))
        is_best.append(n_star)
        oos_sh_best.append(oos_sh[n_star]); is_sh_best.append(is_sh[n_star])
        oos_sh_all.append(oos_sh); is_sh_all.append(is_sh)
    logits = np.array(logits)
    pbo = float((logits <= 0).mean())
    # 衰减: 对所有(组合×策略)做 OOS~IS 回归
    X = np.concatenate(is_sh_all); Yv = np.concatenate(oos_sh_all)
    A = np.vstack([X, np.ones_like(X)]).T
    slope, intercept = np.linalg.lstsq(A, Yv, rcond=None)[0]
    oos_best = np.array(oos_sh_best)
    return {
        "n_blocks": S, "n_combinations": len(combos), "n_strategies": N, "T": T,
        "PBO": pbo,
        "logit_mean": float(logits.mean()), "logit_median": float(np.median(logits)),
        "oos_best_sharpe_daily_mean": float(oos_best.mean()),
        "p_oos_best_sharpe_le0": float((oos_best <= 0).mean()),
        "is_best_sharpe_daily_mean": float(np.mean(is_sh_best)),
        "perf_degradation_slope": float(slope), "perf_degradation_intercept": float(intercept),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market_bs.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--n-blocks", type=int, default=16)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--costopt", default=None,
                    help="若给定 costopt_*.json, 直接用其 configs 的 ret_series 堆策略矩阵(GP κ×aim 网格), 用于对外部信号(如从零 TF)做 PBO")
    ap.add_argument("--tag", default="market_bs_c1p5")
    args = ap.parse_args()
    one_way = args.cost_bps / 1e4

    if args.costopt:                                          # 外部信号 GP 网格的 PBO
        d = json.load(open(args.costopt))
        cfgs = d.get("configs") or d.get("constructions") or {}
        names, cols, L = [], [], None
        for name, rec in cfgs.items():
            rs = rec.get("ret_series")
            if rs is None:
                continue
            if L is None:
                L = len(rs)
            if len(rs) != L:                                  # GP 各配置在相同可交易日上对齐
                raise RuntimeError(f"ret_series 长度不一致: {name} {len(rs)} vs {L}")
            names.append(name); cols.append(np.asarray(rs, float))
        M = np.vstack(cols).T
        print(f"[costopt] 策略矩阵 M={M.shape} (T天 × N={len(names)} GP配置), src={os.path.basename(args.costopt)}")
        res = cscv_pbo(M, n_blocks=args.n_blocks)
        res["tag"] = args.tag; res["cost_bps"] = args.cost_bps
        res["strategies"] = names; res["source"] = os.path.basename(args.costopt)
        print(json.dumps({k: v for k, v in res.items() if k != "strategies"}, indent=2, ensure_ascii=False))
        print(f"\nPBO(回测过拟合概率) = {res['PBO']:.3f}  -> {'过拟合严重' if res['PBO']>0.5 else '过拟合可控'}(0.5门槛)")
        print(f"OOS最优夏普(日)均值={res['oos_best_sharpe_daily_mean']:.4f}  P(OOS夏普<0)={res['p_oos_best_sharpe_le0']:.3f}")
        print(f"性能衰减斜率(OOS~IS)={res['perf_degradation_slope']:.3f} (1=无衰减, 越小越过拟合)")
        p = os.path.join(HERE, "data", f"pbo_{args.tag}.json")
        json.dump(res, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"\n已保存 {p}")
        return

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
    S = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                 target_idx=TASKS.index(args.target),
                                 retrain_every=args.retrain_every)
    S.index = [uniq_dates[c] for c in S.index]

    # 我们真正搜过的兑现构造网格
    grid = [("long_only_topk", 1, 1), ("long_only_topk", 5, 1), ("long_only_topk", 5, 5),
            ("longshort_kk", 1, 1), ("longshort_kk", 5, 5),
            ("rank_neutral", 1, 1), ("rank_neutral", 5, 5), ("rank_neutral", 10, 10),
            ("z_neutral", 1, 1), ("z_neutral", 3, 3), ("z_neutral", 5, 5),
            ("z_neutral", 10, 10), ("z_neutral", 20, 20)]
    cols, names = [], []
    ref_dates = None
    for name, sm, rb in grid:
        net, gross, turn, du = run_construction(name, S, R, B, top_k=3, smooth=sm,
                                                 rebal_every=rb, one_way=one_way)
        if ref_dates is None:
            ref_dates = du
        if du != ref_dates:                                  # 理论上一致(跳过条件与配置无关)
            raise RuntimeError(f"日期未对齐: {name}_sm{sm}_rb{rb}")
        cols.append(net); names.append(f"{name}_sm{sm}_rb{rb}")
    M = np.vstack(cols).T                                    # (T, N)
    print(f"策略矩阵 M={M.shape} (T天 × N构造), cost={args.cost_bps}bps")

    res = cscv_pbo(M, n_blocks=args.n_blocks)
    res["tag"] = args.tag; res["target"] = args.target; res["cost_bps"] = args.cost_bps
    res["strategies"] = names
    print(json.dumps({k: v for k, v in res.items() if k != "strategies"}, indent=2, ensure_ascii=False))
    print(f"\nPBO(回测过拟合概率) = {res['PBO']:.3f}  -> {'过拟合严重' if res['PBO']>0.5 else '过拟合可控'}(0.5门槛)")
    print(f"OOS最优夏普(日)均值={res['oos_best_sharpe_daily_mean']:.4f}  P(OOS夏普<0)={res['p_oos_best_sharpe_le0']:.3f}")
    print(f"性能衰减斜率(OOS~IS)={res['perf_degradation_slope']:.3f} (1=无衰减, 越小越过拟合)")

    p = os.path.join(HERE, "data", f"pbo_{args.tag}.json")
    json.dump(res, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
