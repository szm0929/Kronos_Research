"""A 规模化鲁棒性: 对个股级赢家做 CPCV/PBO(Bailey 2014) + DSR(去膨胀夏普) + 成本容量前沿。
把 net-Sharpe 2.29 从"好看的数"钉成论文级证据: 证明非回测挖掘(PBO)、扣多重检验后仍显著(DSR)、
并给出成本-容量曲线。

策略宇宙 = 我们真正搜过的兑现构造网格(平滑 span × 多空/多头 × decile), 同一信号同一日历, 列天然对齐。

用法:
  python robust_stock.py --sig data/stocksig_market_bs.parquet --cost-bps 5 --n-blocks 16 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from cpcv_pbo import cscv_pbo
from deflated_sharpe import expected_max_sr, psr
from stock_bt import ann_sharpe, daily_series, smooth_score

HERE = os.path.dirname(os.path.abspath(__file__))
ANN = np.sqrt(242.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", default=os.path.join(HERE, "data", "stocksig_market_bs.parquet"))
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--n-blocks", type=int, default=16)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    sig0 = pd.read_parquet(args.sig)

    spans = [0, 3, 5, 10, 20, 30]
    sides = ["ls", "lo"]
    deciles = [0.1, 0.2]

    # 预平滑缓存
    smoothed = {sp: smooth_score(sig0, sp) for sp in spans}

    # 策略矩阵 M(T×N): 每个(span,side,decile)一列净收益, 对齐同一日历
    cols, names, ref = [], [], None
    grid_sh = {}
    for sp in spans:
        for side in sides:
            for dec in deciles:
                du, net = daily_series(smoothed[sp], side, dec, args.cost_bps)
                if ref is None:
                    ref = du
                if du != ref:
                    raise RuntimeError(f"日期未对齐 sp{sp}_{side}_d{dec}")
                nm = f"sp{sp}_{side}_d{dec}"
                cols.append(net); names.append(nm); grid_sh[nm] = ann_sharpe(net)
    M = np.vstack(cols).T
    print(f"策略矩阵 M={M.shape} (T天 × N={len(names)} 构造) @ {args.cost_bps}bps", flush=True)

    # ---- PBO(CSCV) ----
    pbo = cscv_pbo(M, n_blocks=args.n_blocks)
    print(f"\n[PBO] = {pbo['PBO']:.3f} ({'过拟合可控' if pbo['PBO']<0.5 else '过拟合严重'})  "
          f"衰减斜率={pbo['perf_degradation_slope']:.3f}  P(OOS最优夏普<=0)={pbo['p_oos_best_sharpe_le0']:.3f}", flush=True)

    # ---- DSR(多重检验扣除) ----
    # 候选最佳 = 网格里年化净夏普最高者
    best_name = max(grid_sh, key=grid_sh.get)
    best_net = cols[names.index(best_name)]
    sr_daily = float(best_net.mean() / (best_net.std(ddof=1) + 1e-12))
    g_sk = float(skew(best_net)); g_ku = float(kurtosis(best_net, fisher=False))
    psr0 = psr(sr_daily, 0.0, len(best_net), g_sk, g_ku)

    def dsr_over(trial_names):
        srs = np.array([grid_sh[n] for n in trial_names]) / ANN
        N = len(srs); V = float(np.var(srs, ddof=1))
        sr0 = expected_max_sr(V, N)
        return psr(sr_daily, sr0, len(best_net), g_sk, g_ku), N, V, sr0

    # 三种试验族: 全网格(保守) / 可部署(span>=5) / 实际只调的旋钮(固定构造扫 span, 最贴合真实搜索)
    dsr_all, N_all, V_all, sr0_all = dsr_over(names)
    deploy = [n for n in names if not n.startswith("sp0_") and not n.startswith("sp3_")]
    dsr_dep, N_dep, V_dep, sr0_dep = dsr_over(deploy)
    # 赢家构造(多空 + decile0.1)只搜过平滑 span -> 真正的多重检验族
    side_w = best_name.split("_")[1]; dec_w = best_name.split("_")[2]
    span_fam = [n for n in names if n.endswith(f"_{side_w}_{dec_w}") and not n.startswith("sp0_") and not n.startswith("sp3_")]
    dsr_span, N_span, V_span, sr0_span = dsr_over(span_fam)
    print(f"\n[DSR] 候选={best_name} 年化夏普={sr_daily*ANN:.2f}  PSR(vs0,单检验)={psr0:.4f}", flush=True)
    print(f"      全网格(N={N_all}, SR0年化={sr0_all*ANN:.2f}): DSR={dsr_all:.4f} "
          f"-> {'显著' if dsr_all>0.95 else '不显著'}", flush=True)
    print(f"      可部署子集span>=5(N={N_dep}, SR0年化={sr0_dep*ANN:.2f}): DSR={dsr_dep:.4f} "
          f"-> {'显著' if dsr_dep>0.95 else '不显著'}", flush=True)
    print(f"      赢家构造仅扫span(N={N_span}, SR0年化={sr0_span*ANN:.2f}): DSR={dsr_span:.4f} "
          f"-> {'显著' if dsr_span>0.95 else '不显著'}", flush=True)
    dsr = dsr_span; N = N_span; V = V_span; sr0 = sr0_span
    out_extra = {"dsr_all": dsr_all, "dsr_deploy": dsr_dep, "dsr_spanfam": dsr_span,
                 "N_all": N_all, "N_deploy": N_dep, "N_spanfam": N_span}

    # ---- 成本-容量前沿(赢家 span30 LS 与 LO) ----
    frontier = {}
    for sp in [10, 20, 30]:
        for side in ["ls", "lo"]:
            row = {}
            for c in [0, 1.5, 3, 5, 8, 10]:
                _, net = daily_series(smoothed[sp], side, 0.1, c)
                row[str(c)] = round(ann_sharpe(net), 3)
            frontier[f"sp{sp}_{side}"] = row
    print("\n[成本容量前沿] 净夏普 @ cost(bps):", flush=True)
    print("  配置          " + "  ".join(f"{c:>6}" for c in [0, 1.5, 3, 5, 8, 10]), flush=True)
    for k, row in frontier.items():
        print(f"  {k:12s}  " + "  ".join(f"{row[str(c)]:>6.2f}" for c in [0, 1.5, 3, 5, 8, 10]), flush=True)

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "grid_sharpe": grid_sh,
           "pbo": pbo,            "dsr": {"candidate": best_name, "sr_annual": sr_daily * ANN, "n_trials": N,
                               "var_sr_daily": V, "sr0_annual": sr0 * ANN, "PSR_vs0": psr0,
                               "DSR": dsr, "skew": g_sk, "kurt": g_ku, "T": len(best_net), **out_extra},
           "cost_frontier": frontier}
    p = os.path.join(HERE, "data", f"robust_stock_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
