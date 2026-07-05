"""B 成本感知组合优化(个股级): 用 Garleanu-Pedersen 部分调仓替代 top-decile+EWMA 启发式。
线性成本+二次风险下最优是每日按固定比例 κ 朝 aim 组合收敛: w_t=(1-κ)w_{t-1}+κ·aim_t,
aim ∝ Σ⁻¹μ (mv) 或 μ (signal, Σ=I)。κ 小=省成本跟踪慢, 扫 κ 取净夏普最优。
对照个股 EWMA span30 多空启发式(net Sharpe 2.29 @5bps)。

用法:
  python cost_aware_stock.py --sig data/stocksig_market_bs.parquet --cost-bps 5 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from stock_bt import ann_sharpe
from walk_forward_bootstrap import block_bootstrap

HERE = os.path.dirname(os.path.abspath(__file__))
TRADING_DAYS_YEAR = 242


def neutralize_unit(w):
    w = w - np.nanmean(w)
    s = np.abs(w).sum()
    return w / s if s > 1e-12 else w


def run_gp(Smat, Rmat, mask, cost, aim_mode="signal", kappa=0.3, cov_win=60, shrink=0.6):
    """Smat/Rmat: (D,P) 截面 z 分数 / 个股收益(NaN=缺席); mask: (D,P) bool 当日可交易。"""
    D, P = Smat.shape
    w_prev = np.zeros(P)
    nets, grosses, turns = [], [], []
    Rfill = np.where(np.isfinite(Rmat), Rmat, 0.0)
    for i in range(D):
        ok = mask[i]
        if ok.sum() < 20:
            nets.append(0.0); grosses.append(0.0); turns.append(0.0); continue
        mu = np.where(ok, np.nan_to_num(Smat[i]), 0.0)
        if aim_mode == "signal":
            aim = neutralize_unit(np.where(ok, mu, 0.0))
        else:
            lo = max(0, i - cov_win)
            hist = Rfill[lo:i][:, ok]
            aim = np.zeros(P)
            if len(hist) >= 10:
                C = np.cov(hist, rowvar=False)
                C = (1 - shrink) * C + shrink * np.diag(np.diag(C) + 1e-6)
                try:
                    inv_mu = np.linalg.solve(C, mu[ok])
                except np.linalg.LinAlgError:
                    inv_mu = mu[ok]
            else:
                inv_mu = mu[ok]
            aim[ok] = inv_mu
            aim = neutralize_unit(aim)
        w = (1 - kappa) * w_prev + kappa * aim
        w = np.where(ok, w, 0.0)
        turn = float(np.abs(w - w_prev).sum())
        gross = float(np.sum(w * Rfill[i]))
        nets.append(gross - turn * cost); grosses.append(gross); turns.append(turn)
        w_prev = w
    return np.array(nets), np.array(grosses), np.array(turns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", default=os.path.join(HERE, "data", "stocksig_market_bs.parquet"))
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    cost = args.cost_bps / 1e4

    sig = pd.read_parquet(args.sig)
    Smat_df = sig.pivot_table(index="date", columns="symbol", values="score").sort_index()
    Rmat_df = sig.pivot_table(index="date", columns="symbol", values="ret_pm").sort_index()
    Rmat_df = Rmat_df.reindex_like(Smat_df)
    # 截面 z(仅在场股)
    Sz = Smat_df.sub(Smat_df.mean(1), axis=0).div(Smat_df.std(1).replace(0, np.nan), axis=0)
    mask = Smat_df.notna().values & Rmat_df.notna().values
    Smat = Sz.values; Rmat = Rmat_df.values
    print(f"面板 {Smat.shape} (D天 × P股) cost={args.cost_bps}bps 平均在场={mask.sum(1).mean():.0f}", flush=True)

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "configs": {}}
    best = None
    for aim_mode in ["signal", "mv"]:
        for kappa in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
            net, gross, turn = run_gp(Smat, Rmat, mask, cost, aim_mode, kappa)
            b = block_bootstrap(net)
            key = f"{aim_mode}_k{kappa}"
            rec = {"aim": aim_mode, "kappa": kappa,
                   "gross_sharpe": ann_sharpe(gross), "net_sharpe": ann_sharpe(net),
                   "net_ann": float(net.mean() * TRADING_DAYS_YEAR), "avg_turnover": float(turn.mean()),
                   "net_ci95": b["ann_excess_ci95"], "net_p_gt0": b["p_ann_gt0"]}
            out["configs"][key] = rec
            print(f"[{key:12s}] netSh={rec['net_sharpe']:+.2f} netAnn={rec['net_ann']:+.4f} "
                  f"turn={rec['avg_turnover']:.3f} CIlo={b['ann_excess_ci95'][0]:+.3f} P>0={b['p_ann_gt0']:.2f}", flush=True)
            sc = b["ann_excess_ci95"][0]
            if best is None or sc > best[1]:
                best = (key, sc)
    out["best"] = best[0]
    bb = out["configs"][best[0]]
    print(f"\n最佳(净CI下界): {best[0]} -> 净夏普 {bb['net_sharpe']:.2f}, 年化 {bb['net_ann']:+.4f}, "
          f"换手 {bb['avg_turnover']:.3f}, CI下界 {best[1]:+.3f}", flush=True)
    p = os.path.join(HERE, "data", f"costopt_stock_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
