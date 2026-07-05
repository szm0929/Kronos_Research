"""对 LLM 演化因子做多重检验/过拟合复核: 演化最优的 2.23 是真信号还是 30 轮搜索挑出来的?
  1. Deflated Sharpe Ratio (DSR, Bailey & Lopez de Prado): 按试验次数 N + 试验夏普方差扣减「期望最大夏普」;
  2. PBO (CSCV 组合对称交叉验证): IS 选最优的策略在 OOS 是否掉到中位数以下;
  3. 逐年 walk-forward: 演化最优 vs 基线 tf 的年度净夏普是否稳定。
全部用固定口径 EWMA span=30 @5bps 多空, 保证跨策略可比。

用法:
  python dsr_pbo_factor.py --feats data/factor_feats_bs.parquet \
      --evolve data/llm_factor_evolve_bs.json --span 30 --cost-bps 5 --tag bs
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from stock_bt import daily_series, smooth_score
from llm_factor_evolve import eval_expr

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA = 0.5772156649015329  # Euler-Mascheroni
TDY = 242


def per_period_sr(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12)) if len(x) > 1 and sd > 0 else 0.0


def deflated_sharpe(best_ret, all_sr, n_trials):
    """DSR: best 策略的 per-period 夏普, 相对 N 次试验下的期望最大夏普 SR0 的显著性(含偏度/峰度校正)。"""
    T = len(best_ret)
    sr = per_period_sr(best_ret)
    var_sr = np.var(all_sr, ddof=1) if len(all_sr) > 1 else 0.0
    sd_sr = np.sqrt(var_sr)
    N = max(n_trials, 2)
    # 期望最大夏普 (期望值近似)
    e_max = sd_sr * ((1 - GAMMA) * norm.ppf(1 - 1.0 / N) + GAMMA * norm.ppf(1 - 1.0 / (N * np.e)))
    s = pd.Series(best_ret)
    skew = float(s.skew()); kurt = float(s.kurt()) + 3.0  # pandas kurt=超额, 转普通峰度
    denom = np.sqrt(max(1e-9, 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2))
    dsr = norm.cdf((sr - e_max) * np.sqrt(T - 1) / denom)
    return {"sr_per_period": sr, "sr_ann": sr * np.sqrt(TDY), "sr0_expected_max": float(e_max),
            "sr0_ann": float(e_max * np.sqrt(TDY)), "n_trials": int(N), "skew": skew, "kurt": kurt,
            "DSR": float(dsr)}


def pbo_cscv(M, s_blocks=16, max_combos=6000):
    """M: (T, K) 各策略逐日收益。返回 PBO = P(IS 最优策略 OOS 相对秩 < 0.5)。"""
    T, K = M.shape
    idx = np.array_split(np.arange(T), s_blocks)
    blocks = [b for b in idx if len(b) > 0]
    S = len(blocks)
    combos = list(itertools.combinations(range(S), S // 2))
    if len(combos) > max_combos:
        rng = np.random.default_rng(0)
        combos = [combos[i] for i in rng.choice(len(combos), max_combos, replace=False)]
    lambdas = []
    n_overfit = 0
    for cis in combos:
        cis = set(cis)
        is_rows = np.concatenate([blocks[i] for i in range(S) if i in cis])
        oos_rows = np.concatenate([blocks[i] for i in range(S) if i not in cis])
        is_sr = np.array([per_period_sr(M[is_rows, k]) for k in range(K)])
        oos_sr = np.array([per_period_sr(M[oos_rows, k]) for k in range(K)])
        n_star = int(np.argmax(is_sr))
        # OOS 相对秩(该策略在所有策略里的分位, 1=最好)
        r = (oos_sr < oos_sr[n_star]).sum() / (K - 1) if K > 1 else 0.5
        r = min(max(r, 1.0 / (K + 1)), 1 - 1.0 / (K + 1))
        lam = np.log(r / (1 - r))
        lambdas.append(lam)
        if r <= 0.5:
            n_overfit += 1
    lambdas = np.asarray(lambdas)
    return {"PBO": float(n_overfit / len(combos)), "n_combos": len(combos),
            "lambda_mean": float(lambdas.mean()), "lambda_median": float(np.median(lambdas)),
            "s_blocks": S}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--evolve", required=True)
    ap.add_argument("--span", type=int, default=30)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="bs")
    args = ap.parse_args()

    F = pd.read_parquet(args.feats)
    cols = {c: F[c].values.astype(float) for c in F.columns
            if c not in ("symbol", "date", "ret_pm", "sector")}
    ev = json.load(open(args.evolve))
    exprs = ["csz_tf"] + [c["expr"] for c in ev["candidates"] if "error" not in c["res"]]
    # 去重(保序)
    seen = set(); uexprs = []
    for e in exprs:
        if e not in seen:
            seen.add(e); uexprs.append(e)
    print(f"策略数(去重后) K={len(uexprs)} | 交易日 {F['date'].nunique()}", flush=True)

    # 逐策略产出对齐的逐日净收益(固定 span/cost)
    series = {}; dates_ref = None
    for e in uexprs:
        try:
            score = eval_expr(e, cols)
        except Exception as ex:
            print(f"  跳过 {e[:40]}: {ex}", flush=True); continue
        sig = pd.DataFrame({"date": F["date"].values, "symbol": F["symbol"].values,
                            "score": score, "ret_pm": F["ret_pm"].values})
        sig = smooth_score(sig, args.span)
        du, net = daily_series(sig, "ls", args.decile, args.cost_bps)
        series[e] = pd.Series(net, index=pd.to_datetime(du))
        if dates_ref is None:
            dates_ref = series[e].index
    # 对齐成矩阵
    df = pd.DataFrame(series).dropna()
    dates_all = df.index
    exprs_ok = list(df.columns)
    M = df.values  # (T, K)
    all_sr = np.array([per_period_sr(M[:, k]) for k in range(M.shape[1])])
    ann_sr = all_sr * np.sqrt(TDY)

    # 选出全样本最优(演化赢家)
    best_k = int(np.argmax(all_sr))
    best_expr = exprs_ok[best_k]
    base_k = exprs_ok.index("csz_tf") if "csz_tf" in exprs_ok else 0

    dsr = deflated_sharpe(M[:, best_k], all_sr, n_trials=len(exprs_ok))
    pbo = pbo_cscv(M, s_blocks=16)

    # 逐年 walk-forward
    yr = pd.DatetimeIndex(dates_all).year
    per_year = []
    for y in sorted(set(yr)):
        mask = yr == y
        if mask.sum() < 20:
            continue
        b = M[mask, best_k]; t = M[mask, base_k]
        per_year.append({"year": int(y), "n_days": int(mask.sum()),
                         "evolved_sharpe": round(per_period_sr(b) * np.sqrt(TDY), 3),
                         "baseline_sharpe": round(per_period_sr(t) * np.sqrt(TDY), 3)})

    win_years = sum(1 for r in per_year if r["evolved_sharpe"] > r["baseline_sharpe"])
    out = {"tag": args.tag, "span": args.span, "cost_bps": args.cost_bps, "K_strategies": len(exprs_ok),
           "best_expr": best_expr, "best_sharpe_ann": round(ann_sr[best_k], 3),
           "baseline_sharpe_ann": round(ann_sr[base_k], 3),
           "DSR": dsr, "PBO": pbo,
           "per_year": per_year, "evolved_beats_baseline_years": f"{win_years}/{len(per_year)}"}
    json.dump(out, open(os.path.join(HERE, "data", f"dsr_pbo_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)

    print("\n===== DSR / PBO 复核 =====", flush=True)
    print(f"策略池 K={len(exprs_ok)} | 最优年化夏普 {ann_sr[best_k]:.2f} | 基线 tf {ann_sr[base_k]:.2f}", flush=True)
    print(f"[DSR] per-period SR={dsr['sr_per_period']:.4f} 期望最大(null) SR0={dsr['sr0_expected_max']:.4f} "
          f"-> DSR={dsr['DSR']:.4f} (>0.95 视为经多重检验后仍显著)", flush=True)
    print(f"[PBO] {pbo['PBO']:.3f} (越低越好; <0.5 表示未过拟合, λ均值={pbo['lambda_mean']:.2f})", flush=True)
    print(f"[逐年] 演化>基线 {win_years}/{len(per_year)} 年", flush=True)
    for r in per_year:
        print(f"   {r['year']}: 演化 {r['evolved_sharpe']:+.2f} vs 基线 {r['baseline_sharpe']:+.2f} "
              f"(n={r['n_days']})", flush=True)
    print(f"已保存 data/dsr_pbo_{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
