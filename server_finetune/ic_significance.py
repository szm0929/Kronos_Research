"""A3: 逐日截面 RankIC 的稳健显著性 —— Newey-West 自相关校正 t + 平稳 bootstrap CI。

analyze_ic.py 报的 t = mean/sd*sqrt(n) 假设 IC 序列 iid。日内信号的逐日 RankIC 往往有
自相关(regime 持续 / 重叠信息), iid t 会高估显著性。本脚本对同一条 ic_series 做两件正交的稳健校正:

  1) Newey-West(HAC)校正均值的标准误:
       var(mean) = (1/n)[ γ0 + 2 Σ_{l=1}^{L}(1 - l/(L+1)) γl ],  L = floor(4*(n/100)^(2/9))
       t_NW = mean / sqrt(var(mean))
  2) 平稳 bootstrap(Politis & Romano 1994): 几何块长(均值 block_len)重采样, B 次, 给出
     mean RankIC 的 bootstrap 分布 -> 95%CI 与 p(mean<=0)。块长保留序列自相关结构。

并对多任务(ret_pm/style_mom/sector_rot)做 Bonferroni / Benjamini-Hochberg 多重检验标注。

把"研究问题3"的显著性主张建在 IC(最稳健的量)上, 而非组合层 Sharpe。

用法:
  python ic_significance.py --ic data/ic_market_bs.json --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))


def newey_west_tstat(x: np.ndarray, L: int | None = None):
    """HAC 校正后的均值 t 值 与 等效标准误。x 为逐日 IC。"""
    n = len(x)
    mean = float(x.mean())
    xc = x - mean
    if L is None:
        L = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))   # Newey-West 1994 经验规则
    L = max(1, min(L, n - 1))
    gamma0 = float(np.dot(xc, xc) / n)
    s = gamma0
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)                              # Bartlett 核
        gl = float(np.dot(xc[l:], xc[:-l]) / n)
        s += 2.0 * w * gl
    var_mean = s / n
    se = float(np.sqrt(max(var_mean, 1e-18)))
    return {"mean": mean, "lag_L": L, "se_nw": se,
            "t_nw": float(mean / se), "p_nw_one_sided": float(1.0 - norm.cdf(mean / se))}


def stationary_bootstrap_mean(x: np.ndarray, mean_block: float = 10.0,
                              B: int = 20000, seed: int = 0):
    """平稳 bootstrap: 几何块长(期望=mean_block)重采样, 返回 mean 的分布统计。"""
    rng = np.random.default_rng(seed)
    n = len(x)
    p = 1.0 / mean_block
    means = np.empty(B)
    for b in range(B):
        idx = np.empty(n, dtype=np.int64)
        i = 0
        cur = rng.integers(0, n)
        while i < n:
            idx[i] = cur
            i += 1
            if rng.random() < p:
                cur = rng.integers(0, n)                      # 新块起点
            else:
                cur = (cur + 1) % n                           # 块内顺延(环绕)
        means[b] = x[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_block": mean_block, "B": B,
            "boot_mean": float(means.mean()),
            "ci95": [float(lo), float(hi)],
            "p_mean_le0": float((means <= 0).mean())}


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR 校正 q 值。"""
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m)
    prev = 1.0
    for rank, i in enumerate(reversed(order), 1):
        k = m - rank + 1
        val = pvals[i] * m / k
        prev = min(prev, val)
        q[i] = prev
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic", default=os.path.join(HERE, "data", "ic_market_bs.json"))
    ap.add_argument("--tag", default="market_bs")
    ap.add_argument("--mean-block", type=float, default=10.0)
    ap.add_argument("--B", type=int, default=20000)
    args = ap.parse_args()

    d = json.load(open(args.ic))
    tasks = d["tasks"]
    out = {"tag": args.tag, "tasks": {}}
    p_one_sided = {}
    for task, rec in tasks.items():
        ser = rec.get("ic_series", {})
        x = np.array([v for _, v in sorted(ser.items())], dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        naive_t = float(x.mean() / (x.std(ddof=1) + 1e-12) * np.sqrt(n))
        nw = newey_west_tstat(x)
        sb = stationary_bootstrap_mean(x, args.mean_block, args.B, seed=0)
        out["tasks"][task] = {"n_days": n, "mean_ic": float(x.mean()),
                              "t_naive_iid": naive_t, "newey_west": nw,
                              "stationary_bootstrap": sb}
        p_one_sided[task] = nw["p_nw_one_sided"]
        print(f"\n===== [{task}] n={n} mean RankIC={x.mean():.4f} =====")
        print(f"  t(iid 朴素)      = {naive_t:.2f}")
        print(f"  t(Newey-West,L={nw['lag_L']}) = {nw['t_nw']:.2f}  p(单侧)={nw['p_nw_one_sided']:.4g}")
        print(f"  平稳bootstrap mean={sb['boot_mean']:.4f}  95%CI[{sb['ci95'][0]:.4f},{sb['ci95'][1]:.4f}]"
              f"  p(mean<=0)={sb['p_mean_le0']:.4g}")

    # 多重检验(3 任务)
    keys = list(p_one_sided.keys())
    pv = np.array([p_one_sided[k] for k in keys])
    q = bh_adjust(pv)
    bonf = np.minimum(pv * len(pv), 1.0)
    out["multiple_testing"] = {k: {"p_nw": float(pv[i]), "bonferroni": float(bonf[i]),
                                   "bh_fdr_q": float(q[i]),
                                   "sig_5pct_after_bh": bool(q[i] < 0.05)}
                               for i, k in enumerate(keys)}
    print("\n===== 多重检验校正(3任务, Newey-West p) =====")
    for i, k in enumerate(keys):
        print(f"  {k:10s} p={pv[i]:.4g}  Bonferroni={bonf[i]:.4g}  BH-FDR q={q[i]:.4g}"
              f"  {'显著(q<0.05)' if q[i] < 0.05 else '不显著'}")

    p = os.path.join(HERE, "data", f"ic_signif_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
