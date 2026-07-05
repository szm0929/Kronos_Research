"""T3: Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) —— 多重检验/选择偏差校正收口。

我们在本项目里试过几百个配置(ETF扩域、标签horizon、66权重+81交易+9训练网格、融合5法、构造4法...)。
"挑出最好那个"的 Sharpe 必然被选择偏差抬高。DSR 回答: 在试了 N 次、试验间 Sharpe 方差为 V 的前提下,
最佳策略的真实 Sharpe > 0 的概率(已扣除 data-snooping)。DSR>0.95 才算真正显著。

步骤:
  1) 汇总所有试验的(年化)Sharpe 作为多重检验宇宙 -> N, V(去年化后求方差)。
  2) 取候选最佳策略的逐日收益序列 -> 非年化 SR_hat、偏度 skew、峰度 kurt(Pearson, 正态=3)、样本数 T。
  3) SR0 = sqrt(V) * [ (1-γ)Φ⁻¹(1-1/N) + γΦ⁻¹(1-1/(N·e)) ]   (多重检验下期望最大 Sharpe)
  4) DSR = PSR(SR0) = Φ[ (SR_hat-SR0)√(T-1) / √(1 - skew·SR_hat + (kurt-1)/4·SR_hat²) ]

用法:
  python deflated_sharpe.py --harvest data/harvest_market_bs.json \
      --robustness data/robustness_market_bs.json --fusion data/fusion_market_bs.json --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import kurtosis, norm, skew

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA = 0.5772156649015329          # Euler-Mascheroni
ANN = np.sqrt(242.0)


def collect_trial_sharpes(robustness_path, fusion_path, harvest_path):
    """汇总所有试过的(年化)Sharpe。返回 list。"""
    srs = []
    if robustness_path and os.path.exists(robustness_path):
        d = json.load(open(robustness_path))
        for grid in ["weight_grid", "trade_grid", "train_grid", "gbdt"]:
            for r in d.get(grid, []):
                if "sharpe" in r and np.isfinite(r["sharpe"]):
                    srs.append(r["sharpe"])
    if fusion_path and os.path.exists(fusion_path):
        for r in json.load(open(fusion_path)):
            if "sharpe" in r and np.isfinite(r["sharpe"]):
                srs.append(r["sharpe"])
    if harvest_path and os.path.exists(harvest_path):
        d = json.load(open(harvest_path))
        bucket = d.get("constructions") or d.get("configs") or {}
        for name, r in bucket.items():
            s = r.get("net_sharpe")
            if s is not None and np.isfinite(s):
                srs.append(s)
    return srs


def load_candidate_bucket(path):
    """harvest 用 'constructions', costopt 用 'configs'; 统一返回 {name: rec}。"""
    d = json.load(open(path))
    return d.get("constructions") or d.get("configs") or {}


def expected_max_sr(var_sr_nonann, n_trials):
    """SR0: 多重检验下期望最大 Sharpe(非年化)。"""
    if n_trials < 2:
        return 0.0
    sd = np.sqrt(var_sr_nonann)
    a = norm.ppf(1.0 - 1.0 / n_trials)
    b = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return sd * ((1.0 - GAMMA) * a + GAMMA * b)


def psr(sr_hat, sr_benchmark, T, g_skew, g_kurt):
    """Probabilistic Sharpe Ratio: P(真实SR > 基准SR)。sr 均为非年化。"""
    denom = np.sqrt(max(1e-12, 1.0 - g_skew * sr_hat + (g_kurt - 1.0) / 4.0 * sr_hat ** 2))
    return float(norm.cdf((sr_hat - sr_benchmark) * np.sqrt(T - 1) / denom))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default=os.path.join(HERE, "data", "harvest_market_bs.json"))
    ap.add_argument("--robustness", default=os.path.join(HERE, "data", "robustness_market_bs.json"))
    ap.add_argument("--fusion", default=os.path.join(HERE, "data", "fusion_market_bs.json"))
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()

    # 候选最佳: harvest/costopt 里净 Sharpe 最高、且有收益序列的
    bucket = load_candidate_bucket(args.harvest)
    cand = max(bucket.items(), key=lambda kv: kv[1]["net_sharpe"])
    cname, crec = cand
    ret = np.asarray(crec["ret_series"], dtype=float)
    T = len(ret)
    sr_daily = float(ret.mean() / (ret.std(ddof=1) + 1e-12))     # 非年化
    sr_ann = sr_daily * ANN
    g_skew = float(skew(ret))
    g_kurt = float(kurtosis(ret, fisher=False))                  # Pearson, 正态=3

    srs_ann = collect_trial_sharpes(args.robustness, args.fusion, args.harvest)
    srs_daily = np.array(srs_ann) / ANN
    N = len(srs_daily)
    V = float(np.var(srs_daily, ddof=1)) if N > 1 else 0.0

    sr0_daily = expected_max_sr(V, N)
    dsr = psr(sr_daily, sr0_daily, T, g_skew, g_kurt)
    psr0 = psr(sr_daily, 0.0, T, g_skew, g_kurt)                 # 单检验(不校正)对照

    out = {
        "tag": args.tag, "candidate": cname,
        "T_obs": T, "sr_daily": sr_daily, "sr_annual": sr_ann,
        "skew": g_skew, "kurtosis_pearson": g_kurt,
        "n_trials": N, "var_sr_daily": V,
        "sr0_daily_benchmark": sr0_daily, "sr0_annual_benchmark": sr0_daily * ANN,
        "PSR_vs0_single_test": psr0,
        "DSR_deflated": dsr,
        "significant_after_deflation_0.95": bool(dsr > 0.95),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n候选最佳构造: {cname}")
    print(f"  年化Sharpe={sr_ann:.3f} (日{sr_daily:.4f})  T={T}  skew={g_skew:.3f} kurt={g_kurt:.2f}")
    print(f"  多重检验: N={N} 次试验, 去年化SR方差V={V:.5f}")
    print(f"  期望最大Sharpe基准 SR0(年化)={sr0_daily*ANN:.3f}")
    print(f"  PSR(单检验, vs 0)        = {psr0:.4f}")
    print(f"  DSR(扣除选择偏差, vs SR0) = {dsr:.4f}  -> {'显著' if dsr>0.95 else '不显著'}(0.95门槛)")

    p = os.path.join(HERE, "data", f"dsr_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
