"""稳健性 / 抗过拟合扫描 (P1)。

回应「P=96.7% 是不是从少数尝试里挑出的单点最优?」这一核心质疑:
在全市场 (378股/13行业) Kronos 编码器表征上, 对里程碑配置 (三目标等权融合 +
top2 + 最小持有3天 + T+1/涨跌停/5bps) 的每一个旋钮做网格敏感性, 用
「绝大多数合理配置都仍然显著」来证明结论稳健, 而非过拟合。

五个 Part(每个完成即落盘, 防中断丢失):
  A 融合权重 simplex 网格 (ret_pm/style_mom/sector_rot 权重 0~1 步长0.1, 共66组)
  B 交易参数网格 (topk × minhold × smooth × thresh = 81 组)
  C 训练超参敏感性 (retrain_every × Ridge alpha, 需重算信号, 9 组)
  D 时间子区间稳定性 (样本外期分3段各自 bootstrap, 看牛熊分段是否都为正)
  E bootstrap seed 稳健性 (10 个 seed, 看 P 值是否对随机种子稳定)
  G (可选 --with-gbdt) Ridge+GBDT 多模型集成对照

产出 data/robustness_<tag>.json + 控制台汇总。

用法(服务器):
  python robustness_sweep.py --tag market --with-gbdt
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["ret_pm", "style_mom", "sector_rot"]


def log(*a):
    print(*a, flush=True)


def zdaily(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def make_signals(repr_, Y, dates, syms, secs, retrain_every=20, alpha=10.0):
    """三目标 walk-forward Ridge 信号(各自行业聚合 + 日内标准化)。"""
    return {t: zdaily(wfb.walk_forward_scores(repr_, Y, dates, syms, secs,
                                              target_idx=i, retrain_every=retrain_every,
                                              alpha=alpha))
            for i, t in enumerate(TASKS)}


def fuse(sigs, w):
    return w[0] * sigs["ret_pm"] + w[1] * sigs["style_mom"] + w[2] * sigs["sector_rot"]


def ev(S, R, B, topk=2, smooth=1, minhold=3, thresh=0.0, nboot=2000, seed=0, block=5):
    exc, m, du = wfb.backtest_holding(S, R, B, topk, smooth, minhold, thresh)
    boot = wfb.block_bootstrap(exc, block=block, n=nboot, seed=seed)
    rec = {"ann_wc": m["ann_excess_wc"], "sharpe": m["sharpe_excess"],
           "win": m["win_rate"], "turn": m["avg_turnover"], "mdd": m["max_drawdown"],
           "n": m["n_days"], "boot_ann": boot["ann_excess_mean"],
           "ci": boot["ann_excess_ci95"], "p_gt0": boot["p_ann_gt0"]}
    return rec, exc, du


def subperiod(exc, k=3, nboot=5000):
    out = []
    T = len(exc)
    idx = np.linspace(0, T, k + 1).astype(int)
    for j in range(k):
        seg = exc[idx[j]:idx[j + 1]]
        b = wfb.block_bootstrap(seg, block=5, n=nboot)
        out.append({"seg": j + 1, "days": int(len(seg)),
                    "ann": float(seg.mean() * wfb.TRADING_DAYS_YEAR),
                    "boot_ann": b["ann_excess_mean"], "ci": b["ann_excess_ci95"],
                    "p_gt0": b["p_ann_gt0"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min.parquet"))
    ap.add_argument("--tag", default="market")
    ap.add_argument("--with-gbdt", action="store_true", help="加 Ridge+GBDT 集成对照(慢)")
    args = ap.parse_args()
    t0 = time.time()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))
    merged = pd.read_parquet(args.merged)
    R, B = wfb.build_sector_returns(merged, sym2sec)
    log(f"[load] repr {repr_.shape} R {R.shape} B {B.shape} ({time.time()-t0:.0f}s)")

    out = {"tag": args.tag, "n_stocks": int(len(set(syms))), "n_sectors": int(R.shape[1])}
    outp = os.path.join(HERE, "data", f"robustness_{args.tag}.json")

    def save():
        json.dump(out, open(outp, "w"), indent=2, ensure_ascii=False)

    base = make_signals(repr_, Y, dates, syms, secs, 20, 10.0)
    EQ = (1.0 / 3, 1.0 / 3, 1.0 / 3)
    log(f"[base signals] done ({time.time()-t0:.0f}s)")

    # ---------- Part A: 融合权重 simplex 网格 ----------
    grid = []
    for a in range(11):
        for b in range(11 - a):
            c = 10 - a - b
            grid.append((a / 10, b / 10, c / 10))
    A = []
    for w in grid:
        rec, _, _ = ev(fuse(base, w), R, B, nboot=2000)
        rec["w"] = list(w)
        A.append(rec)
    out["weight_grid"] = A
    anns = np.array([r["ann_wc"] for r in A])
    ps = np.array([r["p_gt0"] for r in A])
    out["weight_summary"] = {
        "n_config": len(A), "ann_median": float(np.median(anns)),
        "ann_iqr": [float(np.percentile(anns, 25)), float(np.percentile(anns, 75))],
        "ann_min": float(anns.min()), "ann_max": float(anns.max()),
        "frac_p_gt_0.9": float((ps > 0.9).mean()),
        "frac_p_gt_0.95": float((ps > 0.95).mean()),
        "frac_ann_gt0": float((anns > 0).mean())}
    save()
    log(f"[A done] {len(A)}cfg median_ann={np.median(anns):.3f} "
        f"P>0.9={float((ps>0.9).mean()):.2f} P>0.95={float((ps>0.95).mean()):.2f} ({time.time()-t0:.0f}s)")

    # ---------- Part B: 交易参数网格 (固定等权融合) ----------
    Seq = fuse(base, EQ)
    Bp = []
    for topk in (1, 2, 3):
        for minhold in (1, 3, 5):
            for smooth in (1, 3, 5):
                for thresh in (0.0, 0.25, 0.5):
                    rec, _, _ = ev(Seq, R, B, topk, smooth, minhold, thresh, nboot=2000)
                    rec.update({"topk": topk, "minhold": minhold, "smooth": smooth, "thresh": thresh})
                    Bp.append(rec)
    out["trade_grid"] = Bp
    annsB = np.array([r["ann_wc"] for r in Bp])
    psB = np.array([r["p_gt0"] for r in Bp])
    out["trade_summary"] = {
        "n_config": len(Bp), "ann_median": float(np.median(annsB)),
        "ann_min": float(annsB.min()), "ann_max": float(annsB.max()),
        "frac_p_gt_0.9": float((psB > 0.9).mean()),
        "frac_ann_gt0": float((annsB > 0).mean())}
    save()
    log(f"[B done] {len(Bp)}cfg median_ann={np.median(annsB):.3f} "
        f"P>0.9={float((psB>0.9).mean()):.2f} ({time.time()-t0:.0f}s)")

    # ---------- Part C: 训练超参敏感性 (重算信号) ----------
    C = []
    for re_ in (10, 20, 40):
        for al in (1.0, 10.0, 50.0):
            sig = make_signals(repr_, Y, dates, syms, secs, re_, al)
            rec, _, _ = ev(fuse(sig, EQ), R, B, nboot=3000)
            rec.update({"retrain_every": re_, "alpha": al})
            C.append(rec)
            log(f"  [C] re={re_} alpha={al} ann={rec['ann_wc']:.3f} P={rec['p_gt0']:.3f} ({time.time()-t0:.0f}s)")
    out["train_grid"] = C
    annsC = np.array([r["ann_wc"] for r in C])
    psC = np.array([r["p_gt0"] for r in C])
    out["train_summary"] = {
        "n_config": len(C), "ann_median": float(np.median(annsC)),
        "ann_min": float(annsC.min()), "frac_p_gt_0.9": float((psC > 0.9).mean())}
    save()
    log(f"[C done] median_ann={np.median(annsC):.3f} ({time.time()-t0:.0f}s)")

    # ---------- Part D: 时间子区间稳定性 ----------
    rec, exc, du = ev(Seq, R, B, nboot=5000)
    out["main_config"] = {"weights": list(EQ), "topk": 2, "minhold": 3, "smooth": 1, **rec}
    out["subperiods"] = subperiod(exc, k=3)
    for sp in out["subperiods"]:
        log(f"  [D] seg{sp['seg']} ({sp['days']}d) ann={sp['ann']:.3f} P={sp['p_gt0']:.3f}")
    save()

    # ---------- Part E: bootstrap seed 稳健性 ----------
    E = []
    for sd in range(10):
        b = wfb.block_bootstrap(exc, block=5, n=5000, seed=sd)
        E.append({"seed": sd, "boot_ann": b["ann_excess_mean"], "p_gt0": b["p_ann_gt0"]})
    out["seed_grid"] = E
    psE = np.array([r["p_gt0"] for r in E])
    out["seed_summary"] = {"p_mean": float(psE.mean()), "p_min": float(psE.min()), "p_max": float(psE.max())}
    save()
    log(f"  [E] P(>0) range [{psE.min():.3f}, {psE.max():.3f}] ({time.time()-t0:.0f}s)")

    # ---------- Part G(可选): Ridge+GBDT 集成对照 ----------
    if args.with_gbdt:
        import fusion_strategy as fs
        gb = {t: zdaily(fs.walk_forward_pred(repr_, Y, dates, syms, secs, i, "gbdt"))
              for i, t in enumerate(TASKS)}
        log(f"  [G] gbdt signals done ({time.time()-t0:.0f}s)")
        ens = {t: zdaily(0.5 * (base[t] + gb[t])) for t in TASKS}
        G = []
        for S_, tg in [(fuse(ens, EQ), "ridge_gbdt_ens_equal3"),
                       (fuse(gb, EQ), "gbdt_equal3"),
                       (gb["sector_rot"], "gbdt_sector_only")]:
            rec, _, _ = ev(S_, R, B, nboot=5000)
            rec["tag"] = tg
            G.append(rec)
            log(f"  [G] {tg} ann={rec['ann_wc']:.3f} sharpe={rec['sharpe']:.2f} P={rec['p_gt0']:.3f}")
        out["gbdt"] = G
        save()

    save()
    log(f"[ALL DONE] saved {outp} | total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
