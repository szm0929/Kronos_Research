"""C/A 深度集成(冲线版): 多架构个股信号组合。支持
  - equal:   逐日截面 z 后等权平均
  - icw:     按各成员「扩张窗 trailing RankIC」加权(无未来信息, 上一日为止)
  - dropw:   剔除最弱成员后等权
输出各模式 span 扫描回测, 并把最佳模式的 sp30 集成信号存 parquet 供 robust_stock 做 DSR。

用法:
  python ensemble_stock.py --sigs a.parquet,b.parquet,... --cost-bps 5 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from stock_bt import smooth_score
from stock_xs_tf import backtest_stock

HERE = os.path.dirname(os.path.abspath(__file__))


def xs_z(df, col="score"):
    g = df.groupby("date")[col]
    return (df[col] - g.transform("mean")) / (g.transform("std") + 1e-9)


def member_daily_ic(df, zcol):
    """每成员逐日 RankIC(z vs ret_pm) 序列, index=date。"""
    out = {}
    for d, g in df.groupby("date"):
        if len(g) < 20:
            continue
        ic, _ = spearmanr(g[zcol], g["ret_pm"])
        out[d] = ic if np.isfinite(ic) else 0.0
    return pd.Series(out).sort_index()


def bt(sig, cost, dec, sp):
    e = smooth_score(sig[["date", "symbol", "score", "ret_pm"]], sp)
    return backtest_stock(e["score"].values, e["ret_pm"].values, e["date"].values,
                          e["symbol"].values, cost, k=dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigs", required=True)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()

    paths = [p for p in args.sigs.split(",") if p and os.path.exists(p)]
    # 组装 (date,symbol) 面板, 每成员一列 z
    base = None
    zcols = []
    members = {}
    ic_series = {}
    for i, p in enumerate(paths):
        d = pd.read_parquet(p)[["date", "symbol", "score", "ret_pm"]].copy()
        d["symbol"] = d["symbol"].astype(str)
        d["z"] = xs_z(d)
        name = os.path.basename(p).replace("stocksig_", "").replace(".parquet", "")
        zc = f"z_{i}"
        dm = pd.DataFrame({"date": d["date"].values, "symbol": d["symbol"].values,
                           "score": d["z"].values, "ret_pm": d["ret_pm"].values})
        r = bt(dm, args.cost_bps, args.decile, 30)
        members[name] = {"ls_sharpe": r["long_short"]["net_sharpe"], "rank_ic": r["rank_ic"]}
        ic_series[zc] = member_daily_ic(d, "z")
        print(f"[member {name}] LS(sp30)={r['long_short']['net_sharpe']:+.2f} RankIC={r['rank_ic']:.4f}", flush=True)
        dd = d[["date", "symbol", "ret_pm", "z"]].rename(columns={"z": zc})
        base = dd if base is None else base.merge(dd[["date", "symbol", zc]], on=["date", "symbol"], how="outer")
        zcols.append(zc)
    M = len(zcols)
    base = base.sort_values(["date", "symbol"]).reset_index(drop=True)

    # trailing IC 权重(扩张均值, shift 1, 截 0)
    icw = {}
    for zc in zcols:
        s = ic_series[zc].sort_index()
        w = s.expanding().mean().shift(1).clip(lower=0).fillna(0.0)
        icw[zc] = w
    dates_all = sorted(base["date"].unique())
    Wdf = pd.DataFrame({zc: icw[zc].reindex(dates_all).ffill().fillna(0.0) for zc in zcols}, index=dates_all)
    wsum = Wdf.sum(1).replace(0, np.nan)
    Wn = Wdf.div(wsum, axis=0).fillna(1.0 / M)   # 暖启动期等权

    Z = base[zcols].fillna(0.0).values
    weakest = min(members, key=lambda k: members[k]["ls_sharpe"])
    weak_idx = list(members).index(weakest)

    variants = {}
    variants["equal"] = base[zcols].mean(1).values
    wrow = Wn.loc[base["date"]].values                       # (N_rows, M)
    variants["icw"] = (Z * wrow).sum(1)
    keep = [j for j in range(M) if j != weak_idx]
    variants["dropw"] = base[[zcols[j] for j in keep]].mean(1).values

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "n_members": M, "members": members,
           "weakest": weakest, "modes": {}}
    best = None
    for mode, sc in variants.items():
        ens = base[["date", "symbol", "ret_pm"]].copy()
        ens["score"] = sc
        ens = ens.dropna(subset=["score", "ret_pm"])
        out["modes"][mode] = {}
        for sp in [10, 20, 30]:
            r = bt(ens, args.cost_bps, args.decile, sp)
            out["modes"][mode][f"sp{sp}"] = r
            ls = r["long_short"]
            print(f"[{mode:6s} sp{sp:>2}] RankIC={r['rank_ic']:.4f}(t={r['rank_ic_t']:.1f}) "
                  f"LS netSh={ls['net_sharpe']:+.2f} ann={ls['net_ann']:+.3f} CIlo={ls['ci_lo']:+.3f} "
                  f"turn={ls['turnover']:.2f}", flush=True)
            sc_ci = ls["ci_lo"]
            if best is None or sc_ci > best[2]:
                best = (mode, sp, sc_ci, ens.copy())
    out["best"] = {"mode": best[0], "sp": best[1], "ci_lo": best[2]}
    # 保存最佳模式的 sp30 集成信号(供 DSR/成本前沿)
    best_mode = best[0]
    ens_best = base[["date", "symbol", "ret_pm"]].copy()
    ens_best["score"] = variants[best_mode]
    ens_best = ens_best.dropna(subset=["score", "ret_pm"])
    outp = os.path.join(HERE, "data", f"stocksig_ens_{best_mode}_{args.tag}.parquet")
    ens_best.to_parquet(outp)
    print(f"\n最佳模式={best_mode}(sp{best[1]}, CI下界{best[2]:+.3f}); 已存集成信号 {os.path.basename(outp)}", flush=True)

    p = os.path.join(HERE, "data", f"ensemble_stock_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
