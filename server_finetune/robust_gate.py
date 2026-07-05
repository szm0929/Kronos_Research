"""#21.2 收尾: 把 top-K 门控因子做收缩平均得到稳健生产版, 并给论文主图导出数据。
产出三个稳健版, 与基线/单点最优对比, 全部做 DSR/PBO:
  - baseline    : csz_tf(赢家单信号)
  - gated_tf    : csz_tf × Kronos置信度门控(2参数, 最简可解释生产版)
  - best_single : 演化 argmax(单点, 已知 PBO 高)
  - ens_topK    : top-K 候选的「每日截面秩」收缩平均(稳健版)
同时导出逐日净收益/逐年夏普/按 Kronos 不确定性分箱的收益对比, 供 plot_gate.py 画图。

用法: python robust_gate.py --feats data/factor_feats_bs_kro.parquet \
      --evolve data/llm_factor_evolve_bs_kro.json --topk 8 --span 30 --cost-bps 5
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA = 0.5772156649015329
TDY = 242
SAFE = {"np": np, "where": np.where, "log": np.log, "log1p": np.log1p, "sqrt": np.sqrt,
        "sign": np.sign, "abs": np.abs, "tanh": np.tanh, "clip": np.clip, "exp": np.exp,
        "minimum": np.minimum, "maximum": np.maximum, "power": np.power}
GATE = "(1 + 0.7*tanh(2*csz_kro_mxp - 1)) * (1 - 0.3*tanh(csz_kro_ent - 0.5))"


def eval_expr(expr, cols):
    ns = dict(SAFE); ns["__builtins__"] = {}; ns.update(cols)
    v = np.asarray(eval(expr, ns, {}), float).reshape(-1)  # noqa: S307
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def smooth(df, span):
    if span > 0:
        df = df.sort_values(["symbol", "date"]).copy()
        df["score"] = df.groupby("symbol")["score"].transform(lambda s: s.ewm(span=span, min_periods=1).mean())
    return df


def ls_series(df, decile, cost_bps):
    cost = cost_bps / 1e4
    prev_l, prev_s = set(), set(); out, du, ics = [], [], []
    for d, g in df.groupby("date"):
        if len(g) < 20:
            continue
        ic, _ = spearmanr(g["score"], g["ret_pm"])
        ics.append(ic if np.isfinite(ic) else 0.0)
        nk = max(1, int(round(len(g) * decile)))
        gs = g.sort_values("score", ascending=False)
        longs = set(gs.head(nk)["symbol"]); shorts = set(gs.tail(nk)["symbol"])
        lt = 1 - len(longs & prev_l) / max(len(longs), 1)
        st = 1 - len(shorts & prev_s) / max(len(shorts), 1)
        out.append((gs.head(nk)["ret_pm"].mean() - gs.tail(nk)["ret_pm"].mean()) - (lt + st) * 2 * cost)
        du.append(d); prev_l, prev_s = longs, shorts
    return pd.Series(out, index=pd.to_datetime(du)), float(np.mean(ics))


def sig_df(F, score):
    return pd.DataFrame({"date": F["date"].values, "symbol": F["symbol"].values,
                         "score": score, "ret_pm": F["ret_pm"].values})


def per_period_sr(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12)) if len(x) > 1 and sd > 0 else 0.0


def dsr(best_ret, all_sr, n):
    T = len(best_ret); sr = per_period_sr(best_ret)
    sd_sr = np.sqrt(np.var(all_sr, ddof=1)) if len(all_sr) > 1 else 0.0
    N = max(n, 2)
    e_max = sd_sr * ((1 - GAMMA) * norm.ppf(1 - 1.0 / N) + GAMMA * norm.ppf(1 - 1.0 / (N * np.e)))
    s = pd.Series(best_ret); sk = float(s.skew()); ku = float(s.kurt()) + 3
    den = np.sqrt(max(1e-9, 1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    return float(norm.cdf((sr - e_max) * np.sqrt(T - 1) / den)), float(e_max * np.sqrt(TDY))


def pbo(M, s_blocks=16, max_c=6000):
    T, K = M.shape
    blocks = [b for b in np.array_split(np.arange(T), s_blocks) if len(b)]
    S = len(blocks); combos = list(itertools.combinations(range(S), S // 2))
    if len(combos) > max_c:
        rng = np.random.default_rng(0); combos = [combos[i] for i in rng.choice(len(combos), max_c, False)]
    no = 0
    for cis in combos:
        cis = set(cis)
        ir = np.concatenate([blocks[i] for i in range(S) if i in cis])
        orr = np.concatenate([blocks[i] for i in range(S) if i not in cis])
        iss = np.array([per_period_sr(M[ir, k]) for k in range(K)])
        oss = np.array([per_period_sr(M[orr, k]) for k in range(K)])
        n_star = int(np.argmax(iss))
        r = (oss < oss[n_star]).sum() / (K - 1) if K > 1 else 0.5
        if r <= 0.5:
            no += 1
    return float(no / len(combos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--evolve", required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--span", type=int, default=30)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", default="bs_kro")
    args = ap.parse_args()

    F = pd.read_parquet(args.feats)
    F["date"] = pd.to_datetime(F["date"]).dt.strftime("%Y-%m-%d")
    cols = {c: F[c].values.astype(float) for c in F.columns
            if c not in ("symbol", "date", "ret_pm", "sector")}
    ev = json.load(open(args.evolve))
    cands = [c for c in ev["candidates"] if "error" not in c["res"]]
    # 去重 + 取 top-K
    seen = {}
    for c in cands:
        e = c["expr"]
        if e not in seen or c["res"]["ls_net_sharpe"] > seen[e]["res"]["ls_net_sharpe"]:
            seen[e] = c
    uniq = sorted(seen.values(), key=lambda c: c["res"]["ls_net_sharpe"], reverse=True)
    topk = uniq[:args.topk]
    best_expr = topk[0]["expr"]
    print(f"去重候选 {len(uniq)} | top-{args.topk} 用于收缩平均", flush=True)

    # 收缩平均: 每日截面秩(pct)平均
    F2 = F[["date", "symbol"]].copy()
    for i, c in enumerate(topk):
        s = eval_expr(c["expr"], cols)
        F2[f"s{i}"] = s
        F2[f"r{i}"] = F2.groupby("date")[f"s{i}"].rank(pct=True)
    ens = F2[[f"r{i}" for i in range(len(topk))]].mean(axis=1).values

    gate = eval_expr(GATE, cols)
    strategies = {
        "baseline": cols["csz_tf"],
        "gated_tf": cols["csz_tf"] * gate,
        "best_single": eval_expr(best_expr, cols),
        "ens_topK": ens,
    }
    # 逐策略逐日净收益
    series = {}; ic_map = {}
    for name, sc in strategies.items():
        d = smooth(sig_df(F, sc), args.span)
        ser, ic = ls_series(d, args.decile, args.cost_bps)
        series[name] = ser; ic_map[name] = ic
    # top-K 候选也建序列(供 PBO 池)
    for i, c in enumerate(topk):
        d = smooth(sig_df(F, eval_expr(c["expr"], cols)), args.span)
        ser, _ = ls_series(d, args.decile, args.cost_bps)
        series[f"cand{i}"] = ser

    mat = pd.DataFrame(series).dropna()
    pool_cols = ["baseline", "gated_tf", "ens_topK"] + [f"cand{i}" for i in range(len(topk))]
    M = mat[pool_cols].values
    all_sr = np.array([per_period_sr(M[:, k]) for k in range(M.shape[1])])

    summary = {}
    for name in ["baseline", "gated_tf", "best_single", "ens_topK"]:
        x = mat[name].values
        summary[name] = {"net_sharpe_ann": round(per_period_sr(x) * np.sqrt(TDY), 3),
                         "net_ann": round(float(x.mean() * TDY), 4), "rank_ic": round(ic_map[name], 4)}
    # DSR/PBO: 对 ens_topK 与 gated_tf 各自
    for name in ["ens_topK", "gated_tf"]:
        k = pool_cols.index(name)
        dv, sr0 = dsr(M[:, k], all_sr, n=len(pool_cols))
        summary[name]["DSR"] = round(dv, 5); summary[name]["sr0_ann"] = round(sr0, 3)
    summary["pool_PBO"] = round(pbo(M, 16), 3)

    # 逐年夏普
    yr = pd.DatetimeIndex(mat.index).year
    per_year = []
    for y in sorted(set(yr)):
        m = yr == y
        if m.sum() < 20:
            continue
        row = {"year": int(y), "n_days": int(m.sum())}
        for name in ["baseline", "gated_tf", "ens_topK"]:
            row[name] = round(per_period_sr(mat[name].values[m]) * np.sqrt(TDY), 3)
        per_year.append(row)

    # 按 Kronos 不确定性(日均熵)分箱: 基线 vs 门控 的日均净收益
    day_ent = F.groupby("date")["kro_ent"].mean()
    day_ent.index = pd.to_datetime(day_ent.index)
    ent = day_ent.reindex(mat.index)
    q = pd.qcut(ent, 4, labels=["Q1低不确定", "Q2", "Q3", "Q4高不确定"])
    ent_bins = []
    for lab in ["Q1低不确定", "Q2", "Q3", "Q4高不确定"]:
        mm = (q == lab).values
        ent_bins.append({"bin": lab, "n_days": int(mm.sum()),
                         "baseline_mean_bp": round(float(mat["baseline"].values[mm].mean() * 1e4), 2),
                         "gated_mean_bp": round(float(mat["gated_tf"].values[mm].mean() * 1e4), 2)})

    out = {"tag": args.tag, "span": args.span, "cost_bps": args.cost_bps, "topk": args.topk,
           "gate_formula": GATE, "best_expr": best_expr, "summary": summary, "per_year": per_year,
           "entropy_bins": ent_bins,
           "series": {"dates": [d.strftime("%Y-%m-%d") for d in mat.index],
                      "baseline": mat["baseline"].round(6).tolist(),
                      "gated_tf": mat["gated_tf"].round(6).tolist(),
                      "ens_topK": mat["ens_topK"].round(6).tolist()}}
    p = os.path.join(HERE, "data", f"robust_gate_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)

    print("\n===== 稳健生产版对比 (多空净夏普/RankIC) =====", flush=True)
    for name in ["baseline", "best_single", "gated_tf", "ens_topK"]:
        s = summary[name]
        extra = f" DSR={s.get('DSR','-')}" if "DSR" in s else ""
        print(f"  {name:12s}: netSh={s['net_sharpe_ann']:.2f}  RankIC={s['rank_ic']:.4f}{extra}", flush=True)
    print(f"  池 PBO = {summary['pool_PBO']} (对比 #21无Kronos 0.716 / #21.2单点 0.485)", flush=True)
    print("\n逐年(基线/门控/集成):", flush=True)
    for r in per_year:
        print(f"  {r['year']}: {r['baseline']:+.2f} / {r['gated_tf']:+.2f} / {r['ens_topK']:+.2f}", flush=True)
    print(f"\n已保存 {p}", flush=True)


if __name__ == "__main__":
    main()
