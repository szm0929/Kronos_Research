"""T1: 信号质量解耦 —— 逐日截面 RankIC 时间序列 + 分 regime 分解。

把"信号质量"(编码器+头能否给行业正确排序)与"组合构造"(top-k/持有/换手/停板)彻底分开。
所有结论此前都基于组合超额收益, 混入了大量构造噪声; 这里直接量化最纯粹的预测力:

  逐日截面 RankIC = spearman( 当日各行业预测分数 , 当日各行业实际前向收益 R )

其中 R 为 walk_forward_bootstrap.build_sector_returns 给出的 13:00->次日13:00 行业等权持有收益,
即组合真正交易的标的。评估口径对齐 Kronos 论文(IC/RankIC)与立项书。

输出:
  - 全期 mean RankIC / IC-IR / Newey 无关的朴素 t 值 / P(IC>0 天占比)
  - 3 等分子区间(时间 regime)
  - 市场 regime 切分(趋势涨/跌 × 高/低波动, 全部用滚动过去信息, 不偷看)
  - data/ic_<tag>.json (逐日 IC 序列 + 汇总)

用法:
  python analyze_ic.py --repr data/repr_market_bs.npz --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from walk_forward_bootstrap import TASKS, TRADING_DAYS_YEAR, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def walk_forward_scores_fast(repr_, Y, date_codes, secs, target_idx=2,
                             train_min=120, retrain_every=20, alpha=10.0):
    """与 walk_forward_bootstrap.walk_forward_scores 等价, 但用整数日期编码做掩码,
    避免对 object(date) 数组反复 np.isin/== 的 O(N) python 级比较(57万行×1436天会慢到几十分钟)。
    date_codes: 每行所属交易日的整数序号(0..D-1, 已按时间排序)。"""
    from sklearn.linear_model import Ridge
    D = int(date_codes.max()) + 1
    rows = []
    model = mu = sd = None
    last_fit = -10**9
    for di in range(D):
        if di < train_min:
            continue
        if model is None or (di - last_fit) >= retrain_every:
            tr = date_codes < di
            Xtr = repr_[tr]; ytr = Y[tr, target_idx]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            model = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
            last_fit = di
        cur = date_codes == di
        if cur.any():
            pred = model.predict((repr_[cur] - mu) / sd)
            for s, p in zip(secs[cur], pred):
                rows.append((di, s, p))
    df = pd.DataFrame(rows, columns=["dcode", "sector", "score"])
    return df.groupby(["dcode", "sector"])["score"].mean().unstack("sector").sort_index()


def daily_rank_ic(S: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    """逐日截面 spearman(预测分数, 实际前向收益)。至少 4 个有效行业才计。"""
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    ics = {}
    for d in common:
        s = S.loc[d, cols].astype(float)
        r = R.loc[d, cols].astype(float)
        m = s.notna() & r.notna()
        if m.sum() >= 4:
            ic, _ = spearmanr(s[m].values, r[m].values)
            if np.isfinite(ic):
                ics[d] = ic
    return pd.Series(ics).sort_index()


def summarize(ic: pd.Series) -> dict:
    x = ic.values.astype(float)
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    icir = mean / sd if sd and np.isfinite(sd) else float("nan")          # 每日 IC-IR
    tstat = mean / sd * np.sqrt(n) if sd and np.isfinite(sd) else float("nan")
    return {
        "n_days": int(n),
        "mean_ic": mean,
        "std_ic": sd,
        "ic_ir_daily": float(icir) if np.isfinite(icir) else None,
        "ic_ir_ann": float(icir * np.sqrt(TRADING_DAYS_YEAR)) if np.isfinite(icir) else None,
        "t_stat": float(tstat) if np.isfinite(tstat) else None,
        "p_ic_gt0_frac": float((x > 0).mean()),
        "ic_q25": float(np.percentile(x, 25)),
        "ic_median": float(np.percentile(x, 50)),
        "ic_q75": float(np.percentile(x, 75)),
    }


def market_regimes(R: pd.DataFrame, ic_index, trend_win=20, vol_win=20):
    """用全市场等权日收益(行业均值的均值)构造事前 regime 标签, 只用过去窗口。
    返回 dict[date] -> {trend: up/down, vol: high/low}。"""
    mkt = R.mean(axis=1).sort_index()                       # 每日市场前向收益代理
    # 注意: R.loc[d] 是 d->d+1 的前向收益; 作为 regime 状态我们用其滚动"过去"统计,
    # 即在 d 当天只用截至 d-1 已实现的收益(shift(1)) 避免未来信息。
    realized = mkt.shift(1)                                  # d 行 = d-1 已实现
    roll_trend = realized.rolling(trend_win, min_periods=trend_win // 2).mean()
    roll_vol = realized.rolling(vol_win, min_periods=vol_win // 2).std()
    vol_med = roll_vol.median()
    reg = {}
    for d in ic_index:
        t = roll_trend.get(d, np.nan)
        v = roll_vol.get(d, np.nan)
        if not np.isfinite(t) or not np.isfinite(v):
            continue
        reg[d] = {"trend": "up" if t >= 0 else "down",
                  "vol": "high" if v >= vol_med else "low"}
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_market_bs.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_market_5min_bs.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_market_5min_bs.parquet"))
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    # 整数日期编码(按时间排序), 供快速 walk-forward 掩码; code2date 还原索引
    uniq_dates = np.array(sorted(set(dates)))
    date2code = {d: i for i, d in enumerate(uniq_dates)}
    date_codes = np.array([date2code[d] for d in dates], dtype=np.int64)

    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, sym2sec)

    out = {"tag": args.tag, "tasks": {}}
    for task in TASKS:
        S = walk_forward_scores_fast(repr_, Y, date_codes, secs,
                                     target_idx=TASKS.index(task),
                                     retrain_every=args.retrain_every)
        S.index = [uniq_dates[c] for c in S.index]      # dcode -> 真实日期, 对齐 R
        ic = daily_rank_ic(S, R)
        if len(ic) == 0:
            print(f"[{task}] 无有效 IC")
            continue
        full = summarize(ic)

        # 3 等分时间子区间
        idx = ic.index.to_numpy()
        thirds = np.array_split(np.arange(len(ic)), 3)
        seg = []
        for si, part in enumerate(thirds, 1):
            sub = ic.iloc[part]
            s = summarize(sub)
            s["seg"] = si
            s["start"] = str(idx[part[0]]); s["end"] = str(idx[part[-1]])
            seg.append(s)

        # 市场 regime 切分(事前)
        reg = market_regimes(R, ic.index)
        reg_ic = {"trend_up": [], "trend_down": [], "vol_high": [], "vol_low": []}
        for d, v in reg.items():
            reg_ic["trend_" + v["trend"]].append(ic[d])
            reg_ic["vol_" + v["vol"]].append(ic[d])
        reg_summary = {k: summarize(pd.Series(v)) for k, v in reg_ic.items() if len(v) > 5}

        out["tasks"][task] = {"full": full, "subperiods": seg, "regimes": reg_summary,
                              "ic_series": {str(d): float(v) for d, v in ic.items()}}

        print(f"\n===== [{task}] 逐日截面 RankIC (n={full['n_days']}) =====")
        print(f"  mean={full['mean_ic']:.4f}  IC-IR(日)={full['ic_ir_daily']:.3f}  "
              f"t={full['t_stat']:.2f}  P(IC>0)={full['p_ic_gt0_frac']:.3f}")
        for s in seg:
            print(f"  seg{s['seg']} {s['start']}~{s['end']}: mean={s['mean_ic']:.4f} t={s['t_stat']:.2f} P>0={s['p_ic_gt0_frac']:.3f}")
        for k, s in reg_summary.items():
            print(f"  regime[{k:11s}] n={s['n_days']:4d} mean={s['mean_ic']:.4f} t={s['t_stat']:.2f}")

    p = os.path.join(HERE, "data", f"ic_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
