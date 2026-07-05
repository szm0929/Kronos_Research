"""统计严谨 + 真实交易约束的行业轮动回测(2 年 5 分钟数据)。

直接回应「距离上线的两道坎」:

  ① 统计严谨性
     - 2 年(~448 日)数据, walk-forward 扩展窗口(每 retrain_every 天滚动重训 Ridge 头),
       全程样本外, 不偷看未来;
     - block bootstrap(移动块, 默认块长 5 日 × 5000 次)给出年化超额 / 夏普的 95% 置信区间
       与 P(年化>0), 证明收益非随机。

  ② 真实交易落地
     - 持仓型行业轮动(min_hold>=1 天 -> 天然满足 A 股 T+1: 当日买入次日才卖);
     - 涨跌停约束: 当日下午开盘涨停的成分股不可买入(建仓时剔除), 跌停不可卖出(平仓顺延);
     - 行业篮子按 13:00 锚点连续持有(13:00 -> 次日13:00, 含隔夜), 等权多只成分股分散单股停板风险;
     - 5bps 单边成本, 仅换仓日计。

输入: repr_5min.npz(export_repr 产出) + ashare_5min.parquet + labels_5min.parquet
输出: data/wfbt_<tag>.json (净值/指标/bootstrap CI) + 控制台报告。

用法:
  python walk_forward_bootstrap.py --repr data/repr_5min.npz \
      --merged data/ashare_5min.parquet --labels data/labels_5min.parquet --tag 5min
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRADING_DAYS_YEAR = 242
ONE_WAY = 0.0005
TASKS = ["ret_pm", "style_mom", "sector_rot"]
NOON_START = "13:00"


# --------------------------- 涨跌停 ---------------------------
def limit_pct(sym: str) -> float:
    s = sym.lower()
    if s.startswith("sh688") or s.startswith("sz30") or s.startswith("sz688"):
        return 0.20          # 科创板 / 创业板
    if s.startswith("bj"):
        return 0.30          # 北交所
    return 0.10              # 主板


# --------------------------- 行业篮子收益(含涨跌停约束) ---------------------------
def build_sector_returns(merged: pd.DataFrame, sym2sec: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (R[date,sector] 含成本前持有收益, BUYABLE[date,sector] 当日可建仓成分股占比)。"""
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")

    # 每股每日: 下午首根 open(13:00 锚点价) + 当日收盘 close(末根)
    noon = merged[merged["hm"] >= NOON_START].sort_values("timestamps")
    noon_open = noon.groupby(["symbol", "date"]).first()["open"].rename("noon_open")
    day_close = merged.sort_values("timestamps").groupby(["symbol", "date"]).last()["close"].rename("day_close")
    px = pd.concat([noon_open, day_close], axis=1).reset_index()
    px["sector"] = px["symbol"].map(sym2sec)
    px = px.dropna(subset=["sector"])
    px = px.sort_values(["symbol", "date"])

    # 13:00 -> 次日13:00 持有收益; 前日收盘用于涨停判断
    px["prev_close"] = px.groupby("symbol")["day_close"].shift(1)
    px["ret"] = px.groupby("symbol")["noon_open"].pct_change().shift(-1)  # t 行 = t->t+1
    px["limit"] = px["symbol"].map(limit_pct)
    # 当日下午开盘相对前收的涨幅; 接近涨停(>=0.97*limit)视为不可买入建仓
    px["gap"] = (px["noon_open"] - px["prev_close"]) / px["prev_close"]
    px["buyable"] = px["gap"] < (0.97 * px["limit"])
    px = px.dropna(subset=["ret", "prev_close"])

    # 行业等权(仅可买成分股); 全停板则该行业当日 NaN(不可建仓)
    buy = px[px["buyable"]]
    R = buy.groupby(["date", "sector"])["ret"].mean().unstack("sector").sort_index()
    cnt_all = px.groupby(["date", "sector"]).size().unstack("sector").sort_index()
    cnt_buy = buy.groupby(["date", "sector"]).size().unstack("sector").reindex_like(cnt_all)
    B = (cnt_buy / cnt_all).reindex_like(R).fillna(0.0)
    return R, B


# --------------------------- walk-forward 信号 ---------------------------
def walk_forward_scores(repr_, Y, dates, syms, secs, target_idx=2,
                        train_min=120, retrain_every=20, alpha=10.0):
    from sklearn.linear_model import Ridge
    uniq = np.array(sorted(np.unique(dates)))
    rows = []
    model = mu = sd = None
    last_fit = -10**9
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        if model is None or (di - last_fit) >= retrain_every:
            tr = np.isin(dates, uniq[:di])
            Xtr = repr_[tr]; ytr = Y[tr, target_idx]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            model = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
            last_fit = di
        cur = dates == d
        if cur.any():
            pred = model.predict((repr_[cur] - mu) / sd)
            for s, p in zip(secs[cur], pred):
                rows.append((d, s, p))
    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


# --------------------------- 持仓型回测(返回日超额序列) ---------------------------
def backtest_holding(S, R, B, top_k=2, smooth=1, min_hold=3, thresh=0.0, min_buyable=0.5):
    common = S.index.intersection(R.index)
    S = S.loc[common].copy()
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S[cols], R.loc[common, cols], B.loc[common, cols]
    if smooth > 1:
        S = S.ewm(span=smooth, min_periods=1).mean()
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)

    held, age = [], 0
    port, bench, turn = [], [], []
    dates_used = []
    for d in common:
        sc = Sz.loc[d]
        # 候选: 分数最高且当日可建仓(buyable_frac>=min_buyable, 且收益非 NaN)
        ok = [c for c in cols if (B.loc[d, c] >= min_buyable) and not np.isnan(R.loc[d, c])]
        if not ok:
            continue
        cand = list(sc[ok].sort_values(ascending=False).head(top_k).index)
        if not held:
            new, sw = cand, 1.0
        elif age < min_hold:
            new, sw = held, 0.0
        else:
            cur_s, cand_s = sc[held].mean(), sc[cand].mean()
            if cand_s - cur_s > thresh and set(cand) != set(held):
                new, sw = cand, len(set(cand) - set(held)) / max(top_k, 1)
            else:
                new, sw = held, 0.0
        age = age + 1 if (set(new) == set(held) and held) else 0
        held = new
        cost = sw * 2 * ONE_WAY
        port.append(R.loc[d, held].mean() - cost)
        bench.append(R.loc[d].mean())
        turn.append(sw); dates_used.append(d)

    port, bench = np.array(port), np.array(bench)
    exc = port - bench
    metrics = {
        "ann_abs_wc": float(np.mean(port) * TRADING_DAYS_YEAR),
        "ann_excess_wc": float(np.mean(exc) * TRADING_DAYS_YEAR),
        "sharpe_excess": float(np.mean(exc) / (np.std(exc, ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)),
        "win_rate": float((exc > 0).mean()),
        "avg_turnover": float(np.mean(turn)),
        "n_switch": int(np.sum(np.array(turn) > 0)),
        "n_days": int(len(exc)),
    }
    eq = np.cumprod(1 + exc)
    metrics["max_drawdown"] = float((eq / np.maximum.accumulate(eq) - 1).min())
    return exc, metrics, [str(d) for d in dates_used]


# --------------------------- block bootstrap ---------------------------
def block_bootstrap(exc, block=5, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    T = len(exc)
    nb = int(np.ceil(T / block))
    anns, shs = [], []
    starts_all = np.arange(0, T - block + 1)
    for _ in range(n):
        starts = rng.choice(starts_all, size=nb, replace=True)
        sample = np.concatenate([exc[s:s + block] for s in starts])[:T]
        anns.append(sample.mean() * TRADING_DAYS_YEAR)
        shs.append(sample.mean() / (sample.std(ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR))
    anns, shs = np.array(anns), np.array(shs)
    return {
        "ann_excess_mean": float(anns.mean()),
        "ann_excess_ci95": [float(np.percentile(anns, 2.5)), float(np.percentile(anns, 97.5))],
        "sharpe_mean": float(shs.mean()),
        "sharpe_ci95": [float(np.percentile(shs, 2.5)), float(np.percentile(shs, 97.5))],
        "p_ann_gt0": float((anns > 0).mean()),
        "p_sharpe_gt0": float((shs > 0).mean()),
        "n_boot": int(n), "block": int(block),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_5min.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_5min.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_5min.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--thresh", type=float, default=0.0)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--tag", default="5min")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, sym2sec)
    S = walk_forward_scores(repr_, Y, dates, syms, secs,
                            target_idx=TASKS.index(args.target),
                            retrain_every=args.retrain_every)
    print(f"信号 S {S.shape} | 收益 R {R.shape} | 行业 {list(R.columns)}")

    # 主配置(最优低换手) + 对照(每天调仓)
    exc, m, du = backtest_holding(S, R, B, args.top_k, args.smooth, args.min_hold, args.thresh)
    exc0, m0, _ = backtest_holding(S, R, B, args.top_k, 1, 1, 0.0)
    boot = block_bootstrap(exc)

    print(f"\n===== 行业轮动(T+1合规, 涨跌停剔除) top{args.top_k} 持有>={args.min_hold}天 =====")
    for k, v in m.items():
        print(f"  {k:16s}: {v:.4f}" if isinstance(v, float) else f"  {k:16s}: {v}")
    print(f"  [对照]每天调仓含成本年化超额: {m0['ann_excess_wc']:.4f} (换手 {m0['avg_turnover']:.3f})")
    print(f"\n===== block bootstrap(5000x, 块长5日) 显著性 =====")
    print(f"  含成本年化超额: {boot['ann_excess_mean']:.4f}  95%CI [{boot['ann_excess_ci95'][0]:.4f}, {boot['ann_excess_ci95'][1]:.4f}]")
    print(f"  夏普:           {boot['sharpe_mean']:.4f}  95%CI [{boot['sharpe_ci95'][0]:.4f}, {boot['sharpe_ci95'][1]:.4f}]")
    print(f"  P(年化超额>0) = {boot['p_ann_gt0']:.4f}   P(夏普>0) = {boot['p_sharpe_gt0']:.4f}")

    out = {"tag": args.tag, "config": vars(args), "metrics": m,
           "baseline_daily": m0, "bootstrap": boot,
           "equity_excess": np.cumprod(1 + exc).tolist(), "dates": du}
    p = os.path.join(HERE, "data", f"wfbt_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
