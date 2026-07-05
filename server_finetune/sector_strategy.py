"""行业轮动「持仓型」策略 — walk-forward 样本外 + 降换手 + 按实际换手计成本。

与早期「日内每天强制开平」不同, 本脚本做真正的持仓型轮动, 使降换手真正省成本:

  信号 S[date, sector]
    用「微调 predictor 编码器表征(repr_enc95.npz)」做 walk-forward(扩展窗口, 每 N 天重训
    轻量 Ridge 头)预测个股 sector_rot, 行业内聚合 -> 行业相对强弱分数。全程样本外。

  收益 R[date, sector]
    行业篮子(成分股等权)按每日 13:00 锚点的连续日度收益: 13:00(t) -> 13:00(t+1)。
    持有 t 日选中的行业, 赚 R[t]; 不换仓则跨日持有、无成本; 只有换仓日才计成本。

  降换手三开关
    --smooth   信号 EMA 平滑(span)
    --min-hold 选中行业最少持有天数
    --thresh   候选行业需比持仓行业强出该阈值(标准化分数)才换

  成本: 每次换仓 cost = (换出行业数/top_k) * 2 * one_way (卖旧+买新)。

用法:
  # 单组
  python sector_strategy.py --repr data/repr_enc95.npz --merged data/ashare_minute.parquet \
      --top-k 2 --smooth 3 --min-hold 3 --thresh 0.3
  # 参数扫描(找含成本最优 / 低换手)
  python sector_strategy.py --repr ... --merged ... --scan
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRADING_DAYS_YEAR = 242
ONE_WAY = 0.0005
TASKS = ["ret_pm", "style_mom", "sector_rot"]


# --------------------------- 收益矩阵 ---------------------------
def build_sector_returns(merged: pd.DataFrame, sym2sec: dict) -> pd.DataFrame:
    """行业篮子按 13:00 锚点的连续日度收益: 返回 DataFrame[index=date, columns=sector]。"""
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")

    # 每股每日 13:00 价 (取 >=13:00 的首根)
    noon = merged[merged["hm"] >= "13:00"].sort_values("timestamps")
    px = noon.groupby(["symbol", "date"]).first()["open"].reset_index()
    px["sector"] = px["symbol"].map(sym2sec)
    px = px.dropna(subset=["sector"])

    # 个股 13:00->次日13:00 收益
    px = px.sort_values(["symbol", "date"])
    px["ret"] = px.groupby("symbol")["open"].pct_change().shift(-1)  # t 行存 t->t+1
    px = px.dropna(subset=["ret"])

    # 行业等权
    R = px.groupby(["date", "sector"])["ret"].mean().unstack("sector").sort_index()
    return R


# --------------------------- walk-forward 信号 ---------------------------
def walk_forward_scores(repr_, Y, dates, syms, secs, target_idx=2,
                        train_min=40, retrain_every=5, alpha=10.0):
    """扩展窗口 Ridge 预测个股 target(sector_rot), 行业聚合 -> S[date, sector]。全样本外。"""
    from sklearn.linear_model import Ridge

    uniq = np.array(sorted(np.unique(dates)))
    rows = []  # (date, sector, score)
    last_fit_end = -1
    model = None
    mu = sd = None
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        # 每 retrain_every 天用 [0, di) 全历史重训
        if model is None or (di - last_fit_end) >= retrain_every:
            tr = np.isin(dates, uniq[:di])
            Xtr = repr_[tr]
            ytr = Y[tr, target_idx]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            model = Ridge(alpha=alpha)
            model.fit((Xtr - mu) / sd, ytr)
            last_fit_end = di
        cur = dates == d
        if not cur.any():
            continue
        pred = model.predict((repr_[cur] - mu) / sd)
        for s, p in zip(secs[cur], pred):
            rows.append((d, s, p))
    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    S = df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()
    return S


# --------------------------- 持仓型回测 ---------------------------
def backtest(S: pd.DataFrame, R: pd.DataFrame, top_k=2, smooth=1,
             min_hold=1, thresh=0.0):
    common = S.index.intersection(R.index)
    S = S.loc[common].copy()
    R = R.loc[common, [c for c in S.columns if c in R.columns]].copy()
    sectors = list(R.columns)
    S = S[sectors]

    if smooth > 1:
        S = S.ewm(span=smooth, min_periods=1).mean()
    # 每日标准化分数 (用于阈值的横截面可比)
    Sz = S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)

    held: list[str] = []
    hold_age = 0
    port, bench, turn = [], [], []
    n_switch = 0
    for d in common:
        sc = Sz.loc[d]
        cand = list(sc.sort_values(ascending=False).head(top_k).index)
        if not held:
            new = cand
            switch_frac = 1.0
        else:
            # 是否允许换: 最小持有期 + 阈值改善
            if hold_age < min_hold:
                new = held
                switch_frac = 0.0
            else:
                cur_strength = sc[held].mean()
                cand_strength = sc[cand].mean()
                if cand_strength - cur_strength > thresh and set(cand) != set(held):
                    new = cand
                    switch_frac = len(set(new) - set(held)) / max(top_k, 1)
                else:
                    new = held
                    switch_frac = 0.0
        if set(new) == set(held) and held:
            hold_age += 1
        else:
            hold_age = 0
        held = new
        cost = switch_frac * 2 * ONE_WAY
        if switch_frac > 0:
            n_switch += 1
        r = R.loc[d, held].mean()
        port.append(r - cost)
        bench.append(R.loc[d].mean())
        turn.append(switch_frac)

    port = np.array(port); bench = np.array(bench)
    exc = port - bench
    ann = lambda x: float(np.mean(x) * TRADING_DAYS_YEAR)
    ir = lambda x: float(np.mean(x) / (np.std(x, ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 else 0.0
    eq = np.cumprod(1 + exc); mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {
        "ann_abs_wc": ann(port), "ann_excess_wc": ann(exc), "ir_excess": ir(exc),
        "max_drawdown": mdd, "win_rate": float((exc > 0).mean()),
        "avg_turnover": float(np.mean(turn)), "n_switch": int(n_switch),
        "n_days": int(len(port)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_enc95.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--target", default="sector_rot", choices=TASKS)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--min-hold", type=int, default=1)
    ap.add_argument("--thresh", type=float, default=0.0)
    ap.add_argument("--retrain-every", type=int, default=5)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--tag", default="prod")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    merged = pd.read_parquet(args.merged)
    R = build_sector_returns(merged, sym2sec)
    tidx = TASKS.index(args.target)
    S = walk_forward_scores(repr_, Y, dates, syms, secs, target_idx=tidx,
                            retrain_every=args.retrain_every)
    print(f"信号 S: {S.shape} | 收益 R: {R.shape} | 行业 {list(R.columns)}")

    if not args.scan:
        m = backtest(S, R, args.top_k, args.smooth, args.min_hold, args.thresh)
        print(f"\n=== 行业轮动持仓策略 (top{args.top_k} smooth{args.smooth} "
              f"hold{args.min_hold} thresh{args.thresh}) ===")
        for k, v in m.items():
            print(f"  {k:16s}: {v:.4f}" if isinstance(v, float) else f"  {k:16s}: {v}")
        json.dump(m, open(os.path.join(HERE, "data", f"strat_{args.tag}.json"), "w"),
                  indent=2, ensure_ascii=False)
        return

    grid = list(itertools.product([1, 2], [1, 3, 5], [1, 3, 5], [0.0, 0.3, 0.6]))
    rows = []
    for tk, sm, mh, th in grid:
        m = backtest(S, R, tk, sm, mh, th)
        rows.append({"top_k": tk, "smooth": sm, "min_hold": mh, "thresh": th, **m})
    res = pd.DataFrame(rows).sort_values("ann_excess_wc", ascending=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    show = res[["top_k", "smooth", "min_hold", "thresh", "ann_excess_wc",
                "ir_excess", "max_drawdown", "win_rate", "avg_turnover", "n_switch"]]
    print("\n===== 降换手参数扫描 (按含成本年化超额排序, 前12) =====")
    print(show.head(12).to_string(index=False))
    res.to_json(os.path.join(HERE, "data", f"scan_{args.tag}.json"), orient="records", indent=2)
    print(f"\n基线(每天换/top2/无平滑): ", end="")
    b = backtest(S, R, 2, 1, 1, 0.0)
    print(f"含成本年化超额 {b['ann_excess_wc']:.4f} 换手 {b['avg_turnover']:.4f}")


if __name__ == "__main__":
    main()
