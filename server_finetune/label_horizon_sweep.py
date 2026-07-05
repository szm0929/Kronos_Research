"""P2 标签视野/波动调整重构: 复用 v2 的上午编码表征(repr 不变), 只替换回归目标 Y,
看「隔日/多日/波动调整」的 sector_rot 目标能否把 v2 的 bootstrap CI 下界顶过 0。

动机:
  - 现标签是「上午 -> 当日下午(13:00->15:00)」的 ret_pm/style_mom/sector_rot;
  - 但真实交易是 13:00 -> 次日 13:00(且 min_hold=3 -> 平均持有 ~3 天),
    当日下午目标与真正持有的隔日/多日窗口错配。
  - 表征(832 维上午编码)与标签解耦, 故无需 GPU 重编码: 用 v2 价格重算多种持有期目标,
    对齐到 repr 的 (symbol,date) 行, 重训轻量头 + 同口径 walk-forward/bootstrap 回测。

目标族(均为「行业轮动 = sector 均值 - 全截面均值」形式, 配 ret/style 三标签加权融合 0.2/0.3/0.5):
  base_pm : 当日下午 13:00->15:00 (复现 v2 基线)
  h1      : 13:00(t) -> 13:00(t+1) 真实持有 1 日
  h2 / h3 : 13:00(t) -> 13:00(t+2 / t+3) 多日持有
  h1_va / h2_va : 上述持有收益 / 个券 20 日滚动波动 (波动调整, 风险加权轮动)

交易/收益/涨跌停: 全部用 build_sector_returns(v2 parquet) 的 11 核心 ETF 行业, top-3 持有>=3天。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb

HERE = os.path.dirname(os.path.abspath(__file__))
NOON_START = "13:00"
EPS = 1e-8


def wf_pred(repr_, y, dates, secs, train_min=120, retrain_every=20, alpha=10.0):
    """walk-forward 预测目标 y(可含 NaN, 训练时剔除), 行业聚合 -> [date,sector] 打分。"""
    from sklearn.linear_model import Ridge
    uniq = np.array(sorted(np.unique(dates)))
    rows = []
    est = mu = sd = None
    last = -10**9
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        if est is None or (di - last) >= retrain_every:
            tr = np.isin(dates, uniq[:di]) & np.isfinite(y)
            X, yy = repr_[tr], y[tr]
            mu, sd = X.mean(0), X.std(0) + EPS
            est = Ridge(alpha=alpha).fit((X - mu) / sd, yy)
            last = di
        cur = dates == d
        if cur.any():
            pred = est.predict((repr_[cur] - mu) / sd)
            for s, p in zip(secs[cur], pred):
                rows.append((d, s, p))
    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


def zdaily(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


def build_price_panel(merged, sym2sec):
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    noon = merged[merged["hm"] >= NOON_START].sort_values("timestamps")
    noon_open = noon.groupby(["symbol", "date"]).first()["open"].rename("noon_open")
    day_close = merged.sort_values("timestamps").groupby(["symbol", "date"]).last()["close"].rename("day_close")
    px = pd.concat([noon_open, day_close], axis=1).reset_index().sort_values(["symbol", "date"])
    px["sector"] = px["symbol"].map(sym2sec)
    px = px.dropna(subset=["sector"])
    px["ret_pm"] = px["day_close"] / px["noon_open"] - 1.0
    for h in (1, 2, 3):
        px[f"ret_h{h}"] = px.groupby("symbol")["noon_open"].shift(-h) / px["noon_open"] - 1.0
    # 个券 20 日滚动波动(用已实现 1 日持有收益, shift(1) 防泄露)
    px["vol20"] = px.groupby("symbol")["ret_h1"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).std())
    px["ret_h1_va"] = px["ret_h1"] / (px["vol20"] + EPS)
    px["ret_h2_va"] = px["ret_h2"] / (px["vol20"] + EPS)
    return px


def three_targets(px, retcol):
    """由某持有收益列构造 (ret, style_mom, sector_rot) 三目标, 按 (symbol,date) 返回。"""
    d = px.dropna(subset=[retcol]).copy()
    gmean = d.groupby("date")[retcol].transform("mean")
    smean = d.groupby(["date", "sector"])[retcol].transform("mean")
    return pd.DataFrame({"symbol": d["symbol"], "date": d["date"],
                         "t_ret": d[retcol], "t_style": d[retcol] - gmean,
                         "t_sec": smean - gmean})


def align_Y(tf, syms_r, dates_r):
    base = pd.DataFrame({"symbol": syms_r, "date": dates_r})
    m = base.merge(tf, on=["symbol", "date"], how="left")
    return m[["t_ret", "t_style", "t_sec"]].to_numpy(dtype=float)


def evaluate(S, R, B, tag, top_k, min_hold):
    exc, m, _ = wfb.backtest_holding(S, R, B, top_k=top_k, smooth=1, min_hold=min_hold, thresh=0.0)
    boot = wfb.block_bootstrap(exc, block=5, n=5000)
    return {"tag": tag, "ann_excess_wc": m["ann_excess_wc"], "sharpe": m["sharpe_excess"],
            "win_rate": m["win_rate"], "turnover": m["avg_turnover"], "n_days": m["n_days"],
            "boot_ann": boot["ann_excess_mean"], "boot_ci": boot["ann_excess_ci95"],
            "p_gt0": boot["p_ann_gt0"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_ = z["repr"]
    dates_r = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms_r, secs_r = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms_r, secs_r))

    merged = pd.read_parquet(args.merged)
    R, B = wfb.build_sector_returns(merged, sym2sec)
    px = build_price_panel(merged, sym2sec)
    print(f"行业 {list(R.columns)}  repr 行 {len(repr_)}")

    configs = [("base_pm", "ret_pm"), ("h1", "ret_h1"), ("h2", "ret_h2"), ("h3", "ret_h3"),
               ("h1_va", "ret_h1_va"), ("h2_va", "ret_h2_va")]
    results = []
    for name, retcol in configs:
        tf = three_targets(px, retcol)
        Y = align_Y(tf, syms_r, dates_r)
        Sret = zdaily(wf_pred(repr_, Y[:, 0], dates_r, secs_r))
        Ssty = zdaily(wf_pred(repr_, Y[:, 1], dates_r, secs_r))
        Ssec = zdaily(wf_pred(repr_, Y[:, 2], dates_r, secs_r))
        fw = zdaily(0.2 * Sret + 0.3 * Ssty + 0.5 * Ssec)
        results.append(evaluate(fw, R, B, f"{name}_weighted", args.top_k, args.min_hold))
        results.append(evaluate(Ssec, R, B, f"{name}_sectoronly", args.top_k, args.min_hold))

    df = pd.DataFrame(results)
    pd.set_option("display.width", 220)
    print(f"\n===== 标签视野/波动调整 sweep (repr 固定=v2 上午编码, top{args.top_k} 持有>={args.min_hold}天) =====")
    print(df[["tag", "ann_excess_wc", "sharpe", "win_rate", "p_gt0", "boot_ci"]].to_string(index=False))
    out = os.path.join(HERE, "data", f"labelsweep_{args.tag}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
