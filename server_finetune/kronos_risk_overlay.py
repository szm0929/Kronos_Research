"""#6 Kronos 波动/regime 风险叠加(对 Kronos 公平的用法): 不做 alpha, 做风险择时。
Kronos 晨间特征 -> walk-forward 预测当日截面离散度(市场波动代理) -> 对 TF 赢家信号做波动目标暴露调节。
对照: 裸 TF / 朴素 EWMA 波动目标 / Kronos 波动目标 / Kronos 置信度 regime 门控。
关键问题: Kronos 是否比朴素 EWMA 更会预测波动(净夏普/回撤更优)。

用法:
  python kronos_risk_overlay.py --repr data/repr_market_bs.npz --tf data/benchsig_market_bs_d64L2_s8.parquet \
      --merged data/ashare_market_5min_bs.parquet --cost-bps 5 --tag market_bs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from walk_forward_bootstrap import build_sector_returns, block_bootstrap

TRADING_DAYS_YEAR = 242


def _ann_sharpe(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 and sd > 0 else 0.0


def max_dd(net):
    eq = np.cumprod(1 + np.asarray(net, float))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def daily_z(S):
    return S.sub(S.mean(1), axis=0).div(S.std(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def strat_series(S_tf, R, cost):
    """TF z-中性组合日收益: 权重 w=z(S)/sum|z|, 毛收益 + 基础换手。返回 gross(arr), turn(arr), idx(dates)。"""
    common = S_tf.index.intersection(R.index)
    cols = [c for c in S_tf.columns if c in R.columns]
    Z = daily_z(S_tf.loc[common, cols])
    W = Z.div(Z.abs().sum(1).replace(0, np.nan), axis=0).fillna(0.0)
    Rv = R.loc[common, cols].fillna(0.0)
    gross = (W * Rv).sum(1).values
    turn = W.diff().abs().sum(1).fillna(W.abs().sum(1)).values
    return gross, turn, list(common), W


def overlay_eval(name, e, gross, turn, cost, out):
    e = np.clip(np.asarray(e, float), 0.3, 2.5)
    e_prev = np.concatenate([[1.0], e[:-1]])
    net = e * gross - cost * (e * turn + np.abs(e - e_prev) * 0.0)  # 暴露缩放的换手成本
    bb = block_bootstrap(net)
    out[name] = {"net_sharpe": _ann_sharpe(net), "net_ann": float(net.mean() * TRADING_DAYS_YEAR),
                 "max_dd": max_dd(net), "ci_lo": bb["ann_excess_ci95"][0], "p_gt0": bb["p_ann_gt0"]}
    print(f"[{name:16s}] netSh={out[name]['net_sharpe']:+.2f} netAnn={out[name]['net_ann']:+.4f} "
          f"MDD={out[name]['max_dd']:+.3f} CIlo={out[name]['ci_lo']:+.3f} P>0={out[name]['p_gt0']:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--train-min", type=int, default=250)
    ap.add_argument("--retrain-every", type=int, default=40)
    ap.add_argument("--tag", default="market_bs")
    args = ap.parse_args()
    cost = args.cost_bps / 1e4

    z = np.load(args.repr, allow_pickle=True)
    repr_ = z["repr"].astype(np.float32)
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms = z["syms"].astype(str); secs = z["secs"].astype(str)
    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, dict(zip(syms, secs)))
    tf = pd.read_parquet(args.tf); tf["date"] = pd.to_datetime(tf["date"]).dt.date
    S_tf = tf.pivot_table(index="date", columns="sector", values="score").sort_index()

    gross, turn, idx, W = strat_series(S_tf, R, cost)
    idx = np.array(idx)
    # 当日截面离散度(市场波动代理): sector 收益的截面 std
    disp = R.reindex(idx)[list(S_tf.columns.intersection(R.columns))].std(axis=1).values

    # Kronos 晨间日聚合特征(均值) + 不确定性代理(特征范数) 对齐到 idx
    df = pd.DataFrame(repr_)
    df["date"] = dates
    Fday = df.groupby("date").mean()
    Fday = Fday.reindex(idx).ffill().fillna(0.0).values  # (D, 832)
    conf = pd.Series(np.linalg.norm(repr_, axis=1), index=dates).groupby(level=0).mean().reindex(idx).values

    D = len(idx)
    # walk-forward ridge: Kronos 特征 -> 当日离散度
    from sklearn.linear_model import Ridge
    pred_disp = np.full(D, np.nan)
    model = None; last = -10**9
    for i in range(D):
        if i < args.train_min:
            continue
        if model is None or (i - last) >= args.retrain_every:
            Xtr = Fday[:i]; ytr = disp[:i]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
            model = Ridge(alpha=50.0).fit((Xtr - mu) / sd, ytr); last = i; MU, SD = mu, sd
        pred_disp[i] = model.predict(((Fday[i] - MU) / SD)[None])[0]

    # EWMA 波动(基线): 用过去毛收益 vol
    g = pd.Series(gross)
    ewma_vol = g.shift(1).ewm(span=20, min_periods=5).std().fillna(g.std()).values

    valid = ~np.isnan(pred_disp)
    tgt_k = np.nanmedian(pred_disp[valid])
    tgt_e = np.nanmedian(ewma_vol[valid])
    # 只在有预测的段比较(去掉暖启动)
    sl = valid
    G, T = gross[sl], turn[sl]
    out = {"tag": args.tag, "cost_bps": args.cost_bps, "n_days": int(sl.sum()), "overlays": {}}
    overlay_eval("raw", np.ones(sl.sum()), G, T, cost, out["overlays"])
    overlay_eval("ewma_voltarget", tgt_e / np.maximum(ewma_vol[sl], 1e-6), G, T, cost, out["overlays"])
    overlay_eval("kronos_voltarget", tgt_k / np.maximum(pred_disp[sl], 1e-6), G, T, cost, out["overlays"])
    cz = pd.Series(conf[sl]).rank(pct=True).values
    overlay_eval("kronos_regimegate", (1.3 - 0.6 * cz), G, T, cost, out["overlays"])  # 高不确定性(高范数)->降暴露

    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                    f"riskoverlay_{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
    print(f"已保存 riskoverlay_{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
