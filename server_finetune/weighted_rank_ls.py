"""P0 架构优化 A+B: 流动性加权篮子/聚合 + 学习排序(LTR 代理) + 多空风险加权组合。

复用已落盘的冻结编码器表征(repr 不变), 只改三处架构:
  A1 流动性加权: 行业篮子收益 & 个股->行业信号聚合, 由「等权」改为「按 20 日成交额(ADV)加权」,
     使股票篮子≈市值/流动性加权指数(直击 378->1456 等权小盘稀释、双口径迁移错配两大病灶)。
  A2 学习排序(LTR 代理): 回归目标按日做横截面分位 rank 变换, 直接优化「相对强弱排序」(top-k 选择真正需要的),
     而非点估计收益。
  B  多空 + 风险加权: 选最强 k 个行业做多、最弱 k 个做空(市场中性), 行业内/腿内可按逆波动(风险平价)配权,
     提升超额信噪比, 冲 CI 下界过 0。

对比配置(信号统一用三标签加权融合 0.2/0.3/0.5, top_k=3, min_hold=3):
  eq_long       等权篮子 · 纯多头 top-k        (复现 v2 基线)
  liq_long      流动性加权 · 纯多头
  liqrank_long  流动性加权 + rank目标 · 纯多头
  eq_ls         等权 · 多空
  liq_ls        流动性加权 · 多空
  liq_ls_rp     流动性加权 · 多空 · 逆波动风险平价

用法:
  python weighted_rank_ls.py --repr data/repr_etf_zs_v2.npz \
      --merged data/ashare_etf_5min_v2.parquet --labels data/labels_etf_5min_v2.parquet --tag etf_v2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import walk_forward_bootstrap as wfb

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["ret_pm", "style_mom", "sector_rot"]
NOON_START = "13:00"
TRADING_DAYS_YEAR = 242
ONE_WAY = 0.0005
EPS = 1e-12


# --------------------------- 流动性加权行业收益 + ADV 面板 ---------------------------
def build_weighted(merged: pd.DataFrame, sym2sec: dict, adv_win: int = 20):
    """返回 (R_eq, R_liq, B, adv)。
    R_eq 等权篮子收益; R_liq 按 ADV 加权篮子收益; B 可建仓占比; adv: (symbol,date)->ADV。"""
    m = merged.copy()
    m["timestamps"] = pd.to_datetime(m["timestamps"])
    m["date"] = m["timestamps"].dt.date
    m["hm"] = m["timestamps"].dt.strftime("%H:%M")

    # 日成交额 (上午+下午所有 bar 之和) -> 20 日滚动 ADV(shift(1) 防泄露)
    amt = m.groupby(["symbol", "date"])["amount"].sum().rename("amt").reset_index()
    amt = amt.sort_values(["symbol", "date"])
    amt["adv"] = amt.groupby("symbol")["amt"].transform(
        lambda s: s.shift(1).rolling(adv_win, min_periods=5).mean())

    noon = m[m["hm"] >= NOON_START].sort_values("timestamps")
    noon_open = noon.groupby(["symbol", "date"]).first()["open"].rename("noon_open")
    day_close = m.sort_values("timestamps").groupby(["symbol", "date"]).last()["close"].rename("day_close")
    px = pd.concat([noon_open, day_close], axis=1).reset_index()
    px["sector"] = px["symbol"].map(sym2sec)
    px = px.dropna(subset=["sector"]).sort_values(["symbol", "date"])
    px["prev_close"] = px.groupby("symbol")["day_close"].shift(1)
    px["ret"] = px.groupby("symbol")["noon_open"].pct_change().shift(-1)
    px["limit"] = px["symbol"].map(wfb.limit_pct)
    px["gap"] = (px["noon_open"] - px["prev_close"]) / px["prev_close"]
    px["buyable"] = px["gap"] < (0.97 * px["limit"])
    px = px.merge(amt[["symbol", "date", "adv"]], on=["symbol", "date"], how="left")
    px = px.dropna(subset=["ret", "prev_close"])
    px["adv"] = px["adv"].fillna(px["adv"].median())

    buy = px[px["buyable"]].copy()
    R_eq = buy.groupby(["date", "sector"])["ret"].mean().unstack("sector").sort_index()

    def wmean(g):
        w = g["adv"].clip(lower=0) + EPS
        return np.average(g["ret"], weights=w)
    R_liq = (buy.groupby(["date", "sector"])[["ret", "adv"]].apply(wmean)
             .unstack("sector").sort_index().reindex_like(R_eq))

    cnt_all = px.groupby(["date", "sector"]).size().unstack("sector").sort_index()
    cnt_buy = buy.groupby(["date", "sector"]).size().unstack("sector").reindex_like(cnt_all)
    B = (cnt_buy / cnt_all).reindex_like(R_eq).fillna(0.0)
    adv = px.set_index(["symbol", "date"])["adv"]
    return R_eq, R_liq, B, adv


# --------------------------- walk-forward 预测(可加权聚合 / rank 目标) ---------------------------
def wf_pred(repr_, y, dates, syms, secs, adv=None, rank=False,
            train_min=120, retrain_every=20, alpha=10.0):
    from sklearn.linear_model import Ridge
    uniq = np.array(sorted(np.unique(dates)))
    y = y.astype(float).copy()
    if rank:  # 横截面分位 rank 变换 (LTR 代理), 居中到 [-0.5,0.5]
        df = pd.DataFrame({"d": dates, "y": y})
        y = df.groupby("d")["y"].transform(
            lambda s: s.rank(pct=True) - 0.5 if s.notna().sum() > 1 else s * 0).to_numpy()
    rows = []
    est = mu = sd = None
    last = -10**9
    advv = adv.reindex(list(zip(syms, dates))).to_numpy() if adv is not None else None
    for di, d in enumerate(uniq):
        if di < train_min:
            continue
        if est is None or (di - last) >= retrain_every:
            tr = np.isin(dates, uniq[:di]) & np.isfinite(y)
            X, yy = repr_[tr], y[tr]
            mu, sd = X.mean(0), X.std(0) + 1e-8
            est = Ridge(alpha=alpha).fit((X - mu) / sd, yy)
            last = di
        cur = dates == d
        if cur.any():
            pred = est.predict((repr_[cur] - mu) / sd)
            ss = secs[cur]
            ww = advv[cur] if advv is not None else np.ones(cur.sum())
            for s, p, w in zip(ss, pred, ww):
                rows.append((d, s, p, (w if np.isfinite(w) and w > 0 else 0.0)))
    df = pd.DataFrame(rows, columns=["date", "sector", "score", "w"])
    if adv is not None:
        df["w"] = df["w"] + EPS
        g = df.groupby(["date", "sector"])[["score", "w"]].apply(lambda x: np.average(x["score"], weights=x["w"]))
        return g.unstack("sector").sort_index()
    return df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()


def zdaily(S):
    return S.sub(S.mean(1), axis=0).div(S.std(1).replace(0, np.nan), axis=0).fillna(0.0)


# --------------------------- 多空 / 风险加权回测 ---------------------------
def backtest(S, R, B, top_k=3, min_hold=3, mode="long", riskparity=False, min_buyable=0.5):
    common = S.index.intersection(R.index)
    cols = [c for c in S.columns if c in R.columns]
    S, R, B = S.loc[common, cols], R.loc[common, cols], B.loc[common, cols]
    Sz = zdaily(S)
    vol = R.rolling(20, min_periods=5).std().shift(1) if riskparity else None

    def legw(sectors, d):
        if riskparity and vol is not None:
            iv = np.array([1.0 / (vol.loc[d, c] + 1e-6) if np.isfinite(vol.loc[d, c]) else 1.0 for c in sectors])
            iv = iv / iv.sum()
            return dict(zip(sectors, iv))
        return {c: 1.0 / len(sectors) for c in sectors}

    def leg_ret(sectors, d, w):
        """对持有行业里当天 R 有限的子集计权重收益(NaN 自动剔除并重归一化)。"""
        vals = [(w[c], R.loc[d, c]) for c in sectors if np.isfinite(R.loc[d, c])]
        tw = sum(x[0] for x in vals)
        if tw <= 0:
            return 0.0
        return sum(x[0] * x[1] for x in vals) / tw

    held_l, held_s, age = [], [], 0
    rets, turn = [], []
    for d in common:
        sc = Sz.loc[d]
        ok = [c for c in cols if (B.loc[d, c] >= min_buyable) and np.isfinite(R.loc[d, c])]
        need = (2 * top_k) if mode == "ls" else top_k
        if len(ok) < need:
            if not held_l:
                continue
        ranked = sc[ok].sort_values(ascending=False)
        cand_l = list(ranked.head(top_k).index)
        cand_s = list(ranked.tail(top_k).index) if mode == "ls" else []
        if not held_l:
            new_l, new_s, sw = cand_l, cand_s, 1.0
        elif age < min_hold:
            new_l, new_s, sw = held_l, held_s, 0.0
        else:
            chg = (set(cand_l) != set(held_l)) or (set(cand_s) != set(held_s))
            if chg:
                d_l = len(set(cand_l) - set(held_l)) / max(top_k, 1)
                d_s = len(set(cand_s) - set(held_s)) / max(top_k, 1) if mode == "ls" else 0.0
                new_l, new_s, sw = cand_l, cand_s, (d_l + d_s) / (2 if mode == "ls" else 1)
            else:
                new_l, new_s, sw = held_l, held_s, 0.0
        age = age + 1 if (set(new_l) == set(held_l) and set(new_s) == set(held_s) and held_l) else 0
        held_l, held_s = new_l, new_s
        wl = legw(held_l, d)
        r_long = leg_ret(held_l, d, wl)
        legs = 2 if mode == "ls" else 1
        cost = sw * legs * 2 * ONE_WAY
        if mode == "ls" and held_s:
            ws = legw(held_s, d)
            r_short = leg_ret(held_s, d, ws)
            rets.append(r_long - r_short - cost)
        else:
            bench = R.loc[d].mean()
            rets.append(r_long - bench - cost)
        turn.append(sw)
    exc = np.array(rets)
    m = {"ann_excess_wc": float(exc.mean() * TRADING_DAYS_YEAR),
         "sharpe": float(exc.mean() / (exc.std(ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)),
         "win_rate": float((exc > 0).mean()), "turnover": float(np.mean(turn)), "n_days": int(len(exc))}
    return exc, m


def evaluate(S, R, B, tag, mode, riskparity, top_k, min_hold):
    exc, m = backtest(S, R, B, top_k, min_hold, mode, riskparity)
    boot = wfb.block_bootstrap(exc, block=5, n=5000)
    return {"tag": tag, "ann_excess_wc": m["ann_excess_wc"], "sharpe": m["sharpe"],
            "win_rate": m["win_rate"], "turnover": m["turnover"], "n_days": m["n_days"],
            "boot_ann": boot["ann_excess_mean"], "boot_ci": boot["ann_excess_ci95"], "p_gt0": boot["p_ann_gt0"]}


def signal(repr_, Y, dates, syms, secs, adv, rank):
    Sr = {t: zdaily(wf_pred(repr_, Y[:, i], dates, syms, secs, adv=adv, rank=rank))
          for i, t in enumerate(TASKS)}
    return zdaily(0.2 * Sr["ret_pm"] + 0.3 * Sr["style_mom"] + 0.5 * Sr["sector_rot"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min_v2.parquet"))
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--tag", default="etf_v2")
    args = ap.parse_args()

    z = np.load(args.repr, allow_pickle=True)
    repr_, Y = z["repr"], z["Y"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    merged = pd.read_parquet(args.merged)
    R_eq, R_liq, B, adv = build_weighted(merged, sym2sec)
    print(f"行业 {list(R_eq.columns)}  R_eq {R_eq.shape}  R_liq {R_liq.shape}")

    S_eq = signal(repr_, Y, dates, syms, secs, adv=None, rank=False)
    S_liq = signal(repr_, Y, dates, syms, secs, adv=adv, rank=False)
    S_liqrank = signal(repr_, Y, dates, syms, secs, adv=adv, rank=True)

    results = [
        evaluate(S_eq, R_eq, B, "eq_long", "long", False, args.top_k, args.min_hold),
        evaluate(S_liq, R_liq, B, "liq_long", "long", False, args.top_k, args.min_hold),
        evaluate(S_liqrank, R_liq, B, "liqrank_long", "long", False, args.top_k, args.min_hold),
        evaluate(S_eq, R_eq, B, "eq_ls", "ls", False, args.top_k, args.min_hold),
        evaluate(S_liq, R_liq, B, "liq_ls", "ls", False, args.top_k, args.min_hold),
        evaluate(S_liqrank, R_liq, B, "liq_ls_rp", "ls", True, args.top_k, args.min_hold),
    ]
    df = pd.DataFrame(results)
    pd.set_option("display.width", 220)
    print(f"\n===== A+B 架构优化 (信号=三标签加权融合, top{args.top_k} 持有>={args.min_hold}天) =====")
    print(df[["tag", "ann_excess_wc", "sharpe", "win_rate", "turnover", "p_gt0", "boot_ci"]].to_string(index=False))
    out = os.path.join(HERE, "data", f"wrls_{args.tag}.json")
    json.dump(results, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
