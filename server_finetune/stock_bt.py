"""个股截面回测共享工具: EWMA 平滑 + 逐日净收益序列(供 A 稳健性 / D 中性化 / 成本容量复用)。
换手按持仓「股票代码」集合跨日变化计算。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_YEAR = 242


def ann_sharpe(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / (sd + 1e-12) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 and sd > 0 else 0.0


def smooth_score(sig: pd.DataFrame, span: int) -> pd.DataFrame:
    if span and span > 0:
        sig = sig.sort_values(["symbol", "date"]).copy()
        sig["score"] = sig.groupby("symbol")["score"].transform(
            lambda s: s.ewm(span=span, min_periods=1).mean())
    return sig


def daily_series(sig: pd.DataFrame, side: str, decile: float, cost_bps: float):
    """side: 'ls'(多空) 或 'lo'(多头超额)。返回 (dates_list, net_array)。"""
    cost = cost_bps / 1e4
    df = sig[["date", "symbol", "score", "ret_pm"]].copy()
    prev_long, prev_short = set(), set()
    out, du = [], []
    for d, g in df.groupby("date"):
        if len(g) < 20:
            continue
        nk = max(1, int(round(len(g) * decile)))
        gs = g.sort_values("score", ascending=False)
        longs = set(gs.head(nk)["symbol"]); shorts = set(gs.tail(nk)["symbol"])
        bench = g["ret_pm"].mean()
        long_ret = gs.head(nk)["ret_pm"].mean(); short_ret = gs.tail(nk)["ret_pm"].mean()
        lt = 1 - len(longs & prev_long) / max(len(longs), 1)
        stt = 1 - len(shorts & prev_short) / max(len(shorts), 1)
        if side == "lo":
            out.append((long_ret - bench) - lt * 2 * cost)
        else:
            out.append((long_ret - short_ret) - (lt + stt) * 2 * cost)
        du.append(d)
        prev_long, prev_short = longs, shorts
    return du, np.asarray(out, float)
