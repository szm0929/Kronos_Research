"""为 RD-Agent 式 LLM 因子演化构建「可解释因子词表」: 每个(交易日·个股)一行, 含
上午微结构特征 + 赢家 TF 分数 + 个股趋势/波动 + 截面 z 变换, 供 LLM 组合成新因子。
标签 = 下午收益 ret_pm。全部特征只用「上午及之前」信息, 无未来泄漏。

用法:
  python build_factor_feats.py --merged data/ashare_market_5min_bs.parquet \
      --labels data/labels_market_5min_bs.parquet --stocksig data/stocksig_market_bs.parquet \
      --out data/factor_feats_bs.parquet
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

MORNING_START, MORNING_END = "09:30", "11:30"


def morning_features(g: pd.DataFrame) -> dict:
    g = g.sort_values("timestamps")
    o = g["open"].values.astype(float); c = g["close"].values.astype(float)
    h = g["high"].values.astype(float); lo = g["low"].values.astype(float)
    v = g["volume"].values.astype(float); a = g["amount"].values.astype(float)
    n = len(c)
    close0, closeN = c[0], c[-1]
    mom = closeN / (o[0] + 1e-9) - 1.0
    mid = n // 2
    mom_h2 = c[-1] / (c[mid] + 1e-9) - 1.0
    r = np.diff(c) / (c[:-1] + 1e-9)
    vol = float(r.std()) if len(r) > 1 else 0.0
    rng = float(np.mean((h - lo) / (c + 1e-9)))
    vwap = a.sum() / (v.sum() + 1e-9)
    vwapdev = closeN / (vwap + 1e-9) - 1.0
    skew = float(pd.Series(r).skew()) if len(r) > 3 else 0.0
    return {"mom": mom, "mom_h2": mom_h2, "vol": vol, "rng": rng, "vwapdev": vwapdev,
            "rskew": skew, "volsum": float(v.sum()), "amtlog": float(np.log1p(a.sum()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--stocksig", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("读取 merged ...", flush=True)
    m = pd.read_parquet(args.merged, columns=["symbol", "timestamps", "open", "high", "low",
                                              "close", "volume", "amount"])
    m["timestamps"] = pd.to_datetime(m["timestamps"])
    m["hm"] = m["timestamps"].dt.strftime("%H:%M")
    m["date"] = m["timestamps"].dt.strftime("%Y-%m-%d")
    m = m[(m["hm"] > MORNING_START) & (m["hm"] <= MORNING_END)]
    print(f"上午K线 {len(m)} 行, 构建微结构特征...", flush=True)

    feats = []
    for (sym, date), g in m.groupby(["symbol", "date"], sort=False):
        if len(g) < 5:
            continue
        d = morning_features(g); d["symbol"] = str(sym); d["date"] = date
        feats.append(d)
    F = pd.DataFrame(feats)
    print(f"微结构特征表 {F.shape}", flush=True)

    lab = pd.read_parquet(args.labels)
    lab["date"] = pd.to_datetime(lab["date"]).dt.strftime("%Y-%m-%d")
    lab["symbol"] = lab["symbol"].astype(str)
    F = F.merge(lab[["symbol", "date", "ret_pm", "sector"]], on=["symbol", "date"], how="inner")

    sig = pd.read_parquet(args.stocksig)
    sig["date"] = pd.to_datetime(sig["date"]).dt.strftime("%Y-%m-%d")
    sig["symbol"] = sig["symbol"].astype(str)
    F = F.merge(sig[["symbol", "date", "score"]].rename(columns={"score": "tf"}),
                on=["symbol", "date"], how="left")
    F["tf"] = F["tf"].fillna(0.0)

    # 个股趋势/波动(shift 防泄漏)
    F = F.sort_values(["symbol", "date"])
    grp = F.groupby("symbol")
    F["rev5"] = grp["ret_pm"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean()).fillna(0.0)
    F["tvol20"] = grp["ret_pm"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).std()).fillna(0.0)
    F["volz"] = grp["volsum"].transform(
        lambda s: (s - s.shift(1).rolling(20, min_periods=5).mean())
        / (s.shift(1).rolling(20, min_periods=5).std() + 1e-9)).fillna(0.0)

    # 截面 z (每日) —— 供 LLM 直接用 csz_*
    base_for_cs = ["mom", "mom_h2", "vol", "rng", "vwapdev", "rskew", "tf", "rev5", "tvol20", "volz"]
    def csz(s):
        return (s - s.mean()) / (s.std() + 1e-9)
    for col in base_for_cs:
        F["csz_" + col] = F.groupby("date")[col].transform(csz)

    F = F.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    F.to_parquet(args.out)
    print(f"已保存 {args.out}  形状 {F.shape}", flush=True)
    print("特征列:", [c for c in F.columns if c not in ("symbol", "date", "ret_pm", "sector")], flush=True)


if __name__ == "__main__":
    main()
