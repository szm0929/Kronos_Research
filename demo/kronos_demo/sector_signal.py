"""任务1: 行业风格预测 (上午 Kronos token -> 行业相对强弱轮动)。

立项书"行业风格/风格轮动"范式:
  1. 对每个交易日、每个行业, 聚合行业内成分股的"上午 token 特征"(均值) 作为行业特征。
  2. 标签: 行业"下午收益"(上午收盘->全天收盘) 的横截面排名 (6 个行业里强=1/弱=0)。
     用下午时段收益避免未来函数 (上午信息预测午后表现)。
  3. 时序切分训练 GradientBoosting, 评估行业相对强弱预测的 ACC / Rank IC。
  4. 行业轮动回测: 每日做多预测最强 top-N 行业 (行业内等权), 做空最弱 bottom-N,
     看行业多空价差的累计净值 / 年化 / 夏普 / 胜率。

依赖: cache/universe_features.parquet (由 extract_universe_features.py 生成),
该文件含每股每日: 各 token 特征 + morning_ret + afternoon_ret + symbol + date。

用法:
    python -m kronos_demo.sector_signal
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
import universe  # noqa: E402

# 上午特征 (与 style_signal 一致, 含 morning_ret)
FEATURE_COLS = [
    "s1_nunique", "s2_nunique", "s1_entropy", "s2_entropy",
    "s1_switch", "s2_switch", "s1_mean", "s1_std", "s1_last", "s1_drift",
    "morning_ret",
]

TOP_N = 2  # 行业轮动做多/做空的行业数
TRADING_DAYS_YEAR = 242


def build_sector_table() -> pd.DataFrame:
    """个股上午特征 -> 行业级面板 (date, sector) x (特征均值 + 下午收益均值)。"""
    feat_path = config.CACHE_DIR / "universe_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"{feat_path} 不存在, 请先运行 extract_universe_features.py"
        )
    df = pd.read_parquet(feat_path)
    df = df.copy()
    df["sector"] = df["symbol"].map(universe.SYMBOL_TO_SECTOR)
    df = df.dropna(subset=["sector"])

    agg = {c: "mean" for c in FEATURE_COLS if c in df.columns}
    agg["afternoon_ret"] = "mean"
    sector_tbl = df.groupby(["date", "sector"], as_index=False).agg(agg)
    return sector_tbl


def add_label(tbl: pd.DataFrame) -> pd.DataFrame:
    """每日横截面 (6 行业): 下午收益排名前半=强(1)。同时保留连续排名 pct。"""
    tbl = tbl.copy()
    tbl["rank_pct"] = tbl.groupby("date")["afternoon_ret"].rank(pct=True)
    tbl["label"] = (tbl["rank_pct"] >= 0.5).astype(int)
    return tbl


def time_split(tbl: pd.DataFrame, train_frac: float = 0.7):
    dates = np.sort(tbl["date"].unique())
    cut = dates[int(len(dates) * train_frac)]
    return tbl[tbl["date"] < cut], tbl[tbl["date"] >= cut], pd.Timestamp(cut)


def run_model(train: pd.DataFrame, test: pd.DataFrame):
    from sklearn.ensemble import GradientBoostingRegressor

    feats = [c for c in FEATURE_COLS if c in train.columns]
    reg = GradientBoostingRegressor(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )
    reg.fit(train[feats].values, train["afternoon_ret"].values)
    pred = reg.predict(test[feats].values)
    imp = pd.Series(reg.feature_importances_, index=feats).sort_values(ascending=False)
    return reg, pred, imp


def evaluate(test: pd.DataFrame, pred: np.ndarray) -> dict:
    t = test.copy()
    t["pred"] = pred
    rank_ics, hit = [], []
    for date, g in t.groupby("date"):
        if len(g) < 3:
            continue
        rank_ics.append(g["pred"].corr(g["afternoon_ret"], method="spearman"))
        # 方向命中: 预测最强的行业是否当日真实为正排名上半
        top = g.sort_values("pred").iloc[-1]
        hit.append(1 if top["rank_pct"] >= 0.5 else 0)
    return {
        "rank_ic": float(np.nanmean(rank_ics)) if rank_ics else float("nan"),
        "top_hit_rate": float(np.mean(hit)) if hit else float("nan"),
    }


def rotation_backtest(test: pd.DataFrame, pred: np.ndarray, top_n: int = TOP_N) -> pd.DataFrame:
    """行业轮动: 每日做多预测最强 top_n 行业, 做空最弱 bottom_n。"""
    t = test.copy()
    t["pred"] = pred
    daily = []
    for date, g in t.groupby("date"):
        if len(g) < 2 * top_n:
            continue
        g = g.sort_values("pred")
        short = g.iloc[:top_n]["afternoon_ret"].mean()
        long = g.iloc[-top_n:]["afternoon_ret"].mean()
        daily.append({
            "date": date,
            "ls_ret": long - short,
            "long_sectors": ",".join(g.iloc[-top_n:]["sector"]),
            "short_sectors": ",".join(g.iloc[:top_n]["sector"]),
        })
    bt = pd.DataFrame(daily).sort_values("date")
    if not bt.empty:
        bt["cum"] = (1 + bt["ls_ret"]).cumprod()
    return bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    tbl = build_sector_table()
    tbl = add_label(tbl)
    n_sectors = tbl["sector"].nunique()
    n_days = tbl["date"].nunique()
    print(f"行业面板: {len(tbl)} 行 ({n_sectors} 行业 × {n_days} 交易日)")
    print(f"行业: {[universe.SECTOR_NAMES.get(s, s) for s in sorted(tbl['sector'].unique())]}")

    train, test, cut = time_split(tbl)
    print(f"时序切分: 训练 {len(train)} (< {cut.date()}), 测试 {len(test)} (>= {cut.date()})")

    reg, pred, imp = run_model(train, test)
    metrics = evaluate(test, pred)
    print(f"\n=== 行业相对强弱预测 (测试集) ===")
    print(f"  Rank IC      = {metrics['rank_ic']:.4f}")
    print(f"  最强行业命中率 = {metrics['top_hit_rate']:.4f}  (随机基线 0.5)")
    print(f"  特征重要性 Top5:\n{imp.head().to_string()}")

    bt = rotation_backtest(test, pred, args.top_n)
    if not bt.empty:
        ann = bt["ls_ret"].mean() * TRADING_DAYS_YEAR
        sharpe = bt["ls_ret"].mean() / (bt["ls_ret"].std() + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)
        win = (bt["ls_ret"] > 0).mean()
        print(f"\n=== 行业轮动多空回测 (测试集 {len(bt)} 天, 多空各 {args.top_n} 行业) ===")
        print(f"  平均每日价差 = {bt['ls_ret'].mean()*100:.3f}%")
        print(f"  累计净值     = {bt['cum'].iloc[-1]:.4f}")
        print(f"  年化         = {ann*100:.1f}%   夏普 ~ {sharpe:.2f}   胜率 {win*100:.1f}%")
        out = config.OUTPUT_DIR / "sector_rotation_backtest.csv"
        bt.to_csv(out, index=False)
        print(f"  回测明细已保存: {out}")


if __name__ == "__main__":
    main()
