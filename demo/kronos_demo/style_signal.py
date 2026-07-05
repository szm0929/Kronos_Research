"""立项申请书核心范式 demo: 用"上午 token 序列"预测"全天/下午相对强弱"。

流程 (对应立项书 研究内容 2/3/4):
  1. 对每个标的、每个交易日, 取上午 (09:31-11:30) 1 分钟 K 线
     -> Kronos BSQ Tokenizer 编码为 token 序列 -> 提取统计特征
  2. 标签: 下午相对强弱 (afternoon_return 的横截面排名, 强=1/弱=0)
     用"下午"收益避免未来函数: 上午信息预测盘后表现 (盘中预测盘后范式)
  3. 时间序列切分训练 GradientBoosting 分类器, 评估 ACC / AUC
  4. 简易日内多空策略回测: 每日做多预测强、做空预测弱, 看下午收益价差

用法:
    python -m kronos_demo.style_signal --tokenizer NeoQuasar/Kronos-Tokenizer-base
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(DEMO_DIR.parent / "Kronos-master"))

import config  # noqa: E402
from kronos_demo.extract_tokens import (  # noqa: E402
    TokenExtractor,
    iter_morning_windows,
    token_features,
)


def session_prices(full_day: pd.DataFrame) -> dict | None:
    """取当天 开盘/上午收/全天收 价格。"""
    hm = full_day["timestamps"].dt.strftime("%H:%M")
    morning = full_day[(hm > "09:30") & (hm <= "11:30")]
    afternoon = full_day[(hm > "13:00") & (hm <= "15:00")]
    if morning.empty or afternoon.empty:
        return None
    return {
        "day_open": morning["open"].iloc[0],
        "morning_close": morning["close"].iloc[-1],
        "day_close": afternoon["close"].iloc[-1],
    }


def build_feature_table(symbols, tokenizer_name, device) -> pd.DataFrame:
    ext = TokenExtractor(tokenizer_name, device)
    print(f"Tokenizer 就绪: s1_vocab={ext.s1_vocab}, device={ext.device}")
    records = []
    for sym in symbols:
        path = config.CACHE_DIR / "minute" / f"{sym}.parquet"
        if not path.exists():
            print(f"  [跳过] {sym}: 无缓存")
            continue
        df = pd.read_parquet(path)
        n = 0
        for date, morning, full in iter_morning_windows(df):
            prices = session_prices(full)
            if prices is None or prices["morning_close"] <= 0:
                continue
            s1, s2 = ext.encode_window(morning)
            feats = token_features(s1, s2, ext.s1_vocab)
            feats["symbol"] = sym
            feats["date"] = pd.Timestamp(date)
            # 下午收益 (盘后): 上午信息不含此, 无泄漏
            feats["afternoon_ret"] = prices["day_close"] / prices["morning_close"] - 1
            # 上午收益 (作为可选基线特征)
            feats["morning_ret"] = prices["morning_close"] / prices["day_open"] - 1
            records.append(feats)
            n += 1
        print(f"  [OK] {sym}: {n} 个交易日")
    return pd.DataFrame(records)


def add_cross_sectional_label(tbl: pd.DataFrame) -> pd.DataFrame:
    """每个交易日横截面: 下午收益排名靠前一半=强(1), 靠后=弱(0)。"""
    tbl = tbl.copy()
    tbl["rank"] = tbl.groupby("date")["afternoon_ret"].rank(pct=True)
    tbl["label"] = (tbl["rank"] >= 0.5).astype(int)
    return tbl


FEATURE_COLS = [
    "s1_nunique", "s2_nunique", "s1_entropy", "s2_entropy",
    "s1_switch", "s2_switch", "s1_mean", "s1_std", "s1_last", "s1_drift",
    "morning_ret",
]


def time_series_split(tbl: pd.DataFrame, train_frac=0.7):
    dates = np.sort(tbl["date"].unique())
    cut = dates[int(len(dates) * train_frac)]
    train = tbl[tbl["date"] < cut]
    test = tbl[tbl["date"] >= cut]
    return train, test, cut


def run_model(train, test):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score

    Xtr, ytr = train[FEATURE_COLS].values, train["label"].values
    Xte, yte = test[FEATURE_COLS].values, test["label"].values
    clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=42)
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    acc = accuracy_score(yte, pred)
    try:
        auc = roc_auc_score(yte, prob)
    except ValueError:
        auc = float("nan")
    imp = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    return clf, prob, acc, auc, imp


def long_short_backtest(test: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """每日: 预测概率最高者做多、最低者做空, 看下午收益价差。"""
    t = test.copy()
    t["prob"] = prob
    daily = []
    for date, g in t.groupby("date"):
        if len(g) < 2:
            continue
        g = g.sort_values("prob")
        short = g.iloc[0]   # 最弱
        long = g.iloc[-1]   # 最强
        spread = long["afternoon_ret"] - short["afternoon_ret"]
        daily.append({"date": date, "ls_ret": spread,
                      "long": long["symbol"], "short": short["symbol"]})
    bt = pd.DataFrame(daily).sort_values("date")
    if not bt.empty:
        bt["cum"] = (1 + bt["ls_ret"]).cumprod()
    return bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=config.KRONOS_MODELS["kronos-small"]["tokenizer"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--symbols", nargs="*", default=config.DEMO_SYMBOLS)
    args = ap.parse_args()

    cache = config.CACHE_DIR / "style_features.parquet"
    if cache.exists():
        print(f"复用特征缓存: {cache}")
        tbl = pd.read_parquet(cache)
    else:
        tbl = build_feature_table(args.symbols, args.tokenizer, args.device)
        if tbl.empty:
            print("没有可用特征, 请先运行 data.build_dataset")
            return
        tbl.to_parquet(cache)
        print(f"特征已缓存: {cache}")

    tbl = add_cross_sectional_label(tbl)
    print(f"\n样本: {len(tbl)} 行 (标的×交易日), 特征 {len(FEATURE_COLS)} 维")

    train, test, cut = time_series_split(tbl)
    cut_d = pd.Timestamp(cut).date()
    print(f"时间切分: 训练 {len(train)} (< {cut_d}), 测试 {len(test)} (>= {cut_d})")

    clf, prob, acc, auc, imp = run_model(train, test)
    print(f"\n=== 下午相对强弱预测 (测试集) ===")
    print(f"  准确率 ACC = {acc:.4f}  (随机基线 0.5)")
    print(f"  AUC       = {auc:.4f}")
    print(f"  特征重要性 Top5:\n{imp.head().to_string()}")

    bt = long_short_backtest(test, prob)
    if not bt.empty:
        ann = bt["ls_ret"].mean() * 244  # 日内策略, 粗略年化
        sharpe = bt["ls_ret"].mean() / (bt["ls_ret"].std() + 1e-9) * np.sqrt(244)
        print(f"\n=== 日内多空策略 (测试集 {len(bt)} 天) ===")
        print(f"  平均每日价差 = {bt['ls_ret'].mean()*100:.3f}%")
        print(f"  累计净值     = {bt['cum'].iloc[-1]:.4f}")
        print(f"  粗略年化     = {ann*100:.1f}%  夏普 ~ {sharpe:.2f}")
        bt.to_csv(config.OUTPUT_DIR / "style_backtest.csv", index=False)
        print(f"  回测明细已保存: {config.OUTPUT_DIR / 'style_backtest.csv'}")


if __name__ == "__main__":
    main()
