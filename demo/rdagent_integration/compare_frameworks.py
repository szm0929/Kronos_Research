"""任务5: 对比"从 Kronos 上午 token 特征生成日内选股信号"的不同框架效益。

统一口径 (公平对比, 只换"信号生成方法", 数据/标签/回测引擎完全相同):
  - 股票池: universe.UNIVERSE (6行业 x 8只 = 48只)
  - 特征:   daily_pv.h5 的 KRONOS_*(10) + $morning_ret  (全部来自上午分钟K线)
  - 标签:   下午日内收益 (13:00 开 -> 15:00 收), 来自通达信分钟数据
  - 回测:   每日横截面打分 -> top30% 等权多空 vs 全池均值基准, 5bps 含成本
  - 切分:   按时间前 70% 训练 / 后 30% 测试

对比的框架 (信号生成方法):
  A. GBDT          —— 浅层机器学习 (style_signal.py 同款 sklearn GBDT, 截面单日特征)
  B. Kronos-TS-small —— 轻量时序深度模型 (Transformer, d_model=64, 2层) 用过去5天序列
  C. Kronos-TS-base  —— 较大时序深度模型 (Transformer, d_model=128, 3层) 用过去5天序列
  D. RD-Agent      —— LLM 自动因子演化 (fin_factor 3轮最佳, 线性合成因子) 取自日志

自包含, 无 rdagent 依赖, 在 .venv-kronos (torch+sklearn) 运行:
  python rdagent_integration/compare_frameworks.py --rdagent-log /tmp/rdagent_3loops.log
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
import universe  # noqa: E402

KRONOS_COLS = [
    "KRONOS_s1_nunique", "KRONOS_s2_nunique", "KRONOS_s1_entropy", "KRONOS_s2_entropy",
    "KRONOS_s1_switch", "KRONOS_s2_switch", "KRONOS_s1_mean", "KRONOS_s1_std",
    "KRONOS_s1_last", "KRONOS_s1_drift",
]
EXTRA_COLS = ["$morning_ret"]
FEATURE_COLS = KRONOS_COLS + EXTRA_COLS

T_WINDOW = 5
TRAIN_FRAC = 0.7
TOP_FRAC = 0.30
COST_ROUND_TRIP = 0.0005
TRADING_DAYS_YEAR = 242

SRC_H5 = DEMO_DIR.parent / "RD-Agent-main" / "git_ignore_folder" / "factor_implementation_source_data" / "daily_pv.h5"
AFT_CACHE = config.CACHE_DIR / "afternoon_returns.parquet"
OUT_JSON = config.CACHE_DIR / "framework_comparison.json"


# ----------------------------- 数据 -----------------------------
def load_features() -> pd.DataFrame:
    feat = pd.read_hdf(SRC_H5)
    feat = feat[[c for c in FEATURE_COLS if c in feat.columns]].sort_index()
    return feat


def load_afternoon() -> pd.DataFrame:
    return pd.read_parquet(AFT_CACHE)


def build_sequences(feat: pd.DataFrame, aft: pd.DataFrame, t: int):
    """时序样本 (B,T,F): 每股过去 t 天特征 -> 当日下午收益。"""
    merged = feat.join(aft, how="inner").dropna(subset=["aft_ret"])
    Xs, ys, dts, insts = [], [], [], []
    for inst, g in merged.groupby(level="instrument"):
        g = g.sort_index(level="datetime")
        fv = g[FEATURE_COLS].values.astype("float32")
        yv = g["aft_ret"].values.astype("float32")
        dates = g.index.get_level_values("datetime")
        for i in range(t - 1, len(g)):
            Xs.append(fv[i - t + 1: i + 1])
            ys.append(yv[i])
            dts.append(dates[i])
            insts.append(inst)
    X = np.stack(Xs)
    y = np.array(ys)
    meta = pd.DataFrame({"datetime": dts, "instrument": insts})
    return X, y, meta


def build_flat(feat: pd.DataFrame, aft: pd.DataFrame):
    """截面样本 (B,F): 当日特征 -> 当日下午收益 (GBDT 用)。"""
    merged = feat.join(aft, how="inner").dropna(subset=["aft_ret"])
    X = merged[FEATURE_COLS].values.astype("float32")
    y = merged["aft_ret"].values.astype("float32")
    meta = merged.reset_index()[["datetime", "instrument"]]
    return X, y, meta


def time_split(meta: pd.DataFrame):
    dates = np.sort(meta["datetime"].unique())
    cut = dates[int(len(dates) * TRAIN_FRAC)]
    tr = meta["datetime"].values < cut
    return tr, ~tr


# ----------------------------- 回测 -----------------------------
def backtest(scores: pd.Series, aft: pd.DataFrame) -> dict:
    df = pd.DataFrame({"score": scores}).join(aft, how="inner").dropna()
    if df.empty:
        return {}

    def _corr(a, b, m):
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            return np.nan
        return a.corr(b, method=m)

    ic, ric, port, bench = [], [], [], []
    for _, g in df.groupby(level="datetime"):
        if len(g) < 3:
            continue
        ic.append(_corr(g["score"], g["aft_ret"], "pearson"))
        ric.append(_corr(g["score"], g["aft_ret"], "spearman"))
        k = max(1, int(round(len(g) * TOP_FRAC)))
        longs = g.sort_values("score", ascending=False).head(k)
        port.append(longs["aft_ret"].mean())
        bench.append(g["aft_ret"].mean())

    if not port:
        return {}
    port = np.array(port)
    bench = np.array(bench)
    exc_nc = port - bench
    exc_wc = (port - COST_ROUND_TRIP) - bench

    def _ann(x):
        return float(np.mean(x) * TRADING_DAYS_YEAR)

    def _ir(x):
        sd = np.std(x, ddof=1) if len(x) > 1 else 0.0
        return float(np.mean(x) / (sd + 1e-9) * np.sqrt(TRADING_DAYS_YEAR))

    def _mdd(x):
        eq = np.cumprod(1 + x)
        peak = np.maximum.accumulate(eq)
        return float((eq / peak - 1).min())

    return {
        "IC": float(np.nanmean(ic)) if ic else 0.0,
        "Rank IC": float(np.nanmean(ric)) if ric else 0.0,
        "ann_excess_nc": _ann(exc_nc),
        "ir_nc": _ir(exc_nc),
        "ann_excess_wc": _ann(exc_wc),
        "ir_wc": _ir(exc_wc),
        "max_drawdown_wc": _mdd(exc_wc),
        "win_rate": float((exc_nc > 0).mean()),
        "n_days": int(len(port)),
    }


# ----------------------------- 模型 -----------------------------
def run_gbdt(feat, aft) -> dict:
    from sklearn.ensemble import GradientBoostingRegressor

    X, y, meta = build_flat(feat, aft)
    tr, te = time_split(meta)
    reg = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, random_state=42)
    reg.fit(X[tr], y[tr])
    pred = reg.predict(X[te])
    tm = meta[te].copy()
    tm["score"] = pred
    s = tm.set_index(["datetime", "instrument"])["score"]
    return backtest(s, aft)


def run_ts(feat, aft, d_model, layers, heads, tag) -> dict:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    np.random.seed(42)

    class TSModel(nn.Module):
        def __init__(self, F, d_model, layers, heads):
            super().__init__()
            self.proj = nn.Linear(F, d_model)
            enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 2,
                                             batch_first=True, dropout=0.1)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                                      nn.Linear(d_model // 2, 1))

        def forward(self, x):
            h = self.proj(x)
            h = self.enc(h)
            h = h.mean(dim=1)
            return self.head(h).squeeze(-1)

    X, y, meta = build_sequences(feat, aft, T_WINDOW)
    tr, te = time_split(meta)

    mean = X[tr].reshape(-1, X.shape[-1]).mean(axis=0)
    std = X[tr].reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
    Xn = (X - mean) / std
    ym, ys_ = y[tr].mean(), y[tr].std() + 1e-9
    yn = (y - ym) / ys_

    F = X.shape[-1]
    model = TSModel(F, d_model, layers, heads)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    Xtr = torch.tensor(Xn[tr], dtype=torch.float32)
    ytr = torch.tensor(yn[tr], dtype=torch.float32)

    model.train()
    npar = sum(p.numel() for p in model.parameters())
    bs, n = 256, len(Xtr)
    for _ in range(40):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xn[te], dtype=torch.float32)).numpy()
    tm = meta[te].copy()
    tm["score"] = pred
    s = tm.set_index(["datetime", "instrument"])["score"]
    res = backtest(s, aft)
    res["params"] = int(npar)
    print(f"  [{tag}] 参数量={npar}")
    return res


# ----------------------------- RD-Agent 日志解析 -----------------------------
def parse_rdagent_log(path: str) -> dict:
    """从 fin_factor 日志解析各轮 minute 回测指标, 返回最佳(最高IC)轮。"""
    if not path or not Path(path).exists():
        return {}
    txt = Path(path).read_text(errors="ignore")
    txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    rounds = []
    pat = re.compile(
        r"截面 IC = (-?[0-9.]+), Rank IC = (-?[0-9.]+).*?"
        r"年化超额\(无成本\) = (-?[0-9.]+)%, IR = (-?[0-9.]+).*?"
        r"年化超额\(含成本\) = (-?[0-9.]+)%, IR = (-?[0-9.]+).*?"
        r"最大回撤\(含成本\) = (-?[0-9.]+)%, 胜率 = ([0-9.]+)%"
    )
    for m in pat.finditer(txt):
        rounds.append({
            "IC": float(m.group(1)), "Rank IC": float(m.group(2)),
            "ann_excess_nc": float(m.group(3)) / 100, "ir_nc": float(m.group(4)),
            "ann_excess_wc": float(m.group(5)) / 100, "ir_wc": float(m.group(6)),
            "max_drawdown_wc": float(m.group(7)) / 100, "win_rate": float(m.group(8)) / 100,
        })
    if not rounds:
        return {}
    best = dict(max(rounds, key=lambda r: r["IC"]))
    best["n_rounds"] = len(rounds)
    best["all_rounds"] = rounds
    return best


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdagent-log", default="/tmp/rdagent_3loops.log")
    args = ap.parse_args()

    feat = load_features()
    aft = load_afternoon()
    print(f"特征 {feat.shape} | 下午收益 {aft.shape} | 股票池 {len(universe.UNIVERSE)} 只")

    results = {}
    print("A. GBDT (浅层ML) ...")
    results["A_GBDT"] = run_gbdt(feat, aft)
    print("B. Kronos-TS-small (d_model=64,2层) ...")
    results["B_TS_small"] = run_ts(feat, aft, 64, 2, 4, "TS-small")
    print("C. Kronos-TS-base (d_model=128,3层) ...")
    results["C_TS_base"] = run_ts(feat, aft, 128, 3, 8, "TS-base")
    print("D. RD-Agent LLM 因子演化 (解析日志) ...")
    results["D_RDAgent"] = parse_rdagent_log(args.rdagent_log)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    names = {"A_GBDT": "GBDT(浅层ML)", "B_TS_small": "Kronos-TS-small",
             "C_TS_base": "Kronos-TS-base", "D_RDAgent": "RD-Agent LLM因子"}
    print("\n" + "=" * 92)
    print(f"{'框架':<18}{'IC':>9}{'RankIC':>9}{'年化(无成本)':>14}{'IR':>8}{'年化(含成本)':>14}{'胜率':>8}")
    print("-" * 92)
    for k in ["A_GBDT", "B_TS_small", "C_TS_base", "D_RDAgent"]:
        r = results[k]
        if not r:
            print(f"{names[k]:<18}{'(无数据)':>20}")
            continue
        print(f"{names[k]:<18}{r['IC']:>9.4f}{r['Rank IC']:>9.4f}"
              f"{r['ann_excess_nc']*100:>12.2f}%{r['ir_nc']:>8.2f}"
              f"{r['ann_excess_wc']*100:>12.2f}%{r['win_rate']*100:>7.1f}%")
    print("=" * 92)
    print(f"\n结果已保存: {OUT_JSON}")


if __name__ == "__main__":
    main()
