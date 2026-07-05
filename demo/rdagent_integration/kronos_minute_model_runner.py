"""KronosMinuteModelRunner — fin_model 场景: 用 LLM 演化的 Kronos 预测模型 + 通达信分钟回测。

设计 (契合"上午->下午"范式, 全程通达信数据):
  1. 从 daily_pv.h5 取每股每日的 KRONOS_* token 特征 + 上午字段作为模型输入特征。
  2. 标签 = 当日下午日内收益 (13:00 开 -> 15:00 收, 来自分钟数据)。
  3. 把 LLM 生成的 model.py (torch 时序模型 model_cls) 加载进来:
       - 构造时序输入 (B, T, F): 每股用过去 T 天的特征序列, 预测当日下午收益。
       - 时序切分 train/test, 训练模型 (CPU, MSE, Adam)。
  4. 测试集预测 -> 每日横截面打分 -> 分钟级日内回测 (top-k 多空)。
  5. 指标 -> exp.result (单列 DataFrame), 字段兼容 RD-Agent 反馈环。

通过 .env 的 QLIB_MODEL_runner 指向本类即可启用, 无需改 RD-Agent 源码。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
import universe  # noqa: E402

from rdagent.log import rdagent_logger as logger  # noqa: E402
from rdagent.core.exception import ModelEmptyError  # noqa: E402
from rdagent.scenarios.qlib.developer.model_runner import QlibModelRunner  # noqa: E402
from rdagent.scenarios.qlib.experiment.model_experiment import QlibModelExperiment  # noqa: E402
from rdagent_integration.kronos_minute_runner import (  # noqa: E402
    _afternoon_returns,
    TOP_FRAC,
    COST_ROUND_TRIP,
    TRADING_DAYS_YEAR,
)

KRONOS_COLS = [
    "KRONOS_s1_nunique", "KRONOS_s2_nunique", "KRONOS_s1_entropy", "KRONOS_s2_entropy",
    "KRONOS_s1_switch", "KRONOS_s2_switch", "KRONOS_s1_mean", "KRONOS_s1_std",
    "KRONOS_s1_last", "KRONOS_s1_drift",
]
EXTRA_COLS = ["$morning_ret"]
FEATURE_COLS_MODEL = KRONOS_COLS + EXTRA_COLS

T_WINDOW = 5          # 时序窗口 (过去 T 天)
TRAIN_FRAC = 0.7
EPOCHS = 40
LR = 2e-3

SRC_H5 = DEMO_DIR.parent / "RD-Agent-main" / "git_ignore_folder" / "factor_implementation_source_data" / "daily_pv.h5"

RESULT_INDEX = [
    "IC", "Rank IC",
    "1day.excess_return_without_cost.annualized_return",
    "1day.excess_return_without_cost.information_ratio",
    "1day.excess_return_without_cost.max_drawdown",
    "1day.excess_return_with_cost.annualized_return",
    "1day.excess_return_with_cost.information_ratio",
    "1day.excess_return_with_cost.max_drawdown",
    "intraday.sharpe", "intraday.win_rate", "n_days",
]


def _instantiate(model_cls, num_features: int, num_timesteps: int):
    """兼容 RD-Agent model.py 的不同 __init__ 签名 (TimeSeries 模型常需 num_timesteps)。"""
    import inspect

    params = inspect.signature(model_cls.__init__).parameters
    kwargs = {}
    if "num_features" in params:
        kwargs["num_features"] = num_features
    if "num_timesteps" in params:
        kwargs["num_timesteps"] = num_timesteps
    if "input_dim" in params and "num_features" not in kwargs:
        kwargs["input_dim"] = num_features
    if "seq_len" in params and "num_timesteps" not in kwargs:
        kwargs["seq_len"] = num_timesteps
    if kwargs:
        try:
            return model_cls(**kwargs)
        except TypeError:
            pass
    for args in [(num_features, num_timesteps), (num_features,), ()]:
        try:
            return model_cls(*args)
        except TypeError:
            continue
    return model_cls(num_features=num_features)


def _load_model_cls(code: str):
    """把 LLM 生成的 model.py 代码 exec 成模块, 取 model_cls / model_type。"""
    mod = types.ModuleType("llm_kronos_model")
    mod.__dict__["__name__"] = "llm_kronos_model"
    exec(compile(code, "<llm_model.py>", "exec"), mod.__dict__)
    model_cls = mod.__dict__.get("model_cls")
    model_type = mod.__dict__.get("model_type", "TimeSeries")
    return model_cls, model_type


def _build_sequences(feat: pd.DataFrame, aft: pd.DataFrame, t_window: int):
    """构造时序样本: 每股用过去 t_window 天特征 -> 预测当日下午收益。

    返回 X (N, T, F), y (N,), meta DataFrame[datetime, instrument]。
    """
    merged = feat.join(aft, how="inner").dropna(subset=["aft_ret"])
    Xs, ys, dts, insts = [], [], [], []
    for inst, g in merged.groupby(level="instrument"):
        g = g.sort_index(level="datetime")
        fv = g[FEATURE_COLS_MODEL].values.astype("float32")
        yv = g["aft_ret"].values.astype("float32")
        dates = g.index.get_level_values("datetime")
        for i in range(t_window - 1, len(g)):
            Xs.append(fv[i - t_window + 1: i + 1])
            ys.append(yv[i])
            dts.append(dates[i])
            insts.append(inst)
    if not Xs:
        return None, None, None
    X = np.stack(Xs)              # (N, T, F)
    y = np.array(ys)             # (N,)
    meta = pd.DataFrame({"datetime": dts, "instrument": insts})
    return X, y, meta


def _backtest_metrics(scores: pd.Series, aft: pd.DataFrame) -> pd.Series:
    """分钟级日内回测 + 截面 IC (与 factor runner 同口径)。"""
    df = pd.DataFrame({"score": scores}).join(aft, how="inner").dropna()
    if df.empty:
        s = pd.Series(0.0, index=RESULT_INDEX)
        return s

    def _safe_corr(a, b, method):
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            return np.nan
        return a.corr(b, method=method)

    ic_list, ric_list, port, bench = [], [], [], []
    for _, g in df.groupby(level="datetime"):
        if len(g) < 3:
            continue
        ic_list.append(_safe_corr(g["score"], g["aft_ret"], "pearson"))
        ric_list.append(_safe_corr(g["score"], g["aft_ret"], "spearman"))
        k = max(1, int(round(len(g) * TOP_FRAC)))
        longs = g.sort_values("score", ascending=False).head(k)
        port.append(longs["aft_ret"].mean())
        bench.append(g["aft_ret"].mean())

    if not port:
        return pd.Series(0.0, index=RESULT_INDEX)

    port = np.array(port)
    bench = np.array(bench)
    excess_nc = port - bench
    excess_wc = (port - COST_ROUND_TRIP) - bench
    n = len(port)

    def _ann(x):
        return float(np.mean(x) * TRADING_DAYS_YEAR)

    def _ir(x):
        sd = np.std(x, ddof=1) if len(x) > 1 else 0.0
        return float(np.mean(x) / (sd + 1e-9) * np.sqrt(TRADING_DAYS_YEAR))

    def _mdd(x):
        eq = np.cumprod(1 + x)
        peak = np.maximum.accumulate(eq)
        return float((eq / peak - 1).min())

    return pd.Series({
        "IC": float(np.nanmean(ic_list)) if ic_list else 0.0,
        "Rank IC": float(np.nanmean(ric_list)) if ric_list else 0.0,
        "1day.excess_return_without_cost.annualized_return": _ann(excess_nc),
        "1day.excess_return_without_cost.information_ratio": _ir(excess_nc),
        "1day.excess_return_without_cost.max_drawdown": _mdd(excess_nc),
        "1day.excess_return_with_cost.annualized_return": _ann(excess_wc),
        "1day.excess_return_with_cost.information_ratio": _ir(excess_wc),
        "1day.excess_return_with_cost.max_drawdown": _mdd(excess_wc),
        "intraday.sharpe": _ir(port),
        "intraday.win_rate": float((excess_nc > 0).mean()),
        "n_days": float(n),
    })


def _train_and_predict(model_cls, X, y, meta) -> pd.Series:
    """时序切分训练 torch 模型, 返回测试集预测打分 Series[(datetime,instrument)]。"""
    import torch

    torch.manual_seed(42)
    np.random.seed(42)

    dates = np.sort(meta["datetime"].unique())
    cut = dates[int(len(dates) * TRAIN_FRAC)]
    train_mask = meta["datetime"].values < cut
    test_mask = ~train_mask

    # 特征标准化 (fit on train)
    Xtr_raw = X[train_mask]
    mean = Xtr_raw.reshape(-1, X.shape[-1]).mean(axis=0)
    std = Xtr_raw.reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
    Xn = (X - mean) / std
    # 标签标准化 (fit on train, 只影响训练数值, 不影响排序回测)
    ytr_raw = y[train_mask]
    ymean, ystd = ytr_raw.mean(), ytr_raw.std() + 1e-9
    yn = (y - ymean) / ystd

    F = X.shape[-1]
    T = X.shape[1]
    device = "cpu"
    model = _instantiate(model_cls, F, T).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()

    Xtr = torch.tensor(Xn[train_mask], dtype=torch.float32, device=device)
    ytr = torch.tensor(yn[train_mask], dtype=torch.float32, device=device)

    model.train()
    bs = 256
    n = len(Xtr)
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            if out.dim() > 1:
                out = out.squeeze(-1)
            loss = loss_fn(out, ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        Xte = torch.tensor(Xn[test_mask], dtype=torch.float32, device=device)
        pred = model(Xte)
        if pred.dim() > 1:
            pred = pred.squeeze(-1)
        pred = pred.cpu().numpy()

    test_meta = meta[test_mask].copy()
    test_meta["score"] = pred
    s = test_meta.set_index(["datetime", "instrument"])["score"]
    return s


class KronosMinuteModelRunner(QlibModelRunner):
    """用通达信分钟数据回测的 Kronos 预测模型 runner (fin_model 场景)。"""

    @staticmethod
    def _as_result(series: pd.Series) -> pd.DataFrame:
        return series.to_frame(name="0")

    def _neutral(self, msg: str) -> pd.DataFrame:
        s = pd.Series(0.0, index=RESULT_INDEX)
        logger.info(f"[KronosMinuteModelRunner] 中性结果: {msg}")
        return self._as_result(s)

    def develop(self, exp: QlibModelExperiment) -> QlibModelExperiment:
        # 兼容旧 checkpoint 的 Series 结果
        for b in (exp.based_experiments or []):
            if isinstance(getattr(b, "result", None), pd.Series):
                b.result = self._as_result(b.result)
        if exp.based_experiments and exp.based_experiments[-1].result is None:
            logger.info("[KronosMinuteModelRunner] 计算基线 ...")
            exp.based_experiments[-1] = self.develop(exp.based_experiments[-1])

        code = exp.sub_workspace_list[0].file_dict.get("model.py") if exp.sub_workspace_list else None
        if not code:
            raise ModelEmptyError("model.py is empty")

        model_cls, model_type = _load_model_cls(code)
        if model_cls is None:
            raise ModelEmptyError("model.py 未定义 model_cls")

        # 读特征 + 标签
        feat = pd.read_hdf(SRC_H5)
        feat = feat[[c for c in FEATURE_COLS_MODEL if c in feat.columns]].sort_index()
        aft = _afternoon_returns()

        X, y, meta = _build_sequences(feat, aft, T_WINDOW)
        if X is None:
            raise ModelEmptyError("无法构造时序样本")

        logger.info(f"[KronosMinuteModelRunner] 模型={model_cls.__name__} type={model_type} "
                    f"样本X={X.shape} 特征={FEATURE_COLS_MODEL}")
        try:
            scores = _train_and_predict(model_cls, X, y, meta)
        except Exception as e:  # 模型代码/训练异常 -> 反馈环可据此重写
            raise ModelEmptyError(f"Kronos 模型训练/预测失败: {e}")

        result = _backtest_metrics(scores, aft)
        if result["n_days"] == 0:
            raise ModelEmptyError("分钟回测无有效交易日")

        exp.result = self._as_result(result)
        exp.stdout = (
            f"Kronos 预测模型 ({model_cls.__name__}) -> 分钟级日内回测 (通达信数据):\n"
            f"  测试集交易日: {int(result['n_days'])}\n"
            f"  截面 IC = {result['IC']:.4f}, Rank IC = {result['Rank IC']:.4f}\n"
            f"  年化超额(无成本) = {result['1day.excess_return_without_cost.annualized_return']*100:.2f}%, "
            f"IR = {result['1day.excess_return_without_cost.information_ratio']:.2f}\n"
            f"  年化超额(含成本) = {result['1day.excess_return_with_cost.annualized_return']*100:.2f}%, "
            f"胜率 = {result['intraday.win_rate']*100:.1f}%"
        )
        logger.info("[KronosMinuteModelRunner] " + exp.stdout.replace("\n", " | "))
        return exp
