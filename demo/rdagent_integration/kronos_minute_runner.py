"""KronosMinuteFactorRunner — 用通达信分钟数据做"分钟级日内回测"替换 RD-Agent 的 qlib 日频回测。

设计 (契合立项书"上午->下午"范式, 全程用通达信数据, 不用 qlib 自带数据):
  1. 复用 RD-Agent 的因子合并逻辑 (process_factor_data) 拿到 LLM 在 Kronos 特征上
     生成的因子值 (datetime, instrument)。
  2. 每个交易日横截面 z-score 标准化各因子并等权合成 -> 单一打分 score_d[stock]。
  3. 分钟级日内回测:
       - 当日 13:00 (下午首根分钟K线 open) 按 score 排名做多 top-k 等权;
       - 当日 15:00 (收盘) 平仓; 收益 = 下午分钟价 卖出/买入 - 1。
       - 基准 = 当日全股票池下午收益均值; 超额 = 组合 - 基准。
       - 含成本: 扣 round-trip 交易成本 (默认 0.12%)。
  4. 截面 IC / Rank IC, 年化超额、信息比率、最大回撤 -> exp.result (pandas Series),
     字段名兼容 RD-Agent 反馈环 (IMPORTANT_METRICS)。

通过 .env 的 QLIB_FACTOR_runner 指向本类即可启用, 无需改 RD-Agent 源码。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 让本 runner 能 import demo 的 config / universe
DEMO_DIR = Path(__file__).resolve().parent.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
import universe  # noqa: E402

from rdagent.log import rdagent_logger as logger  # noqa: E402
from rdagent.core.exception import FactorEmptyError  # noqa: E402
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner  # noqa: E402
from rdagent.scenarios.qlib.developer.utils import process_factor_data  # noqa: E402
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment  # noqa: E402

# ---- 回测参数 ----
TOP_FRAC = 0.30           # 做多比例 (top 30%)
COST_ROUND_TRIP = 0.0005  # 日内一买一卖综合成本 ~5bps (低成本日内假设)
TRADING_DAYS_YEAR = 242


def _afternoon_returns() -> pd.DataFrame:
    """预计算每个 (datetime, instrument) 的下午日内收益 (13:00 开 -> 15:00 收)。

    返回 DataFrame: index=(datetime, instrument), 列=['aft_ret']。
    """
    cache = config.CACHE_DIR / "afternoon_returns.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for sym in universe.UNIVERSE:
        p = config.CACHE_DIR / "minute" / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df = df.copy()
        df["date"] = df["timestamps"].dt.normalize()
        df["hm"] = df["timestamps"].dt.strftime("%H:%M")
        inst = sym.upper()
        for date, g in df.groupby("date"):
            g = g.sort_values("timestamps")
            aft = g[(g["hm"] > "13:00") & (g["hm"] <= "15:00")]
            if len(aft) < 5:
                continue
            entry = aft["open"].iloc[0]   # 13:01 开 ≈ 13:00 价
            exit_ = aft["close"].iloc[-1]  # 15:00 收
            if entry > 0:
                rows.append({"datetime": date, "instrument": inst,
                             "aft_ret": exit_ / entry - 1})
    out = pd.DataFrame(rows).set_index(["datetime", "instrument"])
    out.to_parquet(cache)
    return out


def _composite_score(factors: pd.DataFrame) -> pd.Series:
    """各因子按交易日横截面 z-score 后等权合成单一打分。"""
    df = factors.copy()
    df = df.replace([np.inf, -np.inf], np.nan)

    def _z(x: pd.DataFrame) -> pd.DataFrame:
        return (x - x.mean()) / (x.std(ddof=0) + 1e-9)

    z = df.groupby(level="datetime", group_keys=False).apply(_z)
    score = z.mean(axis=1)
    score.name = "score"
    return score


def _safe_corr(a: pd.Series, b: pd.Series, method: str) -> float:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return a.corr(b, method=method)


class KronosMinuteFactorRunner(QlibFactorRunner):
    """用通达信分钟数据做日内回测的因子 runner。"""

    def _factor_scores(self, exp: QlibFactorExperiment) -> pd.DataFrame | None:
        """汇总当前实验 + SOTA 的因子值 -> (datetime, instrument) x 因子列。"""
        try:
            frames = []
            sota_list = [
                b for b in (exp.based_experiments or [])
                if isinstance(b, QlibFactorExperiment)
            ]
            if len(sota_list) > 1:
                try:
                    frames.append(process_factor_data(sota_list))
                except FactorEmptyError:
                    pass
            frames.append(process_factor_data(exp))
            combined = pd.concat(frames, axis=1)
            combined = combined.loc[:, ~combined.columns.duplicated(keep="last")]
            combined = combined.sort_index()
            if combined.empty:
                return None
            return combined
        except FactorEmptyError:
            return None

    def _neutral_result(self, msg: str) -> pd.Series:
        """基线/无因子时的中性结果 (超额≈0)。"""
        idx = [
            "IC", "Rank IC",
            "1day.excess_return_without_cost.annualized_return",
            "1day.excess_return_without_cost.information_ratio",
            "1day.excess_return_without_cost.max_drawdown",
            "1day.excess_return_with_cost.annualized_return",
            "1day.excess_return_with_cost.information_ratio",
            "1day.excess_return_with_cost.max_drawdown",
            "intraday.sharpe", "intraday.win_rate", "n_days",
        ]
        s = pd.Series(0.0, index=idx)
        s["n_days"] = 0.0
        logger.info(f"[KronosMinuteRunner] 中性基线结果: {msg}")
        return s

    def _backtest(self, score: pd.Series, aft: pd.DataFrame) -> pd.Series:
        """分钟级日内回测 + 截面 IC, 返回指标 Series。"""
        df = pd.DataFrame({"score": score}).join(aft, how="inner").dropna()
        if df.empty:
            return self._neutral_result("score 与下午收益无交集")

        ic_list, ric_list, port, bench = [], [], [], []
        for date, g in df.groupby(level="datetime"):
            if len(g) < 3:
                continue
            ic_list.append(_safe_corr(g["score"], g["aft_ret"], "pearson"))
            ric_list.append(_safe_corr(g["score"], g["aft_ret"], "spearman"))
            k = max(1, int(round(len(g) * TOP_FRAC)))
            longs = g.sort_values("score", ascending=False).head(k)
            port.append(longs["aft_ret"].mean())
            bench.append(g["aft_ret"].mean())

        if not port:
            return self._neutral_result("无足够横截面交易日")

        port = np.array(port)
        bench = np.array(bench)
        excess_nc = port - bench                      # 无成本超额
        excess_wc = (port - COST_ROUND_TRIP) - bench  # 含成本超额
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

        res = pd.Series({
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
        return res

    @staticmethod
    def _as_result(series: pd.Series) -> pd.DataFrame:
        """转成 RD-Agent 反馈环期望的单列 DataFrame (列名字符串 '0')。"""
        return series.to_frame(name="0")

    def develop(self, exp: QlibFactorExperiment) -> QlibFactorExperiment:
        # 兼容旧 checkpoint: 把残留的 Series 结果转成反馈环期望的单列 DataFrame
        for b in (exp.based_experiments or []):
            if isinstance(getattr(b, "result", None), pd.Series):
                b.result = self._as_result(b.result)
        # 先确保 SOTA 基线有结果 (反馈环需要对比)
        if exp.based_experiments and exp.based_experiments[-1].result is None:
            logger.info("[KronosMinuteRunner] 计算基线实验 ...")
            exp.based_experiments[-1] = self.develop(exp.based_experiments[-1])

        aft = _afternoon_returns()
        scores = self._factor_scores(exp)
        if scores is None:
            exp.result = self._as_result(self._neutral_result("本实验无可用因子 (基线)"))
            exp.stdout = "Kronos 分钟回测: 基线 (无因子), 超额≈0。"
            return exp

        logger.info(f"[KronosMinuteRunner] 因子矩阵 {scores.shape}, 列={list(scores.columns)[:8]}")
        composite = _composite_score(scores)
        result = self._backtest(composite, aft)

        if result["n_days"] == 0:
            raise FactorEmptyError("分钟回测无有效交易日, 本轮失败 (检查因子是否覆盖交易日)。")

        exp.result = self._as_result(result)
        exp.stdout = (
            "Kronos 上午特征 -> 分钟级日内回测 (通达信数据):\n"
            f"  覆盖交易日: {int(result['n_days'])}\n"
            f"  截面 IC = {result['IC']:.4f}, Rank IC = {result['Rank IC']:.4f}\n"
            f"  年化超额(无成本) = {result['1day.excess_return_without_cost.annualized_return']*100:.2f}%, "
            f"IR = {result['1day.excess_return_without_cost.information_ratio']:.2f}\n"
            f"  年化超额(含成本) = {result['1day.excess_return_with_cost.annualized_return']*100:.2f}%, "
            f"IR = {result['1day.excess_return_with_cost.information_ratio']:.2f}\n"
            f"  最大回撤(含成本) = {result['1day.excess_return_with_cost.max_drawdown']*100:.2f}%, "
            f"胜率 = {result['intraday.win_rate']*100:.1f}%"
        )
        logger.info("[KronosMinuteRunner] " + exp.stdout.replace("\n", " | "))
        return exp
