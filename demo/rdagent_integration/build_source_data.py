"""构建 RD-Agent 因子源数据 daily_pv.h5 = 日频量价 + 上午字段 + Kronos token 特征。

输出 (datetime, instrument) 多级索引 DataFrame, 列包括:
  - 全天量价:   $open $high $low $close $volume $amount $vwap
  - 上午字段(无未来函数, 09:31-11:30):
                $morning_open $morning_high $morning_low $morning_close
                $morning_volume $morning_amount $morning_ret
  - Kronos特征: KRONOS_s1_entropy / KRONOS_s1_drift / ... (上午 token 派生)

写到 RD-Agent 的两个因子源目录 (full + debug), 让 LLM 因子代码可读取。
LLM 应主要基于 上午字段 + KRONOS_* 构造无未来函数的"上午->下午"因子。

用法:
    python build_source_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO_DIR))

import config  # noqa: E402
import universe  # noqa: E402

# 与 kronos_demo.style_signal.FEATURE_COLS 一致 (此处内联以避免 import torch)
FEATURE_COLS = [
    "s1_nunique", "s2_nunique", "s1_entropy", "s2_entropy",
    "s1_switch", "s2_switch", "s1_mean", "s1_std", "s1_last", "s1_drift",
    "morning_ret",
]

RDAGENT_DIR = DEMO_DIR.parent / "RD-Agent-main"
SRC_DIR = RDAGENT_DIR / "git_ignore_folder" / "factor_implementation_source_data"
SRC_DIR_DEBUG = RDAGENT_DIR / "git_ignore_folder" / "factor_implementation_source_data_debug"

MORNING_END = "11:30"


def to_instrument(sym: str) -> str:
    return sym.upper()


def daily_panel(sym: str) -> pd.DataFrame | None:
    """把单只分钟数据聚合成日频面板 (含上午字段)。"""
    path = config.CACHE_DIR / "minute" / f"{sym}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.empty:
        return None
    df = df.copy()
    df["date"] = df["timestamps"].dt.normalize()
    df["hm"] = df["timestamps"].dt.strftime("%H:%M")
    rows = []
    for date, g in df.groupby("date"):
        g = g.sort_values("timestamps")
        morning = g[(g["hm"] > "09:30") & (g["hm"] <= MORNING_END)]
        if morning.empty:
            continue
        day_open = g["open"].iloc[0]
        rec = {
            "datetime": date,
            "instrument": to_instrument(sym),
            "$open": day_open,
            "$high": g["high"].max(),
            "$low": g["low"].min(),
            "$close": g["close"].iloc[-1],
            "$volume": g["volume"].sum(),
            "$amount": g["amount"].sum(),
            "$morning_open": morning["open"].iloc[0],
            "$morning_high": morning["high"].max(),
            "$morning_low": morning["low"].min(),
            "$morning_close": morning["close"].iloc[-1],
            "$morning_volume": morning["volume"].sum(),
            "$morning_amount": morning["amount"].sum(),
        }
        rec["$vwap"] = rec["$amount"] / rec["$volume"] if rec["$volume"] > 0 else rec["$close"]
        rec["$morning_ret"] = (
            rec["$morning_close"] / day_open - 1 if day_open > 0 else 0.0
        )
        rows.append(rec)
    if not rows:
        return None
    return pd.DataFrame(rows)


def load_kronos_features() -> pd.DataFrame | None:
    """加载股票池 Kronos 上午特征 (universe_features.parquet, 否则退回 style_features)。"""
    for name in ("universe_features.parquet", "style_features.parquet"):
        p = config.CACHE_DIR / name
        if p.exists():
            tbl = pd.read_parquet(p)
            tbl = tbl.copy()
            tbl["datetime"] = pd.to_datetime(tbl["date"]).dt.normalize()
            tbl["instrument"] = tbl["symbol"].map(to_instrument)
            cols = [c for c in FEATURE_COLS if c in tbl.columns and c != "morning_ret"]
            out = tbl.set_index(["datetime", "instrument"])[cols]
            out = out.add_prefix("KRONOS_")
            print(f"  Kronos 特征来源: {name}, 列={list(out.columns)}, 行={len(out)}")
            return out
    print("  [警告] 未找到 Kronos 特征缓存, daily_pv.h5 将不含 KRONOS_* 列")
    return None


def _readme(columns: list[str]) -> str:
    kronos_cols = [c for c in columns if c.startswith("KRONOS_")]
    return f"""# daily_pv.h5 — 通达信日频量价 + 上午 Kronos token 特征

数据为 A 股蓝筹股票池的**日频面板**, MultiIndex = (datetime, instrument)。
数据来源: 通达信 1 分钟 K 线聚合 (区间 {config.DATE_START} ~ {config.DATE_END})。

## 研究目标 (重要)
本场景做**日内"上午 -> 下午"选股**: 用每天**上午 (09:31-11:30)** 的信息构造因子,
预测当日**下午 (13:00 买入 -> 15:00 卖出)** 的横截面相对强弱。
因子在每个交易日横截面排序, 做多得分最高的一篮子股票, 当日日内回测。

## 防未来函数 (务必遵守)
- 只能使用**上午字段**和 **Kronos 特征** (它们仅由上午数据计算), 以及**历史日(t-1及更早)**的全天字段。
- **不要**用当日 (datetime=t) 的 $close/$high/$low/$volume/$amount/$vwap (这些是全天值, 含下午, 属于未来信息)。
  当日全天列仅供计算滞后特征 (如 shift(1) 后的动量) 使用。

## 列说明
### 上午字段 (09:31-11:30, 无未来函数, 推荐使用)
- $morning_open / $morning_high / $morning_low / $morning_close: 上午 OHLC
- $morning_volume / $morning_amount: 上午成交量/额
- $morning_ret: 上午收益 = $morning_close / $open - 1

### Kronos 上午 token 特征 (由 Kronos BSQ Tokenizer 对上午分钟K线编码得到, 无未来函数, 推荐使用)
{chr(10).join(f"- {c}" for c in kronos_cols)}
  含义: s1=粗粒度token, s2=细粒度token。entropy=token分布熵(盘中复杂度);
  switch=相邻token切换率(节奏); nunique=去重比例; mean/std/last=token值位置统计(趋势性);
  drift=上午后半段-前半段的token均值差(早盘信号演化)。

### 全天字段 (含下午, 仅可用于历史滞后, 当日为未来信息)
- $open: 当日开盘 (= 9:31 开, 属当日已知, 可用)
- $high / $low / $close / $volume / $amount / $vwap: 全天值 (当日为未来, 仅可 shift 使用)
"""


def main():
    print(f"聚合日频面板: {len(universe.UNIVERSE)} 只")
    panels = []
    for sym in universe.UNIVERSE:
        p = daily_panel(sym)
        if p is not None:
            panels.append(p)
    panel = pd.concat(panels, ignore_index=True)
    panel = panel.set_index(["datetime", "instrument"]).sort_index()
    print(f"  日频面板: {panel.shape}, 交易日 {panel.index.get_level_values('datetime').nunique()}")

    kf = load_kronos_features()
    if kf is not None:
        panel = panel.join(kf, how="left")
    panel = panel.sort_index()

    # 类型统一为 float (qlib/pandas h5 友好)
    panel = panel.astype("float64")

    readme = _readme(list(panel.columns))
    for d in (SRC_DIR, SRC_DIR_DEBUG):
        d.mkdir(parents=True, exist_ok=True)
        panel.to_hdf(d / "daily_pv.h5", key="data", mode="w")
        (d / "README.md").write_text(readme, encoding="utf-8")
    print(f"\ndaily_pv.h5 + README.md 已写入:\n  {SRC_DIR}\n  {SRC_DIR_DEBUG}")
    print(f"列: {list(panel.columns)}")
    print(panel.head(3))


if __name__ == "__main__":
    main()
