"""Kronos × RD-Agent 股票池 (6 个典型行业 × 8 只蓝筹, 共 48 只)。

按行业分组, 用于:
  - 个股横截面强弱 (RD-Agent 因子线 / minute runner)
  - 行业风格预测 (行业内聚合 -> 行业相对强弱轮动)
全部已验证在通达信 vipdoc 区间内有完整分钟数据 (>=120 个交易日)。
"""
from __future__ import annotations

# 行业 -> 成分股 (每行业 15~16 只, 共 95 只; 全部已验证区间内 >=119 个交易日)
SECTORS: dict[str, list[str]] = {
    "bank": ["sh600000", "sh600036", "sh601166", "sh601398",
             "sh601939", "sh601288", "sh600016", "sh601328",
             "sh601169", "sh600015", "sh601009", "sz002142",
             "sh600926", "sh601229", "sh601818", "sh600919"],
    "food": ["sh600519", "sz000858", "sh600887", "sz000568",
             "sh603288", "sz002304", "sh600809", "sz000596",
             "sh600600", "sz000729", "sz002568", "sh603369",
             "sz002557", "sh600872", "sz000895", "sh603517"],
    "broker": ["sh600030", "sz300059", "sh601688", "sh600999",
               "sh601211", "sz000776", "sz002736", "sh601881",
               "sh601377", "sz000166", "sh601066", "sh600958",
               "sh601555", "sh601901", "sz002500"],
    "pharma": ["sh600276", "sh603259", "sz300760", "sz000538",
               "sh600196", "sz300015", "sz002821", "sz300122",
               "sh600436", "sh603392", "sz300347", "sh688180",
               "sz000661", "sh600085", "sz002422", "sh688271"],
    "newenergy": ["sz300750", "sh601012", "sz002594", "sh600438",
                  "sz300274", "sh688599", "sz002129", "sh601877",
                  "sh600905", "sz002460", "sz300014", "sz002074",
                  "sz300450", "sh601985", "sz300316", "sh688390"],
    "electronics": ["sz002415", "sz002475", "sz000725", "sh603501",
                    "sz002241", "sh600745", "sz300782", "sz002371",
                    "sz000063", "sh600584", "sz002049", "sh603986",
                    "sz300661", "sz002916", "sh688981", "sz300408"],
}

# 行业中文名 (展示用)
SECTOR_NAMES: dict[str, str] = {
    "bank": "银行",
    "food": "食品饮料",
    "broker": "券商",
    "pharma": "医药",
    "newenergy": "新能源/电力设备",
    "electronics": "电子",
}

# 扁平股票池 (兼容旧脚本)
UNIVERSE: list[str] = [s for syms in SECTORS.values() for s in syms]

# symbol -> sector 反查
SYMBOL_TO_SECTOR: dict[str, str] = {
    s: sector for sector, syms in SECTORS.items() for s in syms
}

# 基准 (沪深300)
BENCHMARK = "sh000300"


def instrument_sector(instrument: str) -> str | None:
    """qlib 风格代码 (SH600000) -> 行业。"""
    return SYMBOL_TO_SECTOR.get(instrument.lower())
