"""异质股票池 (与主池 universe.py 的 6 行业完全不重叠, 共 47 只)。

主池 universe.py: 银行/食品/券商/医药/新能源/电子 (大盘蓝筹为主)。
本异质池: 地产/汽车/传媒/计算机/军工/有色 —— 行业、市值结构、波动特性都更分散,
用于检验「微调 + predictor 编码器」在跨行业、更异质标的上的泛化能力。

全部已用 demo/data/build_dataset.py 验证: 通达信区间内 >=128 个交易日完整分钟数据。

接入方式 (不改主池):
    KRONOS_UNIVERSE=universe_hetero python prepare_data.py --out data/hetero_minute.parquet
    KRONOS_UNIVERSE=universe_hetero python labels.py --merged data/hetero_minute.parquet --out data/hetero_labels.parquet
"""
from __future__ import annotations

SECTORS: dict[str, list[str]] = {
    "real_estate": ["sh600048", "sz000002", "sz001979", "sz000069",
                    "sh600895", "sh601155", "sz000656", "sh600606"],
    "auto": ["sh600104", "sz000625", "sh601238", "sh600418",
             "sz000800", "sh601633", "sz000550", "sz002920"],
    "media": ["sz300413", "sh600637", "sz002027", "sh601801",
              "sz300133", "sh600825", "sz300027", "sh601900"],
    "software": ["sz002230", "sh600588", "sz300033", "sh688111",
                 "sz002405", "sh600845", "sz300454", "sh688561"],
    "defense": ["sh600760", "sz000768", "sh600893", "sh600316",
                "sz002179", "sh600118", "sz000738"],
    "metal": ["sh601899", "sh600547", "sz000831", "sh603993",
              "sh600111", "sz000060", "sh601600", "sz000970"],
}

SECTOR_NAMES: dict[str, str] = {
    "real_estate": "房地产",
    "auto": "汽车",
    "media": "传媒",
    "software": "计算机",
    "defense": "军工",
    "metal": "有色金属",
}

UNIVERSE: list[str] = [s for syms in SECTORS.values() for s in syms]

SYMBOL_TO_SECTOR: dict[str, str] = {
    s: sector for sector, syms in SECTORS.items() for s in syms
}

BENCHMARK = "sh000300"


def instrument_sector(instrument: str) -> str | None:
    return SYMBOL_TO_SECTOR.get(instrument.lower())
