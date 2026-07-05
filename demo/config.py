"""Demo 全局配置。"""
from __future__ import annotations

from pathlib import Path

# ---- 路径 ----
DEMO_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEMO_DIR.parent
KRONOS_DIR = ROOT_DIR / "Kronos-master"
CACHE_DIR = DEMO_DIR / "cache"
OUTPUT_DIR = DEMO_DIR / "output"
CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 通达信数据目录 (WSL 下 C 盘映射到 /mnt/c)
VIPDOC_DIR = "/mnt/c/new_tdx64/vipdoc"

# ---- 数据区间 (立项申请书要求) ----
DATE_START = "2025-11-21"
DATE_END = "2026-06-05"

# ---- 演示用标的 ----
# 行业风格预测需要覆盖不同风格的代表性标的。
# 这里默认选取流动性好的核心宽基/行业指数 + 蓝筹个股做 demo。
# sh000300 沪深300, sh000016 上证50, sh000905 中证500, sh000852 中证1000
# 行业可用申万/中证行业指数，这里用几只代表性个股演示。
DEMO_SYMBOLS = [
    "sh600000",  # 浦发银行 (银行)
    "sh600519",  # 贵州茅台 (食品饮料)
    "sh601318",  # 中国平安 (非银金融)
    "sh600036",  # 招商银行 (银行)
    "sh600900",  # 长江电力 (公用事业)
    "sz000001",  # 平安银行 (银行)
    "sz000858",  # 五粮液 (食品饮料)
    "sz300750",  # 宁德时代 (电力设备)
]

# 宽基指数 (用于行业相对强弱的基准)
BENCHMARK_SYMBOL = "sh000300"  # 沪深300

# ---- Kronos 模型配置 ----
# 本地权重目录 (download_weights.sh 下载到这里); 存在则优先用本地, 避免 HF 直连卡住。
MODELS_DIR = DEMO_DIR / "models"


def _resolve(repo: str) -> str:
    """若本地已下载该 repo 权重则返回本地路径, 否则返回 HF repo 名。"""
    local = MODELS_DIR / repo.split("/")[-1]
    if (local / "model.safetensors").exists():
        return str(local)
    return repo


KRONOS_MODELS = {
    "kronos-small": {
        "tokenizer": _resolve("NeoQuasar/Kronos-Tokenizer-base"),
        "model": _resolve("NeoQuasar/Kronos-small"),
        "max_context": 512,
        "params": "24.7M",
    },
    "kronos-base": {
        "tokenizer": _resolve("NeoQuasar/Kronos-Tokenizer-base"),
        "model": _resolve("NeoQuasar/Kronos-base"),
        "max_context": 512,
        "params": "102.3M",
    },
    "kronos-mini": {
        "tokenizer": _resolve("NeoQuasar/Kronos-Tokenizer-2k"),
        "model": _resolve("NeoQuasar/Kronos-mini"),
        "max_context": 2048,
        "params": "4.1M",
    },
}

# ---- 日内交易时段 (A股) ----
MORNING_OPEN = "09:30"
MORNING_CLOSE = "11:30"   # 上午收盘
AFTERNOON_OPEN = "13:00"
AFTERNOON_CLOSE = "15:00"  # 全天收盘
# 上午约 120 根 1 分钟 K 线 (09:31-11:30)
MORNING_BARS = 120
