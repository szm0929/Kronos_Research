#!/usr/bin/env bash
# 自愈式长历史抓取: 先探活等 baostock 数据流恢复(最长12h), 恢复即抓 1456 股 2020->2026 5min, 断点续。
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
exec "$PY" fetch_baostock_5min.py \
    --universe data/universe1456.csv \
    --start 2020-01-01 --end 2026-06-30 --adjust 2 \
    --out data/ashare_market_5min_bs.parquet \
    --save-every 20 --sleep 0.3 --resume --wait-for-service-min 720
