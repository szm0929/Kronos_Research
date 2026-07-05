#!/usr/bin/env bash
set -x
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
date; echo "ENS_RIDGE_START"
$PY dual_track_ensemble.py --repr-etf data/repr_etf_zs_v2.npz --repr-stock data/repr_market.npz \
    --merged-etf data/ashare_etf_5min_v2.parquet --top-k 3 --min-hold 3 --tag ens_v2_ridge
echo "ENS_RIDGE_DONE rc=$?"
date; echo "ENS_GBDT_START"
$PY dual_track_ensemble.py --repr-etf data/repr_etf_zs_v2.npz --repr-stock data/repr_market.npz \
    --merged-etf data/ashare_etf_5min_v2.parquet --top-k 3 --min-hold 3 --with-gbdt --tag ens_v2_gbdt
echo "ENS_GBDT_DONE rc=$?"
date; echo "ALL_ENS_DONE"
