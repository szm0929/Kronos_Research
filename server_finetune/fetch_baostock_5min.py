"""用 BaoStock 抓取股票 5 分钟 K 线, 扩展历史到多 regime(2020→今), 用于鲁棒性检验。
BaoStock 5min 股票数据始于 ~2020-01(ETF/指数分钟不支持), 前复权, 单一来源保证跨年一致。
输出 schema 与 data/ashare_market_5min.parquet 完全一致: [symbol,timestamps,open,high,low,close,volume,amount]。

用法:
  python fetch_baostock_5min.py --universe /tmp/universe378.csv --start 2020-01-01 --end 2026-06-09 \
      --out data/ashare_market_5min_bs.parquet
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import time

import baostock as bs
import pandas as pd

socket.setdefaulttimeout(90)  # 防止 baostock 在死连接上 .next() 永久阻塞 -> 抛错触发重登录重试

FIELDS = "date,time,code,open,high,low,close,volume,amount"
SESSION_OK = None  # 09:35-11:30 / 13:05-15:00 自然落在 baostock 5min 内


class HardTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise HardTimeout("hard timeout (.next() 挂死)")


signal.signal(signal.SIGALRM, _alarm_handler)


def to_bs(sym: str) -> str:
    return sym[:2] + "." + sym[2:]


def relogin():
    try:
        bs.logout()
    except Exception:
        pass
    time.sleep(1.0)
    bs.login()


def fetch_one(code_bs, start, end, adjust="2", hard_timeout=120):
    """单次查询; 任何异常/服务端拒绝/挂死 -> 抛出, 由上层重登录退避重试。
    用 SIGALRM 硬超时兜底 baostock .next() 在死流上永久阻塞(socket 超时时常失效)。"""
    signal.alarm(hard_timeout)
    try:
        rs = bs.query_history_k_data_plus(code_bs, FIELDS, start_date=start, end_date=end,
                                          frequency="5", adjustflag=adjust)
        if rs.error_code != "0":
            raise RuntimeError(f"query rc={rs.error_code} {rs.error_msg}")
        rows = []
        while rs.next():
            row = rs.get_row_data()
            if row and "异常" in str(row):  # 服务端把错误塞进数据流
                raise RuntimeError("接收数据异常")
            rows.append(row)
    finally:
        signal.alarm(0)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=rs.fields)
    df["timestamps"] = pd.to_datetime(df["time"].str[:12], format="%Y%m%d%H%M")
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].dropna(
        subset=["open", "high", "low", "close"])
    return df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]


def service_ready(hard_timeout=30):
    """廉价探活: 拉 sh.600000 一周日线, 能流出行则数据服务可用。"""
    signal.alarm(hard_timeout)
    try:
        rs = bs.query_history_k_data_plus("sh.600000", "date,close",
                                          start_date="2024-01-02", end_date="2024-01-12",
                                          frequency="d", adjustflag="2")
        if rs.error_code != "0":
            return False
        n = 0
        while rs.next():
            n += 1
        return n > 0
    except Exception:
        return False
    finally:
        signal.alarm(0)


def wait_for_service(max_wait_min):
    """在数据流恢复前廉价轮询(每 3 分钟), 最长 max_wait_min 分钟; 返回是否就绪。"""
    if max_wait_min <= 0:
        return True
    t0 = time.time()
    k = 0
    while (time.time() - t0) / 60 < max_wait_min:
        relogin()
        if service_ready():
            print(f"数据服务就绪 (等待 {(time.time()-t0)/60:.1f} 分钟)", flush=True)
            return True
        k += 1
        print(f"  数据流未恢复, 第{k}次探活失败 -> 3 分钟后重试 ({(time.time()-t0)/60:.1f}min)", flush=True)
        time.sleep(180)
    return False


def fetch_robust(code_bs, start, end, adjust, max_try=6):
    """出错则重登录 + 指数退避重试。返回 (df_or_None, msg)。"""
    for k in range(max_try):
        try:
            return fetch_one(code_bs, start, end, adjust), "ok"
        except Exception as e:
            wait = min(60, 3 * (2 ** k))
            print(f"    {code_bs} 第{k+1}次失败: {e} -> 重登录退避 {wait}s", flush=True)
            relogin()
            time.sleep(wait)
    return None, "max_try_exhausted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", required=True, help="csv: symbol,sector")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-06-09")
    ap.add_argument("--adjust", default="2", help="1后复权 2前复权 3不复权")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--sleep", type=float, default=0.5, help="每只之间停顿(降限流)")
    ap.add_argument("--resume", action="store_true", help="跳过 out 中已存在的 symbol")
    ap.add_argument("--wait-for-service-min", type=int, default=0,
                    help=">0 时先廉价轮询直到 baostock 数据流恢复(自愈), 最长等待分钟数")
    args = ap.parse_args()

    uni = pd.read_csv(args.universe, dtype={"symbol": str, "sector": str})
    syms = uni["symbol"].tolist()

    parts, done = [], set()
    if args.resume and os.path.exists(args.out):
        prev = pd.read_parquet(args.out)
        done = set(prev["symbol"].unique())
        parts.append(prev)
        print(f"resume: 已有 {len(done)} 只, {len(prev)} 行")
    todo = [s for s in syms if s not in done]
    print(f"universe {len(syms)} 只 | 待抓 {len(todo)} | {args.start} -> {args.end} | adjust={args.adjust}")

    bs.login()
    if args.wait_for_service_min > 0:
        if not wait_for_service(args.wait_for_service_min):
            print(f"数据服务在 {args.wait_for_service_min} 分钟内未恢复, 退出(可稍后 --resume 重跑)", flush=True)
            bs.logout()
            return
    ok, empty, fail = 0, 0, []
    t0 = time.time()
    for i, sym in enumerate(todo):
        df, msg = fetch_robust(to_bs(sym), args.start, args.end, args.adjust)
        if df is None:
            fail.append(sym)
        elif len(df) == 0:
            empty += 1
        else:
            df.insert(0, "symbol", sym)
            parts.append(df); ok += 1
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(todo)} ok={ok} empty={empty} fail={len(fail)} "
                  f"rows={sum(len(p) for p in parts)} {time.time()-t0:.0f}s", flush=True)
        if (i + 1) % args.save_every == 0 and parts:
            pd.concat(parts, ignore_index=True).to_parquet(args.out)
        time.sleep(args.sleep)
    bs.logout()

    full = pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["symbol", "timestamps"]).sort_values(["symbol", "timestamps"]).reset_index(drop=True)
    full.to_parquet(args.out)
    nd = pd.to_datetime(full["timestamps"]).dt.date.nunique()
    print(f"\n完成: {len(full)} 行 | {full['symbol'].nunique()} 只 | 交易日 {nd} | "
          f"{full['timestamps'].min()} -> {full['timestamps'].max()}")
    print(f"本轮 ok={ok} empty={empty} fail={len(fail)}: {fail}")
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
