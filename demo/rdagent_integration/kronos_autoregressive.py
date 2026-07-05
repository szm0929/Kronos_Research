"""把官方 Kronos small/base 自回归预测接入对比框架 (任务: small/base 真实预测器对比)。

方法 (与 compare_frameworks 同回测口径):
  - 对每股每个测试日: 取上午 09:31-11:30 分钟K线作为输入,
    用 KronosPredictor 自回归预测下午前 pred_len 根分钟K线;
  - 打分 = 预测的下午走势收益 (pred_close 末/首 - 1) -> 横截面排序选股;
  - 回测标签仍是真实下午收益 (13:00->15:00, afternoon_returns 缓存), top30% 多空。

这是 Kronos 官方 small/base 预测器的「真刀真枪」对比 (zero-shot, 无需训练)。
CPU 单次预测约 1.4s(len30)/2.6s(len60); 全量 48x39 天约 0.5-1.5 小时。

用法 (.venv-kronos, 有 torch):
  python rdagent_integration/kronos_autoregressive.py --model kronos-small --pred-len 60
  python rdagent_integration/kronos_autoregressive.py --model kronos-base  --pred-len 60
  python rdagent_integration/kronos_autoregressive.py --model kronos-small --limit-stocks 2 --limit-days 3   # 小规模验证
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
if str(DEMO_DIR.parent / "Kronos-master") not in sys.path:
    sys.path.insert(0, str(DEMO_DIR.parent / "Kronos-master"))

import config  # noqa: E402
import universe  # noqa: E402
from rdagent_integration.compare_frameworks import backtest, load_afternoon, TRAIN_FRAC  # noqa: E402

OHLCV = ["open", "high", "low", "close", "volume", "amount"]


def test_dates() -> set:
    """与对比框架一致: 全交易日按时间排序后 30% 为测试集。"""
    aft = load_afternoon()
    dates = np.sort(aft.index.get_level_values("datetime").unique())
    cut = int(len(dates) * TRAIN_FRAC)
    return set(pd.to_datetime(dates[cut:]))


def build_predictor(model_key: str, device: str):
    from model import Kronos, KronosTokenizer, KronosPredictor

    cfg = config.KRONOS_MODELS[model_key]
    tok = KronosTokenizer.from_pretrained(cfg["tokenizer"])
    mdl = Kronos.from_pretrained(cfg["model"])
    return KronosPredictor(mdl, tok, device=device, max_context=cfg["max_context"])


def predict_scores(model_key, device, pred_len, limit_stocks, limit_days) -> pd.Series:
    predictor = build_predictor(model_key, device)
    tdates = test_dates()
    syms = universe.UNIVERSE[:limit_stocks] if limit_stocks else universe.UNIVERSE

    rows = []
    t_start = time.time()
    n_pred = 0
    for si, sym in enumerate(syms):
        p = config.CACHE_DIR / "minute" / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p).copy()
        df["date"] = df["timestamps"].dt.normalize()
        df["hm"] = df["timestamps"].dt.strftime("%H:%M")
        inst = sym.upper()
        day_count = 0
        for date, g in df.groupby("date"):
            if pd.Timestamp(date) not in tdates:
                continue
            if limit_days and day_count >= limit_days:
                break
            g = g.sort_values("timestamps")
            morning = g[(g["hm"] >= "09:31") & (g["hm"] <= "11:30")]
            aft = g[g["hm"] > "13:00"]
            if len(morning) < 30 or len(aft) < pred_len:
                continue
            x_df = morning[OHLCV].reset_index(drop=True)
            x_ts = morning["timestamps"].reset_index(drop=True)
            y_ts = aft["timestamps"].iloc[:pred_len].reset_index(drop=True)
            try:
                pred = predictor.predict(df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
                                         pred_len=pred_len, T=1.0, top_p=0.9,
                                         sample_count=1, verbose=False)
                pc = pred["close"].values
                score = float(pc[-1] / pc[0] - 1) if pc[0] != 0 else 0.0
            except Exception as e:
                print(f"  [skip] {inst} {date}: {e}")
                continue
            rows.append({"datetime": pd.Timestamp(date), "instrument": inst, "score": score})
            n_pred += 1
            day_count += 1
        el = time.time() - t_start
        print(f"  [{model_key}] {si+1}/{len(syms)} {inst} 累计预测 {n_pred} 次, 用时 {el:.0f}s")

    if not rows:
        return pd.Series(dtype=float)
    s = pd.DataFrame(rows).set_index(["datetime", "instrument"])["score"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kronos-small", choices=list(config.KRONOS_MODELS))
    ap.add_argument("--pred-len", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-stocks", type=int, default=0)
    ap.add_argument("--limit-days", type=int, default=0)
    args = ap.parse_args()

    print(f"== Kronos 自回归预测对比: {args.model} pred_len={args.pred_len} device={args.device} ==")
    scores = predict_scores(args.model, args.device, args.pred_len,
                            args.limit_stocks, args.limit_days)
    if scores.empty:
        print("无预测结果")
        return

    cache = config.CACHE_DIR / f"ar_scores_{args.model}_len{args.pred_len}.parquet"
    scores.to_frame("score").to_parquet(cache)

    aft = load_afternoon()
    res = backtest(scores, aft)
    out = config.CACHE_DIR / f"ar_result_{args.model}_len{args.pred_len}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n=== {args.model} 自回归预测 分钟回测 ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
    print(f"打分缓存: {cache}\n结果: {out}")


if __name__ == "__main__":
    main()
