"""生成式 MC-rollout 信号(最对齐 Kronos 论文的用法, 本项目此前从未使用):
不再只取编码器隐状态做 probing, 而是用 KronosPredictor 自回归【生成下午 K 线】,
解码得到预测下午收盘路径 -> 预测下午收益 = pred_close_end / 上午末收盘 - 1 -> 行业聚合做分数。
无需训练(生成式), 与学习型方法对齐: 只对 OOS 窗口(>=第120个交易日)产出信号。
产出 data/benchsig_<tag>.parquet([date,sector,score])。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, os.path.join(REPO, "demo"))

from model import KronosTokenizer, Kronos, KronosPredictor  # noqa: E402

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]
MORNING_END = "11:30"
T_FIX = 22
TRAIN_MIN = 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--sample-count", type=int, default=5)
    ap.add_argument("--tag", default="genroll_etf_v2")
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab_df = pd.read_parquet(args.labels)
    sym2sec = lab_df.groupby("symbol")["sector"].first().astype(str).to_dict()
    labels = lab_df.set_index(["symbol", "date"])

    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    mdl = Kronos.from_pretrained(args.predictor)
    predictor = KronosPredictor(mdl, tok, device=device, max_context=512)

    uniq = np.array(sorted(merged["date"].unique()))
    rows = []
    for di, date in enumerate(uniq):
        if di < TRAIN_MIN:
            continue
        day = merged[merged["date"] == date]
        morn = day[day["hm"] <= MORNING_END]
        aft = day[day["hm"] > MORNING_END]
        if len(aft) == 0:
            continue
        # 统一下午时间网格(取该日下午根数最多的标的为基准)
        pred_len = int(aft.groupby("symbol").size().max())
        if pred_len < 4:
            continue
        df_list, xts_list, yts_list, metas = [], [], [], []
        for sym, g in morn.groupby("symbol"):
            key = (sym, date)
            if key not in labels.index:
                continue
            gm = g.sort_values("timestamps")
            if len(gm) < T_FIX:
                continue
            gm = gm.iloc[-T_FIX:]
            ga = aft[aft["symbol"] == sym].sort_values("timestamps")
            if len(ga) < pred_len:
                continue
            df_list.append(gm[PRICE_COLS].reset_index(drop=True))
            xts_list.append(pd.Series(gm["timestamps"].values))
            yts_list.append(pd.Series(ga["timestamps"].values[:pred_len]))
            metas.append((sym, float(gm["close"].values[-1])))
        if not df_list:
            continue
        try:
            preds = predictor.predict_batch(df_list, xts_list, yts_list, pred_len=pred_len,
                                            T=1.0, top_p=0.9, sample_count=args.sample_count, verbose=False)
        except Exception as e:
            print(f"  {date} 跳过: {e}")
            continue
        for (sym, last_close), pdf in zip(metas, preds):
            sec = sym2sec.get(sym)
            if sec is None:
                continue
            pred_close_end = float(pdf["close"].values[-1])
            score = pred_close_end / (last_close + 1e-9) - 1.0
            rows.append((date, str(sec), score))
        if di % 20 == 0:
            print(f"  rollout {di}/{len(uniq)} date={date} n={len(df_list)}", flush=True)

    df = pd.DataFrame(rows, columns=["date", "sector", "score"])
    Sf = df.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()
    Sf = Sf.sub(Sf.mean(1), axis=0).div(Sf.std(1).replace(0, np.nan), axis=0).fillna(0.0)
    long = Sf.stack().rename("score").reset_index()
    long.columns = ["date", "sector", "score"]
    out = os.path.join(HERE, "data", f"benchsig_{args.tag}.parquet")
    long.to_parquet(out)
    print(f"已保存 {out}  形状 {long.shape}")


if __name__ == "__main__":
    main()
