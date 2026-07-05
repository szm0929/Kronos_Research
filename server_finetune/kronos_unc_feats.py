"""为因子词表补充 Kronos 概率头的「分布/不确定性」特征(熵 / 置信度 / 上下文范数),
与 factor_feats 的 (股·日) 严格对齐, 供第二轮 LLM 演化检验 Kronos 特征是否带来正交增益。

用法:
  python kronos_unc_feats.py --merged data/ashare_market_5min_bs.parquet \
      --feats data/factor_feats_bs.parquet \
      --tokenizer finetuned/ashare5min_long/tokenizer/best_model \
      --predictor finetuned/ashare5min_long/basemodel/best_model \
      --device cuda:0 --out data/kronos_unc_bs.parquet
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, HERE)

from model import KronosTokenizer, Kronos  # noqa: E402

MORNING_START, MORNING_END = "09:30", "11:30"
PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
T_FIX = 22


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


@torch.no_grad()
def unc_batch(tok, pred, X, STAMP, device, bs=2048):
    tok = tok.to(device).eval(); pred = pred.to(device).eval()
    N = len(X)
    ent = np.empty(N, np.float32); mxp = np.empty(N, np.float32); cn = np.empty(N, np.float32)
    for i in range(0, N, bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        sb = torch.from_numpy(STAMP[i:i + bs]).to(device)
        z = tok.encode(xb, half=True)
        logits, ctx = pred.decode_s1(z[0], z[1], sb)
        lp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
        p = lp.exp()
        ent[i:i + xb.shape[0]] = (-(p * lp).sum(-1)).cpu().numpy()
        mxp[i:i + xb.shape[0]] = p.max(-1).values.cpu().numpy()
        cn[i:i + xb.shape[0]] = ctx[:, -1, :].float().norm(dim=-1).cpu().numpy()
        if (i // bs) % 20 == 0:
            print(f"  unc {i}/{N}", flush=True)
    return ent, mxp, cn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-bars", type=int, default=12)
    ap.add_argument("--xcache", default="", help="X/STAMP 缓存(多模型复用, 免重复15min构建)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    if args.xcache and os.path.exists(args.xcache):
        z = np.load(args.xcache, allow_pickle=True)
        X, STAMP = z["X"], z["STAMP"]
        KEYS = list(zip(z["syms"].astype(str), z["dates"].astype(str)))
        print(f"[xcache] 载入 {args.xcache}  样本 {len(X)} 形状 {X.shape}", flush=True)
    else:
        tgt = pd.read_parquet(args.feats, columns=["symbol", "date"])
        tgt["symbol"] = tgt["symbol"].astype(str)
        want = set(zip(tgt["symbol"], tgt["date"]))
        print(f"目标样本 {len(want)}", flush=True)

        m = pd.read_parquet(args.merged, columns=["symbol", "timestamps"] + PRICE_VOL_COLS)
        m["timestamps"] = pd.to_datetime(m["timestamps"])
        m["hm"] = m["timestamps"].dt.strftime("%H:%M")
        m["date"] = m["timestamps"].dt.strftime("%Y-%m-%d")
        m["symbol"] = m["symbol"].astype(str)
        m = m[(m["hm"] > MORNING_START) & (m["hm"] <= MORNING_END)]

        X, STAMP, KEYS = [], [], []
        for (sym, date), g in m.groupby(["symbol", "date"], sort=False):
            if (sym, date) not in want or len(g) < args.min_bars:
                continue
            g = g.sort_values("timestamps")
            arr = zscore_clip(g[PRICE_VOL_COLS].values.astype(np.float32))
            ts = g["timestamps"]
            st = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday, ts.dt.day, ts.dt.month],
                          axis=1).astype(np.float32)
            if len(arr) >= T_FIX:
                arr = arr[-T_FIX:]; st = st[-T_FIX:]
            else:                                        # 前向 pad 到 T_FIX
                pad = T_FIX - len(arr)
                arr = np.concatenate([np.repeat(arr[:1], pad, 0), arr], 0)
                st = np.concatenate([np.repeat(st[:1], pad, 0), st], 0)
            X.append(arr); STAMP.append(st); KEYS.append((sym, date))
        X = np.asarray(X, np.float32); STAMP = np.asarray(STAMP, np.float32)
        if args.xcache:
            np.savez(args.xcache, X=X, STAMP=STAMP,
                     syms=np.array([k[0] for k in KEYS]), dates=np.array([k[1] for k in KEYS]))
            print(f"[xcache] 已存 {args.xcache}", flush=True)
    print(f"编码样本 {len(X)}  形状 {X.shape}", flush=True)

    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred = Kronos.from_pretrained(args.predictor)
    ent, mxp, cn = unc_batch(tok, pred, X, STAMP, device)

    df = pd.DataFrame({"symbol": [k[0] for k in KEYS], "date": [k[1] for k in KEYS],
                       "kro_ent": ent, "kro_mxp": mxp, "kro_cn": cn})
    df.to_parquet(args.out)
    print(f"已保存 {args.out}  形状 {df.shape}", flush=True)


if __name__ == "__main__":
    main()
