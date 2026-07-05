"""方向②: Kronos 多层特征探针。
批量编码上午序列, 用 forward hook 抓 12 个 transformer block + 末层 norm 共 13 组特征(末位),
逐层跑下游 walk-forward Ridge -> 行业信号 -> 截面 RankIC + GP 1.5bps 净夏普, 找最优层/层组合。
特征驻内存(机器 ~1TB RAM), 只落盘汇总 + 末层 repr(供方向③融合)。

用法:
  python kronos_layer_probe.py --merged data/ashare_market_5min_big.parquet \
      --labels data/labels_market_5min_big.parquet \
      --tokenizer finetuned/ashare5min_long/tokenizer/best_model \
      --predictor finetuned/ashare5min_long/basemodel/best_model \
      --tag market_big --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, HERE)

from model import KronosTokenizer, Kronos  # noqa: E402
from analyze_ic import daily_rank_ic, summarize, walk_forward_scores_fast  # noqa: E402
from cost_aware_opt import _ann_sharpe, run_dynamic  # noqa: E402
from walk_forward_bootstrap import build_sector_returns  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
TASKS = ["ret_pm", "style_mom", "sector_rot"]
MORNING_START, MORNING_END = "09:30", "11:30"
SEQ_LEN = 22


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def build_sequences(merged, labels):
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])
    X, STAMP, Y, DATES, SYMS, SECS = [], [], [], [], [], []
    n = 0
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < SEQ_LEN:
            continue
        m = m.iloc[-SEQ_LEN:]
        X.append(zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32)))
        ts = m["timestamps"]
        STAMP.append(np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday,
                               ts.dt.day, ts.dt.month], axis=1).astype(np.float32))
        row = lab.loc[(sym, date)]
        Y.append([float(row[t]) for t in TASKS])
        DATES.append(date); SYMS.append(str(sym)); SECS.append(str(row["sector"]))
        n += 1
        if n % 50000 == 0:
            print(f"  build_seq {n} ...", flush=True)
    return (np.asarray(X, np.float32), np.asarray(STAMP, np.float32), np.asarray(Y, np.float32),
            np.array(DATES), np.array(SYMS), np.array(SECS))


@torch.no_grad()
def encode_layers(tok, pred, X, STAMP, device, bs=4096):
    """返回 layer_feats: (L, N, d) 末位特征, L=12 block + 1 末层 norm。"""
    tok = tok.to(device).eval(); pred = pred.to(device).eval()
    n_layers = len(pred.transformer); d = pred.d_model
    feats_hook = {}

    def mk_hook(i):
        def hook(mod, inp, out):
            feats_hook[i] = out[:, -1, :].detach()
        return hook
    handles = [pred.transformer[i].register_forward_hook(mk_hook(i)) for i in range(n_layers)]

    N = len(X)
    out_layers = [np.empty((N, d), np.float32) for _ in range(n_layers + 1)]  # +1 末层 norm
    import time as _t
    t0 = _t.time()
    for i in range(0, N, bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        sb = torch.from_numpy(STAMP[i:i + bs]).to(device)
        z = tok.encode(xb, half=True)
        _, ctx = pred.decode_s1(z[0], z[1], sb)              # ctx = 末层 norm 输出
        for L in range(n_layers):
            out_layers[L][i:i + xb.shape[0]] = feats_hook[L].float().cpu().numpy()
        out_layers[n_layers][i:i + xb.shape[0]] = ctx[:, -1, :].float().cpu().numpy()
        if (i // bs) % 20 == 0:
            print(f"  encode {i}/{N} {_t.time()-t0:.0f}s", flush=True)
    for h in handles:
        h.remove()
    return out_layers  # list of (N,d), len = n_layers+1


def eval_layer(repr_, Y, date_codes, secs, uniq_dates, R, B, cost=1.5e-4, retrain_every=20):
    S = walk_forward_scores_fast(repr_, Y, date_codes, secs, target_idx=2, retrain_every=retrain_every)
    S.index = [uniq_dates[c] for c in S.index]
    ic = daily_rank_ic(S, R); icr = summarize(ic)
    best = None
    for k in [0.1, 0.2, 0.3, 0.5]:
        net, gross, turn, du = run_dynamic(S, R, B, cost, "signal", k, shrink=0.0)
        sh = _ann_sharpe(net)
        if best is None or sh > best[1]:
            best = (k, sh, float(net.mean() * 242))
    return icr["mean_ic"], icr["t_stat"], best[0], best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--tag", default="market_big")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels)
    print("构建序列 ...", flush=True)
    X, STAMP, Y, dates, syms, secs = build_sequences(merged, labels)
    print(f"样本 {len(Y)}", flush=True)

    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred = Kronos.from_pretrained(args.predictor)
    print(f"编码 (d={pred.d_model}, {len(pred.transformer)} 层) ...", flush=True)
    layer_feats = encode_layers(tok, pred, X, STAMP, device)
    n_layers = len(pred.transformer)

    uniq = np.array(sorted(set(dates)))
    d2c = {d: i for i, d in enumerate(uniq)}
    date_codes = np.array([d2c[d] for d in dates], dtype=np.int64)
    sym2sec = dict(zip(syms, secs))
    R, B = build_sector_returns(merged, sym2sec)

    names = [f"block{L}" for L in range(n_layers)] + ["final_norm"]
    out = {"tag": args.tag, "n_samples": int(len(Y)), "layers": {}}
    print(f"\n{'layer':12s} {'RankIC':>8s} {'t':>6s} {'bestK':>5s} {'netSh':>6s} {'netAnn':>8s}")
    best_layer = None
    for L, nm in enumerate(names):
        ic_m, ic_t, k, sh, ann = eval_layer(layer_feats[L], Y, date_codes, secs, uniq, R, B,
                                            retrain_every=args.retrain_every)
        out["layers"][nm] = {"rank_ic": ic_m, "rank_ic_t": ic_t,
                             "best_kappa": k, "net_sharpe": sh, "net_ann": ann}
        print(f"{nm:12s} {ic_m:8.4f} {ic_t:6.2f} {k:5.1f} {sh:6.2f} {ann:+8.4f}", flush=True)
        if best_layer is None or sh > best_layer[1]:
            best_layer = (nm, sh, L)
    out["best_layer"] = best_layer[0]
    print(f"\n最优层(净夏普): {best_layer[0]} netSh={best_layer[1]:.2f}", flush=True)

    # 存最优层 + 末层 repr(供方向③融合)
    np.savez_compressed(os.path.join(HERE, "data", f"repr_{args.tag}_best.npz"),
                        repr=layer_feats[best_layer[2]].astype(np.float32), Y=Y,
                        dates=np.array([str(d) for d in dates]), syms=syms, secs=secs)
    np.savez_compressed(os.path.join(HERE, "data", f"repr_{args.tag}.npz"),
                        repr=layer_feats[n_layers].astype(np.float32), Y=Y,
                        dates=np.array([str(d) for d in dates]), syms=syms, secs=secs)
    json.dump(out, open(os.path.join(HERE, "data", f"layerprobe_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"已保存 layerprobe_{args.tag}.json + repr_{args.tag}{{,_best}}.npz")


if __name__ == "__main__":
    main()
