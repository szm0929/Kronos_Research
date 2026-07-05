"""方向⑤: Kronos 规模化 scaling law。
用官方不同规模 Kronos(mini/small/base) 零样本编码同一 big 数据 -> 下游 walk-forward RankIC + GP 净夏普,
画 "基座参数量 vs 下游信号" 曲线; 并把本地域微调 base(ashare5min_long) 作为 "域适应" 对照点。

用法:
  python scaling_law.py --seqcache data/seqbuild_market_big.npz \
      --merged data/ashare_market_5min_big.parquet --device cuda:2 --tag market_big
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
from walk_forward_bootstrap import block_bootstrap, build_sector_returns  # noqa: E402

# (name, tokenizer_repo_or_path, model_repo_or_path)
MODELS = [
    ("mini",  "hfmodels/Kronos-Tokenizer-2k",  "hfmodels/Kronos-mini"),
    ("small", "hfmodels/Kronos-Tokenizer-base", "hfmodels/Kronos-small"),
    ("base",  "hfmodels/Kronos-Tokenizer-base", "hfmodels/Kronos-base"),
    ("base_domainft", "finetuned/ashare5min_long/tokenizer/best_model",
     "finetuned/ashare5min_long/basemodel/best_model"),
]


@torch.no_grad()
def encode_last(tok, pred, X, STAMP, device, bs=4096):
    tok = tok.to(device).eval(); pred = pred.to(device).eval()
    N = len(X); d = pred.d_model
    out = np.empty((N, d), np.float32)
    for i in range(0, N, bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        sb = torch.from_numpy(STAMP[i:i + bs]).to(device)
        z = tok.encode(xb, half=True)
        _, ctx = pred.decode_s1(z[0], z[1], sb)
        out[i:i + xb.shape[0]] = ctx[:, -1, :].float().cpu().numpy()
    return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqcache", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--tag", default="market_big")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    sc = np.load(args.seqcache, allow_pickle=True)
    X, STAMP, Y = sc["X"], sc["STAMP"], sc["Y"].astype(np.float32)
    dates = np.array([pd.to_datetime(d).date() for d in sc["dates"]])
    secs = sc["secs"].astype(str); syms = sc["syms"].astype(str)
    uniq = np.array(sorted(set(dates))); d2c = {d: i for i, d in enumerate(uniq)}
    date_codes = np.array([d2c[d] for d in dates], dtype=np.int64)
    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, dict(zip(syms, secs)))

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "models": {}}
    print(f"{'model':14s} {'params(M)':>9s} {'d':>4s} {'RankIC':>8s} {'t':>6s} {'netSh':>6s} {'netAnn':>8s} {'CIlo':>7s}")
    for name, tokp, modp in MODELS:
        try:
            tok = KronosTokenizer.from_pretrained(tokp)
            pred = Kronos.from_pretrained(modp)
        except Exception as e:
            print(f"{name}: 加载失败 {e}", flush=True); continue
        npar = n_params(pred) / 1e6
        repr_ = encode_last(tok, pred, X, STAMP, device)
        del tok, pred; torch.cuda.empty_cache()
        S = walk_forward_scores_fast(repr_, Y, date_codes, secs, target_idx=2, retrain_every=20)
        S.index = [uniq[c] for c in S.index]
        ic = daily_rank_ic(S, R); icr = summarize(ic)
        best = None
        for k in [0.1, 0.2, 0.3, 0.5]:
            net, _, _, _ = run_dynamic(S, R, B, args.cost_bps / 1e4, "signal", k, shrink=0.0)
            bb = block_bootstrap(net); sh = _ann_sharpe(net)
            if best is None or sh > best[1]:
                best = (k, sh, float(net.mean() * 242), bb["ann_excess_ci95"][0], bb["p_ann_gt0"])
        d = repr_.shape[1]
        out["models"][name] = {"params_M": npar, "d_model": d, "rank_ic": icr["mean_ic"],
                               "rank_ic_t": icr["t_stat"], "best_kappa": best[0], "net_sharpe": best[1],
                               "net_ann": best[2], "net_ci_lo": best[3], "net_p_gt0": best[4]}
        print(f"{name:14s} {npar:9.1f} {d:4d} {icr['mean_ic']:8.4f} {icr['t_stat']:6.2f} "
              f"{best[1]:6.2f} {best[2]:+8.4f} {best[3]:+7.3f}", flush=True)

    json.dump(out, open(os.path.join(HERE, "data", f"scaling_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"已保存 scaling_{args.tag}.json")


if __name__ == "__main__":
    main()
