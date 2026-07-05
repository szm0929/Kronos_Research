"""方向④: 利用 Kronos 概率头的分布/不确定性特征。
从 decode_s1 的 s1_logits(末位)算预测熵、最大概率(置信度)、上下文范数, 作为不确定性特征。
对照下游 RankIC + GP 净夏普:
  (a) block3 特征单独;
  (b) block3 + 不确定性特征拼接;
  (c) 不确定性特征单独;
  (d) 置信度门控 block3 信号(低置信度日降低暴露)。

用法:
  python dist_features.py --best data/repr_market_big_best.npz --seqcache data/seqbuild_market_big.npz \
      --merged data/ashare_market_5min_big.parquet \
      --tokenizer finetuned/ashare5min_long/tokenizer/best_model \
      --predictor finetuned/ashare5min_long/basemodel/best_model --device cuda:1 --tag market_big
"""
from __future__ import annotations

import argparse
import json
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
from analyze_ic import daily_rank_ic, summarize, walk_forward_scores_fast  # noqa: E402
from cost_aware_opt import _ann_sharpe, run_dynamic  # noqa: E402
from walk_forward_bootstrap import block_bootstrap, build_sector_returns  # noqa: E402


@torch.no_grad()
def uncertainty_feats(tok, pred, X, STAMP, device, bs=4096):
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
    return np.stack([ent, mxp, cn], axis=1)  # (N,3)


def eval_repr(name, repr_, Y, date_codes, secs, uniq, R, B, cost_bps, out, gate=None):
    S = walk_forward_scores_fast(repr_, Y, date_codes, secs, target_idx=2, retrain_every=20)
    S.index = [uniq[c] for c in S.index]
    if gate is not None:
        g = gate.reindex(S.index).fillna(1.0)
        S = S.mul(g, axis=0)
    ic = daily_rank_ic(S, R); icr = summarize(ic)
    best = None
    for k in [0.1, 0.2, 0.3, 0.5]:
        net, _, _, _ = run_dynamic(S, R, B, cost_bps / 1e4, "signal", k, shrink=0.0)
        bb = block_bootstrap(net); sh = _ann_sharpe(net)
        if best is None or sh > best[1]:
            best = (k, sh, float(net.mean() * 242), bb["ann_excess_ci95"][0], bb["p_ann_gt0"])
    out[name] = {"rank_ic": icr["mean_ic"], "rank_ic_t": icr["t_stat"], "best_kappa": best[0],
                 "net_sharpe": best[1], "net_ann": best[2], "net_ci_lo": best[3], "net_p_gt0": best[4]}
    print(f"[{name}] RankIC={icr['mean_ic']:.4f}(t={icr['t_stat']:.2f}) netSh={best[1]:+.2f} "
          f"netAnn={best[2]:+.4f} CIlo={best[3]:+.3f} P>0={best[4]:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", required=True)
    ap.add_argument("--seqcache", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--tag", default="market_big")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    z = np.load(args.best, allow_pickle=True)
    repr_, Y = z["repr"].astype(np.float32), z["Y"].astype(np.float32)
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    secs = z["secs"].astype(str); syms = z["syms"].astype(str)
    sc = np.load(args.seqcache, allow_pickle=True)
    X, STAMP = sc["X"], sc["STAMP"]
    assert len(X) == len(repr_), f"顺序不匹配 {len(X)} vs {len(repr_)}"

    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred = Kronos.from_pretrained(args.predictor)
    print("算不确定性特征 ...", flush=True)
    U = uncertainty_feats(tok, pred, X, STAMP, device)
    Uz = (U - U.mean(0)) / (U.std(0) + 1e-8)

    uniq = np.array(sorted(set(dates))); d2c = {d: i for i, d in enumerate(uniq)}
    date_codes = np.array([d2c[d] for d in dates], dtype=np.int64)
    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, dict(zip(syms, secs)))

    # 置信度门控: 按日均 maxprob 分位 -> [0.5,1.0] 暴露
    conf = pd.Series(U[:, 1], index=dates).groupby(level=0).mean()
    conf = conf.reindex(uniq)
    gate = (0.5 + 0.5 * conf.rank(pct=True)).rename("gate")
    gate.index = uniq

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "signals": {}}
    eval_repr("block3_only", repr_, Y, date_codes, secs, uniq, R, B, args.cost_bps, out["signals"])
    eval_repr("block3_plus_unc", np.concatenate([repr_, Uz], axis=1), Y, date_codes, secs, uniq, R, B,
              args.cost_bps, out["signals"])
    eval_repr("unc_only", Uz, Y, date_codes, secs, uniq, R, B, args.cost_bps, out["signals"])
    eval_repr("block3_confgate", repr_, Y, date_codes, secs, uniq, R, B, args.cost_bps, out["signals"],
              gate=gate)

    json.dump(out, open(os.path.join(HERE, "data", f"dist_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"已保存 dist_{args.tag}.json")


if __name__ == "__main__":
    main()
