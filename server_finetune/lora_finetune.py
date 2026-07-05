"""方向①: 对 Kronos predictor 做 LoRA 参数高效微调(端到端对齐下游任务)。
- tokenizer 冻结, 预算离散 token(s1,s2); 对 predictor 的注意力/FFN Linear 注入 LoRA;
- 只训 LoRA + 轻量回归头(832->3 任务, 标准化 MSE), 扩窗单切分 + 多 seed 平均;
- OOS 预测 sector_rot 分数 -> (date,sector) 信号, 同口径 RankIC + GP 1.5bps 净夏普 + bootstrap。
对照: 冻结 Kronos(block3 Ridge) 与从零 TF。

用法:
  python lora_finetune.py --merged data/ashare_market_5min_big.parquet \
      --labels data/labels_market_5min_big.parquet \
      --tokenizer finetuned/ashare5min_long/tokenizer/best_model \
      --predictor finetuned/ashare5min_long/basemodel/best_model \
      --r 8 --seeds 0,1,2 --tag market_big --device cuda:2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, HERE)

from model import KronosTokenizer, Kronos  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from analyze_ic import daily_rank_ic, summarize  # noqa: E402
from cost_aware_opt import _ann_sharpe, run_dynamic  # noqa: E402
from walk_forward_bootstrap import block_bootstrap, build_sector_returns  # noqa: E402
from kronos_layer_probe import build_sequences  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "w1", "w2", "w3"]


class Head(nn.Module):
    def __init__(self, d, n=3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, n))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def tokenize_all(tok, X, STAMP, device, bs=8192):
    tok = tok.to(device).eval()
    N = len(X); T = X.shape[1]
    S1 = np.empty((N, T), np.int64); S2 = np.empty((N, T), np.int64)
    for i in range(0, N, bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        z = tok.encode(xb, half=True)
        S1[i:i + xb.shape[0]] = z[0].cpu().numpy()
        S2[i:i + xb.shape[0]] = z[1].cpu().numpy()
    return S1, S2


def run_seed(sd, pred_state, tok_meta, S1, S2, STAMP, Yn, tr, va, device, r, alpha,
             epochs, bs, lr):
    torch.manual_seed(sd); np.random.seed(sd)
    pred = Kronos.from_pretrained(pred_state)
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=LORA_TARGETS,
                     lora_dropout=0.05, bias="none")
    pred = get_peft_model(pred, cfg).to(device)
    base = pred.base_model.model
    head = Head(base.d_model).to(device)
    params = [p for p in pred.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    s1t = torch.from_numpy(S1); s2t = torch.from_numpy(S2)
    stt = torch.from_numpy(STAMP); yt = torch.from_numpy(Yn)
    tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]

    def fwd(idx):
        b1 = s1t[idx].to(device); b2 = s2t[idx].to(device)
        bs_ = stt[idx].to(device)
        _, ctx = base.decode_s1(b1, b2, bs_)
        return head(ctx[:, -1, :])

    best, best_pred, wait = 1e9, None, 0
    for ep in range(epochs):
        pred.train(); head.train(); np.random.shuffle(tr_idx)
        for i in range(0, len(tr_idx), bs):
            idx = tr_idx[i:i + bs]
            loss = lossf(fwd(idx), yt[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        pred.eval(); head.eval()
        with torch.no_grad():
            pv = []
            for i in range(0, len(va_idx), 4096):
                pv.append(fwd(va_idx[i:i + 4096]).cpu().numpy())
            pv = np.concatenate(pv)
            vl = float(np.mean((pv - Yn[va_idx]) ** 2))
        print(f"  seed{sd} ep{ep} val_mse={vl:.4f}", flush=True)
        if vl < best:
            best, best_pred, wait = vl, pv, 0
        else:
            wait += 1
            if wait >= 3:
                break
    del pred, head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_pred


def eval_sig(name, S, R, B, cost_bps, out):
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
    ap.add_argument("--merged", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--seqcache", default="")
    ap.add_argument("--tag", default="market_big")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]

    merged = pd.read_parquet(args.merged); labels = pd.read_parquet(args.labels)
    if args.seqcache and os.path.exists(args.seqcache):
        print(f"载入序列缓存 {args.seqcache}", flush=True)
        z = np.load(args.seqcache, allow_pickle=True)
        X, STAMP, Y = z["X"], z["STAMP"], z["Y"]
        dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
        syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    else:
        print("构建序列 ...", flush=True)
        X, STAMP, Y, dates, syms, secs = build_sequences(merged, labels)
        if args.seqcache:
            np.savez_compressed(args.seqcache, X=X, STAMP=STAMP, Y=Y,
                                dates=np.array([str(d) for d in dates]), syms=syms, secs=secs)
            print(f"已缓存序列 {args.seqcache}", flush=True)
    print(f"样本 {len(Y)}", flush=True)
    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    print("tokenize ...", flush=True)
    t0 = time.time()
    S1, S2 = tokenize_all(tok, X, STAMP, device)
    print(f"tokenize done {time.time()-t0:.0f}s", flush=True)
    del tok
    torch.cuda.empty_cache()

    uniq = np.array(sorted(set(dates))); cut = uniq[int(len(uniq) * args.train_frac)]
    tr, va = dates < cut, dates >= cut
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yn = ((Y - y_mean) / y_std).astype(np.float32)
    print(f"train {tr.sum()} / val {va.sum()} | 验证日 {len(set(dates[va]))}", flush=True)

    preds = []
    for sd in seeds:
        preds.append(run_seed(sd, args.predictor, None, S1, S2, STAMP, Yn, tr, va,
                              device, args.r, args.alpha, args.epochs, args.bs, args.lr))
    pv = np.mean(preds, axis=0)   # (n_val, 3)

    dv, sv = dates[va], secs[va]
    sig = pd.DataFrame({"date": dv, "sector": sv, "score": pv[:, 2]})
    S = sig.groupby(["date", "sector"])["score"].mean().unstack("sector").sort_index()
    R, B = build_sector_returns(merged, dict(zip(syms, secs)))
    R.index = [pd.to_datetime(d).date() if not isinstance(d, type(S.index[0])) else d for d in R.index]

    out = {"tag": args.tag, "r": args.r, "n_val": int(va.sum()), "signals": {}}
    eval_sig("lora_kronos", S, R, B, args.cost_bps, out["signals"])
    sig.to_parquet(os.path.join(HERE, "data", f"benchsig_{args.tag}_lora.parquet"))
    json.dump(out, open(os.path.join(HERE, "data", f"lora_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"已保存 benchsig_{args.tag}_lora.parquet + lora_{args.tag}.json")


if __name__ == "__main__":
    main()
