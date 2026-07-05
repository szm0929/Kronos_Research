"""对比不同编码器表征(npz)的下游 mean IC —— 与 train_downstream 同口径(MLP 头 + 多 seed + 早停)。

仅吃 export_repr.py 产出的 npz(repr/Y/dates), 本地 CPU 秒级, 用来回答
「更长 lookback / 不同微调」是否真的提升下游 mean IC。

用法:
  python compare_ic.py data/repr_enc95.npz data/repr_long.npz
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

TASKS = ["ret_pm", "style_mom", "sector_rot"]


class MLPHead(nn.Module):
    def __init__(self, d_in, n_tasks=3, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks))

    def forward(self, x):
        return self.net(x)


def ic(p, t):
    if len(p) < 5 or np.std(p) == 0:
        return float("nan")
    r, _ = spearmanr(p, t)
    return float(r)


def run(npz_path, seeds=(0, 1, 2), epochs=80, patience=8, train_frac=0.8):
    z = np.load(npz_path, allow_pickle=True)
    REPR, Y = z["repr"].astype(np.float32), z["Y"].astype(np.float32)
    dates = np.array([str(d) for d in z["dates"]])
    uniq = np.array(sorted(np.unique(dates)))
    cut = uniq[int(len(uniq) * train_frac)]
    tr, va = dates < cut, dates >= cut
    ymu, ysd = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yn = (Y - ymu) / ysd

    xt = torch.tensor(REPR); yt = torch.tensor(Yn)
    tri = np.where(tr)[0]; vai = torch.tensor(np.where(va)[0])
    rows = []
    for sd in seeds:
        np.random.seed(sd); torch.manual_seed(sd)
        m = MLPHead(REPR.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
        lossf = nn.MSELoss(); best, bp, wait = 1e9, None, 0
        for _ in range(epochs):
            m.train(); np.random.shuffle(tri)
            for i in range(0, len(tri), 128):
                b = torch.tensor(tri[i:i + 128])
                loss = lossf(m(xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = lossf(m(xt[vai]), yt[vai]).item(); pv = m(xt[vai]).numpy()
            if vl < best:
                best, bp, wait = vl, pv, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        ics = [ic(bp[:, k], Y[va][:, k]) for k in range(3)]
        rows.append([float(np.nanmean(ics))] + ics)
    arr = np.array(rows); mean, std = arr.mean(0), arr.std(0)
    return mean, std, int(va.sum())


def main():
    paths = sys.argv[1:] or ["data/repr_enc95.npz", "data/repr_long.npz"]
    print(f"{'npz':28s} {'mean IC':>14s}  " + "  ".join(f"{t:>10s}" for t in TASKS))
    for p in paths:
        mean, std, nv = run(p)
        name = p.split("/")[-1]
        print(f"{name:28s} {mean[0]:.4f}±{std[0]:.3f}  " +
              "  ".join(f"{mean[k+1]:>6.4f}" for k in range(3)) + f"   (val={nv})")


if __name__ == "__main__":
    main()
