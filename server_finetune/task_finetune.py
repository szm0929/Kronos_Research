"""P1 任务对齐微调(最有原理性的架构升级)。

把「冻结 Kronos 编码器 + Ridge 头」换成「端到端微调编码器 + 预测头,直接优化下游三标签」:
  - tokenizer 冻结(KL 量化稳定),predictor(decode_s1 的 embedding+time+transformer+norm)+ MLP 头 可训练;
  - 在 1456 股大样本的【前 train_frac 时段】上按 ret_pm/style_mom/sector_rot 多任务 MSE 训练(内部再切早停);
  - 严格防泄露:编码器只见前段日期,后段(及 zero-shot 的 ETF v2 全段)都是编码器 OOS。

三阶段(--phase):
  tokenize : 冻结 tokenizer 把每股每日上午序列 -> (s1,s2,stamp,Y,date,sym,sec) token 缓存(只跑一次)。
  finetune : 载入 token 缓存, 时序前段训 predictor+head, 存到 --out-pred。
  export   : 载入 token 缓存 + 指定 predictor(原始或微调), decode_s1 取末位 832 维 -> repr npz。
             同一份缓存分别用「原始」「微调」predictor 导出 -> 干净的受控对比。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, os.path.join(REPO, "demo"))
sys.path.insert(0, HERE)

from model import KronosTokenizer, Kronos  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
TASKS = ["ret_pm", "style_mom", "sector_rot"]
MORNING_START, MORNING_END = "09:30", "11:30"
T_FIX = 22  # 固定上午窗口(5 分钟 09:35-11:30 约 24 根, 取末 22 根, 无需 padding)


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# =========================== 阶段 1: tokenize 缓存 ===========================
@torch.no_grad()
def phase_tokenize(args, device):
    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels)
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])

    X, ST, Y, DATES, SYMS, SECS = [], [], [], [], [], []
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < T_FIX:
            continue
        m = m.iloc[-T_FIX:]
        x = zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32))
        ts = m["timestamps"]
        stamp = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday, ts.dt.day, ts.dt.month], axis=1).astype(np.float32)
        row = lab.loc[(sym, date)]
        X.append(x); ST.append(stamp)
        Y.append([float(row[t]) for t in TASKS])
        DATES.append(str(date)); SYMS.append(sym); SECS.append(str(row["sector"]))
    X = np.asarray(X, np.float32); ST = np.asarray(ST, np.float32)
    print(f"样本 {len(X)}  上午窗 T={T_FIX}")

    tok = KronosTokenizer.from_pretrained(args.tokenizer).to(device).eval()
    S1, S2 = [], []
    bs = 1024
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        z = tok.encode(xb, half=True)
        S1.append(z[0].cpu().numpy().astype(np.int32))
        S2.append(z[1].cpu().numpy().astype(np.int32))
        if (i // bs) % 50 == 0:
            print(f"  tokenize {i}/{len(X)}")
    S1 = np.concatenate(S1); S2 = np.concatenate(S2)
    np.savez_compressed(args.cache, s1=S1, s2=S2, stamp=ST.astype(np.float32),
                        Y=np.asarray(Y, np.float32), dates=np.asarray(DATES),
                        syms=np.asarray(SYMS), secs=np.asarray(SECS))
    print(f"已缓存 {args.cache}  s1={S1.shape} s2={S2.shape}")


# =========================== 模型: predictor + head ===========================
class TaskModel(nn.Module):
    def __init__(self, predictor, d_model, n_tasks=3, hidden=256, dropout=0.2):
        super().__init__()
        self.predictor = predictor
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks))

    def forward(self, s1, s2, stamp):
        _, ctx = self.predictor.decode_s1(s1, s2, stamp)
        return self.head(ctx[:, -1])         # [B, n_tasks]

    def repr_last(self, s1, s2, stamp):
        _, ctx = self.predictor.decode_s1(s1, s2, stamp)
        return ctx[:, -1]


def load_cache(path):
    z = np.load(path, allow_pickle=True)
    return (z["s1"].astype(np.int64), z["s2"].astype(np.int64), z["stamp"].astype(np.float32),
            z["Y"].astype(np.float32), z["dates"].astype(str), z["syms"].astype(str), z["secs"].astype(str))


# =========================== 阶段 2: finetune ===========================
def phase_finetune(args, device):
    s1, s2, stamp, Y, dates, syms, secs = load_cache(args.cache)
    uniq = np.array(sorted(np.unique(dates)))
    cut = uniq[int(len(uniq) * args.train_frac)]
    enc_train = dates < cut                       # 编码器只见前段
    # 前段内部再切 val(早停): 前段的最后 15% 日期做 val
    tr_dates = uniq[uniq < cut]
    vcut = tr_dates[int(len(tr_dates) * 0.85)]
    tr = dates < vcut
    va = (dates >= vcut) & (dates < cut)
    print(f"编码器训练前段 {enc_train.sum()} (train {tr.sum()} / val {va.sum()}) | OOS(后段) {(~enc_train).sum()} | cut={cut}")

    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yn = (Y - y_mean) / y_std

    s1t = torch.as_tensor(s1, device=device); s2t = torch.as_tensor(s2, device=device)
    stt = torch.as_tensor(stamp, device=device); yt = torch.as_tensor(Yn, device=device)
    tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]

    set_seed(args.seed)
    predictor = Kronos.from_pretrained(args.predictor)
    model = TaskModel(predictor, predictor.d_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.MSELoss()
    bs = args.batch_size
    best, best_state, wait = 1e9, None, 0
    for ep in range(args.epochs):
        model.train(); np.random.shuffle(tr_idx)
        tot = 0.0
        for i in range(0, len(tr_idx), bs):
            b = torch.as_tensor(tr_idx[i:i + bs], device=device)
            pred = model(s1t[b], s2t[b], stt[b])
            loss = lossf(pred, yt[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(va_idx), bs):
                b = torch.as_tensor(va_idx[i:i + bs], device=device)
                vl += lossf(model(s1t[b], s2t[b], stt[b]), yt[b]).item() * len(b)
            vl /= max(len(va_idx), 1)
        print(f"  ep{ep:03d} train_mse={tot/max(len(tr_idx),1):.5f} val_mse={vl:.5f}", flush=True)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  早停 @ ep{ep} (best val_mse={best:.5f})"); break
    model.load_state_dict(best_state)
    os.makedirs(args.out_pred, exist_ok=True)
    model.predictor.save_pretrained(args.out_pred)
    torch.save({"head": model.head.state_dict(), "y_mean": y_mean, "y_std": y_std,
                "cut": str(cut), "best_val_mse": best}, os.path.join(args.out_pred, "head.pt"))
    print(f"已保存微调 predictor -> {args.out_pred}  best_val_mse={best:.5f}")


# =========================== 阶段 3: export repr ===========================
@torch.no_grad()
def phase_export(args, device):
    s1, s2, stamp, Y, dates, syms, secs = load_cache(args.cache)
    predictor = Kronos.from_pretrained(args.predictor).to(device).eval()
    s1t = torch.as_tensor(s1, device=device); s2t = torch.as_tensor(s2, device=device)
    stt = torch.as_tensor(stamp, device=device)
    REPR = []
    bs = 2048
    for i in range(0, len(s1), bs):
        _, ctx = predictor.decode_s1(s1t[i:i + bs], s2t[i:i + bs], stt[i:i + bs])
        REPR.append(ctx[:, -1].cpu().numpy().astype(np.float32))
        if (i // bs) % 50 == 0:
            print(f"  export {i}/{len(s1)}")
    REPR = np.concatenate(REPR)
    np.savez_compressed(args.out, repr=REPR, Y=Y, dates=dates, syms=syms, secs=secs)
    print(f"已保存 {args.out}  repr={REPR.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["tokenize", "finetune", "export"])
    ap.add_argument("--merged"); ap.add_argument("--labels")
    ap.add_argument("--tokenizer"); ap.add_argument("--predictor")
    ap.add_argument("--cache"); ap.add_argument("--out"); ap.add_argument("--out-pred")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device={device} phase={args.phase}")
    if args.phase == "tokenize":
        phase_tokenize(args, device)
    elif args.phase == "finetune":
        phase_finetune(args, device)
    else:
        phase_export(args, device)


if __name__ == "__main__":
    main()
