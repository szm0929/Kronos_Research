"""端到端 token 序列多标签时序模型 (升级版: 多 seed + 早停 + 两种编码器)。

把每股每日"上午"分钟 K 线编码后, 多头预测三个"下午"标签:
  ret_pm (下午收益) / style_mom (横截面动量风格) / sector_rot (行业轮动)。

两种编码器 (--encoder):
  token  : tokenizer.encode 得离散 token, 喂一个【从头训练】的小 Transformer (轻量, 端到端);
  kronos : tokenizer.encode 得 token 后, 再过【微调后的 Kronos predictor】(decode_s1) 取其
           因果隐状态(最后有效位置)作为 832 维序列表征, 仅训练一个 MLP 头 (用上微调 predictor)。

可信度: --seeds 跑多个随机种子, 每个 seed 用验证 mean IC 早停(--patience), 最后报告 mean±std。

用法示例:
  # A) zero-shot tokenizer + 小Transformer
  python train_downstream.py --encoder token \
      --tokenizer .../demo/models/Kronos-Tokenizer-base --seeds 0,1,2 --tag zs_token
  # B) 微调 tokenizer + 小Transformer
  python train_downstream.py --encoder token \
      --tokenizer .../finetuned/ashare_base_minute/tokenizer/best_model --seeds 0,1,2 --tag ft_token
  # C) 微调 tokenizer + 微调 predictor 编码器
  python train_downstream.py --encoder kronos \
      --tokenizer .../finetuned/ashare_base_minute/tokenizer/best_model \
      --predictor .../finetuned/ashare_base_minute/basemodel/best_model --seeds 0,1,2 --tag ft_kronos
"""
from __future__ import annotations

import argparse
import json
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
from labels import build_labels, MORNING_START, MORNING_END  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
TASKS = ["ret_pm", "style_mom", "sector_rot"]


def zscore_clip(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def spearman_ic(pred: np.ndarray, true: np.ndarray) -> float:
    from scipy.stats import spearmanr
    if len(pred) < 5:
        return float("nan")
    r, _ = spearmanr(pred, true)
    return float(r)


def set_seed(s: int):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------
@torch.no_grad()
def encode_sequences(tokenizer, merged, labels, device, max_len):
    """对每个 (symbol,date) 上午窗口编码为变长 token 序列 + 时间 stamp, 与标签对齐。"""
    tokenizer = tokenizer.to(device).eval()
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab_key = labels.set_index(["symbol", "date"])

    s1_list, s2_list, stamp_list, Y, DATES = [], [], [], [], []
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab_key.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < 30:
            continue
        m = m.iloc[-max_len:] if len(m) > max_len else m
        x = zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32))
        ts = m["timestamps"]
        stamp = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday,
                          ts.dt.day, ts.dt.month], axis=1).astype(np.float32)
        z = tokenizer.encode(torch.from_numpy(x[None]).to(device), half=True)
        s1_list.append(z[0][0].cpu().numpy().astype(np.int64))
        s2_list.append(z[1][0].cpu().numpy().astype(np.int64))
        stamp_list.append(stamp)
        row = lab_key.loc[(sym, date)]
        Y.append([float(row[t]) for t in TASKS]); DATES.append(date)

    Y = np.array(Y, dtype=np.float32); DATES = np.array(DATES)
    s1v = max(int(a.max()) for a in s1_list) + 1
    s2v = max(int(a.max()) for a in s2_list) + 1
    print(f"编码完成: 样本={len(s1_list)} s1_vocab={s1v} s2_vocab={s2v}")
    return s1_list, s2_list, stamp_list, Y, DATES, s1v, s2v


@torch.no_grad()
def predictor_repr(predictor, s1_list, s2_list, stamp_list, device):
    """用微调 predictor 的因果隐状态(最后有效位置)做序列表征 (N, d_model)。"""
    predictor = predictor.to(device).eval()
    d = predictor.d_model
    out = np.zeros((len(s1_list), d), dtype=np.float32)
    for i, (s1, s2, st) in enumerate(zip(s1_list, s2_list, stamp_list)):
        s1_t = torch.from_numpy(s1[None]).to(device)
        s2_t = torch.from_numpy(s2[None]).to(device)
        st_t = torch.from_numpy(st[None]).to(device)
        _, ctx = predictor.decode_s1(s1_t, s2_t, st_t)   # (1, L, d)
        out[i] = ctx[0, -1].cpu().numpy()                # 最后有效 token
        if (i + 1) % 2000 == 0:
            print(f"  predictor 表征 {i+1}/{len(s1_list)}")
    print(f"predictor 表征完成: ({out.shape[0]}, {d})")
    return out


# --------------------------------------------------------------------------
class TokenSeqMultiTask(nn.Module):
    def __init__(self, s1v, s2v, d_model=128, nhead=4, nlayers=2, max_len=160, n_tasks=3, dropout=0.1):
        super().__init__()
        self.emb1 = nn.Embedding(s1v + 1, d_model // 2, padding_idx=s1v)
        self.emb2 = nn.Embedding(s2v + 1, d_model // 2, padding_idx=s2v)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, nlayers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model, n_tasks))

    def forward(self, s1, s2, mask):
        h = torch.cat([self.emb1(s1), self.emb2(s2)], dim=-1) + self.pos[:, : s1.size(1)]
        h = self.norm(self.encoder(h, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1).clamp_min(1.0))


class MLPHead(nn.Module):
    def __init__(self, d_in, n_tasks=3, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------
def train_one_seed_token(S1, S2, MASK, Yn, Y, tr, va, s1v, s2v, args, seed, device):
    set_seed(seed)
    model = TokenSeqMultiTask(s1v, s2v, max_len=args.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    s1t = torch.as_tensor(S1, dtype=torch.long, device=device)
    s2t = torch.as_tensor(S2, dtype=torch.long, device=device)
    mt = torch.as_tensor(MASK, dtype=torch.bool, device=device)
    yt = torch.as_tensor(Yn, dtype=torch.float32, device=device)
    tr_idx = np.where(tr)[0]; va_i = torch.as_tensor(np.where(va)[0], device=device)

    best, best_ics, wait = -1e9, None, 0
    for ep in range(1, args.epochs + 1):
        model.train(); np.random.shuffle(tr_idx)
        for i in range(0, len(tr_idx), args.batch_size):
            b = torch.as_tensor(tr_idx[i:i + args.batch_size], device=device)
            loss = lossf(model(s1t[b], s2t[b], mt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(s1t[va_i], s2t[va_i], mt[va_i]).cpu().numpy()
        ics = [spearman_ic(pv[:, k], Y[va][:, k]) for k in range(len(TASKS))]
        mic = float(np.nanmean(ics))
        if mic > best:
            best, best_ics, wait = mic, ics, 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    return best, best_ics


def train_one_seed_mlp(REPR, Yn, Y, tr, va, args, seed, device):
    set_seed(seed)
    model = MLPHead(REPR.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    xt = torch.as_tensor(REPR, dtype=torch.float32, device=device)
    yt = torch.as_tensor(Yn, dtype=torch.float32, device=device)
    tr_idx = np.where(tr)[0]; va_i = torch.as_tensor(np.where(va)[0], device=device)

    best, best_ics, wait = -1e9, None, 0
    for ep in range(1, args.epochs + 1):
        model.train(); np.random.shuffle(tr_idx)
        for i in range(0, len(tr_idx), args.batch_size):
            b = torch.as_tensor(tr_idx[i:i + args.batch_size], device=device)
            loss = lossf(model(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(xt[va_i]).cpu().numpy()
        ics = [spearman_ic(pv[:, k], Y[va][:, k]) for k in range(len(TASKS))]
        mic = float(np.nanmean(ics))
        if mic > best:
            best, best_ics, wait = mic, ics, 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    return best, best_ics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels.parquet"))
    ap.add_argument("--encoder", choices=["token", "kronos"], default="token")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", default=None, help="encoder=kronos 时必填(微调 predictor 路径)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels) if os.path.exists(args.labels) else build_labels(merged)

    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    s1_list, s2_list, stamp_list, Y, DATES, s1v, s2v = encode_sequences(tok, merged, labels, device, args.max_len)

    # 时序切分
    uniq = np.array(sorted(np.unique(DATES)))
    cut = uniq[int(len(uniq) * args.train_frac)]
    tr, va = DATES < cut, DATES >= cut
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yn = (Y - y_mean) / y_std
    print(f"训练日<{cut}: {tr.sum()} | 验证: {va.sum()}  | encoder={args.encoder} tag={args.tag}")

    # 准备特征
    if args.encoder == "token":
        L = args.max_len
        N = len(s1_list)
        S1 = np.full((N, L), s1v, np.int64); S2 = np.full((N, L), s2v, np.int64)
        MASK = np.zeros((N, L), bool)
        for i, (a, b) in enumerate(zip(s1_list, s2_list)):
            n = min(len(a), L); S1[i, :n] = a[:n]; S2[i, :n] = b[:n]; MASK[i, :n] = True
        runner = lambda sd: train_one_seed_token(S1, S2, MASK, Yn, Y, tr, va, s1v, s2v, args, sd, device)
    else:
        assert args.predictor, "encoder=kronos 必须 --predictor"
        pred = Kronos.from_pretrained(args.predictor)
        REPR = predictor_repr(pred, s1_list, s2_list, stamp_list, device)
        del pred; torch.cuda.empty_cache()
        runner = lambda sd: train_one_seed_mlp(REPR, Yn, Y, tr, va, args, sd, device)

    # 多 seed
    rows = []
    for sd in seeds:
        best, ics = runner(sd)
        rows.append([best] + ics)
        print(f"  seed{sd}: mean IC={best:.4f} | " + " ".join(f"{t}={ic:.4f}" for t, ic in zip(TASKS, ics)))
    arr = np.array(rows)  # (n_seed, 1+3)
    mean, std = arr.mean(0), arr.std(0)

    print(f"\n===== [{args.tag}] {len(seeds)} seeds 汇总 (best-by-earlystop) =====")
    print(f"  mean IC : {mean[0]:.4f} ± {std[0]:.4f}")
    for k, t in enumerate(TASKS):
        print(f"  {t:10s}: {mean[k+1]:.4f} ± {std[k+1]:.4f}")

    summary = {
        "tag": args.tag, "encoder": args.encoder, "tokenizer": args.tokenizer,
        "predictor": args.predictor, "n_samples": int(len(Y)), "n_val": int(va.sum()),
        "seeds": seeds, "mean_ic_avg": float(mean[0]), "mean_ic_std": float(std[0]),
        "per_task": {t: {"avg": float(mean[k + 1]), "std": float(std[k + 1])} for k, t in enumerate(TASKS)},
    }
    out = os.path.join(HERE, "data", f"ds_{args.tag}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
