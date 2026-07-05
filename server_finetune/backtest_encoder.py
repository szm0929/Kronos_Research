"""把微调 Kronos predictor 编码器特征接回分钟级回测 (验证 IC 能否转化为含成本收益)。

流程:
  1) 用微调 tokenizer + predictor(decode_s1 因果隐状态最后位)对每股每日上午序列编码为 832 维表征;
  2) 时序训练 MLP(多 seed 平均), 预测 下午收益 ret_pm 和 行业轮动 sector_rot;
  3) 两种回测 (口径与 compare_frameworks 一致: 每日 top30% 等权多头 vs 全池均值, 5bps 含成本):
       individual : 用 ret_pm 预测分数做个股截面选股;
       sector     : 用 sector_rot 预测分数做行业轮动 (选 top2 行业成分股), 并报告换手率。

用法:
  python backtest_encoder.py \
      --tokenizer .../finetuned/ashare95_minute/tokenizer/best_model \
      --predictor .../finetuned/ashare95_minute/basemodel/best_model --seeds 0,1,2 --tag enc95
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
from labels import MORNING_START, MORNING_END  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
TASKS = ["ret_pm", "style_mom", "sector_rot"]
TOP_FRAC = 0.30
COST_ROUND_TRIP = 0.0005
TRADING_DAYS_YEAR = 242
TOP_SECTORS = 2


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def build_repr(tokenizer, predictor, merged, labels, device, max_len, min_bars=30):
    tokenizer = tokenizer.to(device).eval()
    predictor = predictor.to(device).eval()
    d = predictor.d_model
    merged = merged.copy()
    merged["timestamps"] = pd.to_datetime(merged["timestamps"])
    merged["date"] = merged["timestamps"].dt.date
    merged["hm"] = merged["timestamps"].dt.strftime("%H:%M")
    lab = labels.set_index(["symbol", "date"])

    REPR, Y, DATES, SYMS, SECS = [], [], [], [], []
    n = 0
    for (sym, date), g in merged.groupby(["symbol", "date"]):
        if (sym, date) not in lab.index:
            continue
        m = g[(g["hm"] > MORNING_START) & (g["hm"] <= MORNING_END)].sort_values("timestamps")
        if len(m) < min_bars:
            continue
        m = m.iloc[-max_len:] if len(m) > max_len else m
        x = zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32))
        ts = m["timestamps"]
        stamp = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday,
                          ts.dt.day, ts.dt.month], axis=1).astype(np.float32)
        z = tokenizer.encode(torch.from_numpy(x[None]).to(device), half=True)
        s1 = z[0]; s2 = z[1]
        st = torch.from_numpy(stamp[None]).to(device)
        _, ctx = predictor.decode_s1(s1, s2, st)
        REPR.append(ctx[0, -1].cpu().numpy())
        row = lab.loc[(sym, date)]
        Y.append([float(row[t]) for t in TASKS])
        DATES.append(date); SYMS.append(sym); SECS.append(row["sector"])
        n += 1
        if n % 2000 == 0:
            print(f"  编码 {n} ...")
    REPR = np.array(REPR, np.float32); Y = np.array(Y, np.float32)
    print(f"编码完成: {REPR.shape}")
    return REPR, Y, np.array(DATES), np.array(SYMS), np.array(SECS)


class MLPHead(nn.Module):
    def __init__(self, d_in, n_tasks=3, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks))

    def forward(self, x):
        return self.net(x)


def train_predict(REPR, Yn, tr, va, seeds, epochs, patience, lr, bs, device):
    """多 seed 训练, 返回验证集平均预测 (反标准化前的标准化分数, 仅用于排序)。"""
    xt = torch.as_tensor(REPR, dtype=torch.float32, device=device)
    yt = torch.as_tensor(Yn, dtype=torch.float32, device=device)
    tr_idx = np.where(tr)[0]; va_i = torch.as_tensor(np.where(va)[0], device=device)
    preds = []
    for sd in seeds:
        set_seed(sd)
        model = MLPHead(REPR.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.MSELoss()
        best, best_pred, wait = 1e9, None, 0
        for ep in range(epochs):
            model.train(); np.random.shuffle(tr_idx)
            for i in range(0, len(tr_idx), bs):
                b = torch.as_tensor(tr_idx[i:i + bs], device=device)
                loss = lossf(model(xt[b]), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                vl = lossf(model(xt[va_i]), yt[va_i]).item()
                pv = model(xt[va_i]).cpu().numpy()
            if vl < best:
                best, best_pred, wait = vl, pv, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        preds.append(best_pred)
    return np.mean(preds, axis=0)  # (n_val, 3)


def _metrics(port, bench):
    port, bench = np.array(port), np.array(bench)
    exc_nc = port - bench
    exc_wc = (port - COST_ROUND_TRIP) - bench
    ann = lambda x: float(np.mean(x) * TRADING_DAYS_YEAR)
    ir = lambda x: float(np.mean(x) / (np.std(x, ddof=1) + 1e-9) * np.sqrt(TRADING_DAYS_YEAR)) if len(x) > 1 else 0.0
    eq = np.cumprod(1 + exc_wc); mdd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"ann_excess_nc": ann(exc_nc), "ann_excess_wc": ann(exc_wc),
            "ir_wc": ir(exc_wc), "max_drawdown_wc": mdd,
            "win_rate": float((exc_wc > 0).mean()), "n_days": int(len(port))}


def backtest_individual(score, ret, dates):
    df = pd.DataFrame({"score": score, "ret": ret, "date": dates})
    port, bench, ics, held = [], [], [], []
    for _, g in df.groupby("date"):
        if len(g) < 3:
            continue
        ics.append(g["score"].corr(g["ret"], method="spearman"))
        k = max(1, int(round(len(g) * TOP_FRAC)))
        longs = g.sort_values("score", ascending=False).head(k)
        port.append(longs["ret"].mean()); bench.append(g["ret"].mean())
        held.append(set(longs.index))
    turnover = np.mean([1 - len(held[i] & held[i - 1]) / max(len(held[i]), 1)
                        for i in range(1, len(held))]) if len(held) > 1 else 0.0
    m = _metrics(port, bench); m["rank_ic"] = float(np.nanmean(ics)); m["turnover"] = float(turnover)
    return m


def backtest_sector(score_sec, ret, dates, secs):
    df = pd.DataFrame({"score": score_sec, "ret": ret, "date": dates, "sec": secs})
    port, bench, held = [], [], []
    for _, g in df.groupby("date"):
        if g["sec"].nunique() < 3:
            continue
        sec_score = g.groupby("sec")["score"].mean().sort_values(ascending=False)
        top = set(sec_score.head(TOP_SECTORS).index)
        longs = g[g["sec"].isin(top)]
        port.append(longs["ret"].mean()); bench.append(g["ret"].mean())
        held.append(top)
    turnover = np.mean([1 - len(held[i] & held[i - 1]) / max(len(held[i]), 1)
                        for i in range(1, len(held))]) if len(held) > 1 else 0.0
    m = _metrics(port, bench); m["turnover"] = float(turnover)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels.parquet"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="enc")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"

    merged = pd.read_parquet(args.merged)
    labels = pd.read_parquet(args.labels)
    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred_model = Kronos.from_pretrained(args.predictor)
    REPR, Y, DATES, SYMS, SECS = build_repr(tok, pred_model, merged, labels, device, args.max_len)
    del pred_model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    uniq = np.array(sorted(np.unique(DATES)))
    cut = uniq[int(len(uniq) * args.train_frac)]
    tr, va = DATES < cut, DATES >= cut
    y_mean, y_std = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yn = (Y - y_mean) / y_std
    print(f"训练 {tr.sum()} / 验证 {va.sum()} | 验证日数 {len(np.unique(DATES[va]))}")

    pv = train_predict(REPR, Yn, tr, va, seeds, args.epochs, args.patience,
                       args.lr, args.batch_size, device)  # (n_val, 3)
    ret_va = Y[va][:, 0]      # 真实下午收益
    dates_va, secs_va = DATES[va], SECS[va]

    res_ind = backtest_individual(pv[:, 0], ret_va, dates_va)      # 用 ret_pm 预测
    res_sec = backtest_sector(pv[:, 2], ret_va, dates_va, secs_va)  # 用 sector_rot 预测

    print("\n===== 个股截面 (top30% 多头超额) =====")
    for k, v in res_ind.items():
        print(f"  {k:18s}: {v:.4f}" if isinstance(v, float) else f"  {k:18s}: {v}")
    print("\n===== 行业轮动 (top2 行业多头超额) =====")
    for k, v in res_sec.items():
        print(f"  {k:18s}: {v:.4f}" if isinstance(v, float) else f"  {k:18s}: {v}")

    out = {"tag": args.tag, "tokenizer": args.tokenizer, "predictor": args.predictor,
           "n_val": int(va.sum()), "individual": res_ind, "sector": res_sec}
    p = os.path.join(HERE, "data", f"bt_{args.tag}.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {p}")


if __name__ == "__main__":
    main()
