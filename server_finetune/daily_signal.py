"""行业轮动 — 每日生产信号脚本(定时运行)。

每个交易日 11:30 之后运行: 用当日「上午」分钟 K 线, 经微调 Kronos 编码器 + 轻量 Ridge 头
预测各行业相对强弱, 套用「最小持有期」状态机(回测最优: top2 + min_hold=3, 含成本年化 +16.5%),
输出今日应持有的行业及其成分股多头清单, 并把持仓状态落盘供次日判断。

设计要点:
  - 信号头(Ridge)用历史表征 repr_enc95.npz 训练一次(numpy 闭式解, 无 sklearn 依赖);
  - 当日表征用微调 tokenizer+predictor 现场提取(GPU 优先, CPU 兜底, 单日 95 股约 1~2 分钟);
  - 持仓状态机 positions.json 保证跨日持有、降换手;
  - 数据源默认读 ashare_minute.parquet(回测/演示); 实盘只需把 load_today_morning 换成券商/通达信实时接口。

用法(演示, 用数据最后一个交易日):
  python daily_signal.py \
      --tokenizer .../finetuned/ashare95_minute/tokenizer/best_model \
      --predictor .../finetuned/ashare95_minute/basemodel/best_model

  指定交易日: --date 2026-06-05
  调仓参数:   --top-k 2 --min-hold 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "Kronos-master"))
sys.path.insert(0, os.path.join(REPO, "demo"))

from model import KronosTokenizer, Kronos  # noqa: E402

PRICE_VOL_COLS = ["open", "high", "low", "close", "volume", "amount"]
MORNING_START, MORNING_END = "09:30", "11:30"


def _universe(name: str):
    import importlib
    m = importlib.import_module(name)
    return m.SECTORS, getattr(m, "SECTOR_NAMES", {}), m.SYMBOL_TO_SECTOR


def zscore_clip(x, clip=5.0):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-5), -clip, clip)


def ridge_fit(X, y, alpha=10.0):
    """numpy 闭式 Ridge(已标准化输入)。返回 (w, mu, sd)。"""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    d = Xs.shape[1]
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ y)
    return w, mu, sd


@torch.no_grad()
def extract_day_repr(tokenizer, predictor, morning_df, device, max_len=160):
    """对某交易日各股上午序列提取 predictor 编码器表征。返回 {symbol: vec}。"""
    tokenizer = tokenizer.to(device).eval()
    predictor = predictor.to(device).eval()
    out = {}
    for sym, g in morning_df.groupby("symbol"):
        m = g.sort_values("timestamps")
        if len(m) < 30:
            continue
        m = m.iloc[-max_len:] if len(m) > max_len else m
        x = zscore_clip(m[PRICE_VOL_COLS].values.astype(np.float32))
        ts = m["timestamps"]
        stamp = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday,
                          ts.dt.day, ts.dt.month], axis=1).astype(np.float32)
        z = tokenizer.encode(torch.from_numpy(x[None]).to(device), half=True)
        st = torch.from_numpy(stamp[None]).to(device)
        _, ctx = predictor.decode_s1(z[0], z[1], st)
        out[sym] = ctx[0, -1].cpu().numpy().astype(np.float32)
    return out


def load_today_morning(merged_path: str, date) -> pd.DataFrame:
    """演示数据源: 从合并 parquet 取指定交易日的上午 K 线。
    实盘改这里 -> 接通达信/券商实时行情即可, 返回同样列(symbol/timestamps/OHLCV/amount)。"""
    df = pd.read_parquet(merged_path)
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df["date"] = df["timestamps"].dt.date
    df["hm"] = df["timestamps"].dt.strftime("%H:%M")
    sub = df[(df["date"] == date) & (df["hm"] > MORNING_START) & (df["hm"] <= MORNING_END)]
    return sub[["symbol", "timestamps"] + PRICE_VOL_COLS].copy()


def update_position(pos: dict, ranked_secs: list, top_k: int, min_hold: int, date_str: str):
    """持仓状态机: 跨日持有 + 最小持有期 -> 决定今日实际持仓 + 是否调仓。"""
    cand = ranked_secs[:top_k]
    held = pos.get("held", [])
    age = pos.get("hold_age", 0)
    if not held:
        new, action = cand, "建仓"
    elif age < min_hold:
        new, action = held, f"持有(第{age+1}/{min_hold}天,锁仓)"
    elif set(cand) == set(held):
        new, action = held, "持有(信号未变)"
    else:
        new, action = cand, "调仓"
    age = 0 if set(new) != set(held) else age + 1
    return {"held": new, "hold_age": age, "last_date": date_str}, action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_enc95.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_minute.parquet"))
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--universe", default="universe")
    ap.add_argument("--positions", default=os.path.join(HERE, "data", "positions.json"))
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD; 缺省=数据最后一天")
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--min-hold", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    SECTORS, SECTOR_NAMES, sym2sec = _universe(args.universe)

    # 1) 历史表征训练 Ridge 头 (预测 sector_rot = Y[:,2])
    z = np.load(args.repr, allow_pickle=True)
    w, mu, sd = ridge_fit(z["repr"], z["Y"][:, 2])

    # 2) 当日上午数据 -> 表征
    df = pd.read_parquet(args.merged, columns=["timestamps"])
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    date = (pd.to_datetime(args.date).date() if args.date
            else df["timestamps"].dt.date.max())
    morning = load_today_morning(args.merged, date)
    if morning.empty:
        raise SystemExit(f"{date} 无上午数据")
    tok = KronosTokenizer.from_pretrained(args.tokenizer)
    pred = Kronos.from_pretrained(args.predictor)
    reps = extract_day_repr(tok, pred, morning, device)

    # 3) 预测个股 -> 行业聚合 -> 横截面标准化
    rows = []
    for sym, v in reps.items():
        score = float(((v - mu) / sd) @ w)
        rows.append((sym, sym2sec.get(sym, "?"), score))
    sdf = pd.DataFrame(rows, columns=["symbol", "sector", "score"])
    sec_score = sdf.groupby("sector")["score"].mean()
    sec_z = (sec_score - sec_score.mean()) / (sec_score.std() + 1e-9)
    ranked = list(sec_z.sort_values(ascending=False).index)

    # 4) 持仓状态机
    pos = json.load(open(args.positions)) if os.path.exists(args.positions) else {}
    new_pos, action = update_position(pos, ranked, args.top_k, args.min_hold, str(date))
    json.dump(new_pos, open(args.positions, "w"), indent=2, ensure_ascii=False)

    # 5) 输出今日清单
    print(f"\n{'='*52}")
    print(f" 行业轮动日报  {date}   动作: {action}")
    print(f"{'='*52}")
    print(" 行业强弱排名(横截面标准化):")
    for s in ranked:
        cn = SECTOR_NAMES.get(s, s)
        flag = "  ◀ 持有" if s in new_pos["held"] else ""
        print(f"   {cn:8s}({s:11s}) {sec_z[s]:+.2f}{flag}")
    print(f"\n 今日持有行业: {[SECTOR_NAMES.get(s, s) for s in new_pos['held']]}")
    print(" 多头成分股清单:")
    for s in new_pos["held"]:
        print(f"   [{SECTOR_NAMES.get(s, s)}] {' '.join(SECTORS[s])}")
    print(f"\n 持仓状态已更新 -> {args.positions} (hold_age={new_pos['hold_age']})")
    print(f" 生成时间: {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
