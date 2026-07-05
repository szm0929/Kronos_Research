"""e2: 多日 horizon 中性因子 —— 用 h 日前向收益作训练目标, 看能否让信号衰减更慢、换手更低、净夏普更高。

T1/降本结论: 截面信号真, 但日内 1 日目标衰减快 -> 兑现需高换手 -> 成本吃掉毛 alpha。
本脚本换思路: 直接训练头去预测**未来 h 日累计行业收益**(而非当日下午), 天然匹配 h 日持有,
再平衡频率 = h -> 换手更低; 若 h 日 alpha 衰减慢于换手收益损失, 净夏普应随 h 改善。

与里程碑#7「label_horizon_sweep 证伪多日目标」的区别: 那里用 long-only top-k 集中持仓 + 旧成本口径;
这里用**市场中性因子 + 低 ETF 成本 + 毛/净分离**, 是 T1/降本之后的对症复检。

目标构造(防泄露): 用 build_sector_returns 的 R[t]=t->t+1 行业前向收益, h 日目标 =
  Rfwd_h[t] = sum_{j=0..h-1} R[t+j]  (近似累计; 末尾不足 h 日的行置 NaN 不参与训练)
每个 repr 行(etf/股票, 日期 d)的目标 = 其所属行业在 d 的 Rfwd_h。

用法:
  python harvest_horizon.py --repr data/repr_etf_zs_v2.npz --merged data/ashare_etf_5min_v2.parquet \
      --labels data/labels_etf_5min_v2.parquet --cost-bps 1.5 --tag etfv2_hz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from analyze_ic import walk_forward_scores_fast
from harvest_ic import _metrics, run_construction, subperiod_boot
from walk_forward_bootstrap import TRADING_DAYS_YEAR, block_bootstrap, build_sector_returns

HERE = os.path.dirname(os.path.abspath(__file__))


def build_hday_target(R: pd.DataFrame, dates_row, secs_row, h: int) -> np.ndarray:
    """对每个 repr 行返回其所属行业在该日的未来 h 日累计收益(防泄露, 末尾不足置 NaN)。"""
    Rfwd = R.rolling(h, min_periods=h).sum().shift(-(h - 1))   # t 行 = sum R[t..t+h-1]
    idx_pos = {d: i for i, d in enumerate(R.index)}
    out = np.full(len(dates_row), np.nan, dtype=float)
    for i, (d, s) in enumerate(zip(dates_row, secs_row)):
        if d in idx_pos and s in Rfwd.columns:
            out[i] = Rfwd.loc[d, s]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default=os.path.join(HERE, "data", "repr_etf_zs_v2.npz"))
    ap.add_argument("--merged", default=os.path.join(HERE, "data", "ashare_etf_5min_v2.parquet"))
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels_etf_5min_v2.parquet"))
    ap.add_argument("--cost-bps", type=float, default=1.5)
    ap.add_argument("--horizons", default="1,2,3,5")
    ap.add_argument("--construction", default="z_neutral", help="用哪种中性构造兑现")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--retrain-every", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--tag", default="etfv2_hz")
    args = ap.parse_args()
    one_way = args.cost_bps / 1e4

    z = np.load(args.repr, allow_pickle=True)
    repr_ = z["repr"]
    dates = np.array([pd.to_datetime(d).date() for d in z["dates"]])
    syms, secs = z["syms"].astype(str), z["secs"].astype(str)
    sym2sec = dict(zip(syms, secs))

    uniq_dates = np.array(sorted(set(dates)))
    date2code = {d: i for i, d in enumerate(uniq_dates)}
    date_codes = np.array([date2code[d] for d in dates], dtype=np.int64)

    merged = pd.read_parquet(args.merged)
    R, B = build_sector_returns(merged, sym2sec)
    print(f"收益 R {R.shape} | 构造={args.construction} cost={args.cost_bps}bps")

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "construction": args.construction, "horizons": {}}
    for h in [int(x) for x in args.horizons.split(",")]:
        tgt = build_hday_target(R, dates, secs, h)
        valid = np.isfinite(tgt)
        Y2 = np.zeros((len(tgt), 1)); Y2[:, 0] = np.nan_to_num(tgt)
        # 仅用有效行训练: 把无效行的 date_codes 设为 -1 让其不进训练/预测
        dc = date_codes.copy(); dc[~valid] = -1
        S = walk_forward_scores_fast(repr_[valid], Y2[valid], dc[valid], secs[valid],
                                     target_idx=0, retrain_every=args.retrain_every)
        S.index = [uniq_dates[c] for c in S.index]

        # rebal_every=h(持有 h 日), smooth 仍可叠加
        net, gross, turn, du = run_construction(args.construction, S, R, B, args.top_k,
                                                smooth=args.smooth, rebal_every=h, one_way=one_way)
        mnet, mgr = _metrics(net, turn), _metrics(gross, turn)
        b = block_bootstrap(net); bg = block_bootstrap(gross)
        segs = subperiod_boot(net, du)
        out["horizons"][h] = {
            "gross_ann": mgr["ann"], "gross_sharpe": mgr["sharpe"], "gross_p_gt0": bg["p_ann_gt0"],
            "net_ann": mnet["ann"], "net_sharpe": mnet["sharpe"], "avg_turnover": mnet["avg_turnover"],
            "net_boot_ann": b["ann_excess_mean"], "net_ci": b["ann_excess_ci95"], "net_p_gt0": b["p_ann_gt0"],
            "subperiods": segs, "ret_series": [float(x) for x in net]}
        print(f"\n[h={h}] GROSS ann={mgr['ann']:+.4f} sh={mgr['sharpe']:+.2f} P>0={bg['p_ann_gt0']:.2f}"
              f" | NET ann={mnet['ann']:+.4f} sh={mnet['sharpe']:+.2f} turn={mnet['avg_turnover']:.2f}"
              f" CI[{b['ann_excess_ci95'][0]:+.3f},{b['ann_excess_ci95'][1]:+.3f}] P>0={b['p_ann_gt0']:.2f}")

    p = os.path.join(HERE, "data", f"horizon_{args.tag}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
