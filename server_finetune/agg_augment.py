"""汇总多切片 Kronos 生成增强实验: 逐切片报告 real_only vs real+synth 的多空净夏普与提升,
并统计跨切片(不同年份/股票子集/新股迁移)正贡献是否稳定复现。"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(HERE, "data", "kronos_augment_slice*.json"))
    ap.add_argument("--label", default="rank", choices=["ret", "rank"])
    args = ap.parse_args()
    files = sorted(glob.glob(args.glob))
    if not files:
        print("无切片结果"); return

    rows = []
    print(f"{'切片tag':22s} {'年份':>10s} {'seed':>4s} {'mode':>8s} {'real':>7s} {'+synth':>7s} "
          f"{'提升':>7s} {'CIlo':>7s} {'P>0':>5s} {'SHUF':>7s} {'noise':>7s}")
    for f in files:
        d = json.load(open(f))
        r = d["results"].get(args.label)
        if not r or r.get("real_plus_synth") is None:
            continue
        ro = r["real_only"]["long_short"]["net_sharpe"]
        rs = r["real_plus_synth"]["long_short"]
        shuf = r.get("real_plus_synth_shuffled", {}).get("long_short", {}).get("net_sharpe", float("nan"))
        noise = r.get("real_plus_noise", {}).get("long_short", {}).get("net_sharpe", float("nan"))
        lift = rs["net_sharpe"] - ro
        rows.append({"tag": d["tag"], "date": d.get("start_date", "?"), "seed": d.get("stock_seed"),
                     "mode": d.get("test_mode"), "real": ro, "synth": rs["net_sharpe"], "lift": lift,
                     "ci_lo": rs["ci_lo"], "p_gt0": rs["p_gt0"], "shuf": shuf, "noise": noise})
        print(f"{d['tag']:22s} {str(d.get('start_date','?')):>10s} {str(d.get('stock_seed')):>4s} "
              f"{str(d.get('test_mode')):>8s} {ro:>7.2f} {rs['net_sharpe']:>7.2f} {lift:>+7.2f} "
              f"{rs['ci_lo']:>+7.3f} {rs['p_gt0']:>5.2f} {shuf:>7.2f} {noise:>7.2f}")

    lifts = np.array([r["lift"] for r in rows])
    cilos = np.array([r["ci_lo"] for r in rows])
    print(f"\n=== 跨 {len(rows)} 切片汇总 (label={args.label}) ===")
    print(f"  real+synth 提升: 均值 {lifts.mean():+.2f}  中位 {np.median(lifts):+.2f}  "
          f"最小 {lifts.min():+.2f}  最大 {lifts.max():+.2f}")
    print(f"  正提升切片占比: {(lifts > 0).mean()*100:.0f}%  ({int((lifts>0).sum())}/{len(rows)})")
    print(f"  real+synth CI下界>0 切片占比: {(cilos > 0).mean()*100:.0f}%  P>0=1.00 占比: "
          f"{np.mean([r['p_gt0'] >= 0.999 for r in rows])*100:.0f}%")
    syn = np.array([r["synth"] for r in rows]); shf = np.array([r["shuf"] for r in rows])
    print(f"  合成 vs 打乱标签: 均值 {np.nanmean(syn):.2f} vs {np.nanmean(shf):.2f} "
          f"(打乱崩塌={'是' if np.nanmean(syn)-np.nanmean(shf)>0.5 else '否'})")

    out = {"label": args.label, "n_slices": len(rows), "slices": rows,
           "lift_mean": float(lifts.mean()), "lift_min": float(lifts.min()),
           "pos_lift_frac": float((lifts > 0).mean()), "cilo_pos_frac": float((cilos > 0).mean())}
    p = os.path.join(HERE, "data", f"augment_multislice_{args.label}.json")
    json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
    print(f"\n已保存 {p}")


if __name__ == "__main__":
    main()
