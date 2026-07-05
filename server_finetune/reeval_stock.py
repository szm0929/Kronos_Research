"""从已存个股信号 parquet 重跑(修好换手的)股票级回测, 免重训。"""
import argparse
import json
import os

import pandas as pd

from stock_xs_tf import backtest_stock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", required=True)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--decile", type=float, default=0.1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smooth", type=int, default=0, help="逐股 score EWMA span (0=不平滑), 降换手")
    args = ap.parse_args()
    sig = pd.read_parquet(args.sig)
    if args.smooth > 0:
        sig = sig.sort_values(["symbol", "date"]).copy()
        sig["score"] = sig.groupby("symbol")["score"].transform(
            lambda s: s.ewm(span=args.smooth, min_periods=1).mean())
    res = backtest_stock(sig["score"].values, sig["ret_pm"].values, sig["date"].values,
                         sig["symbol"].values, args.cost_bps, k=args.decile)
    res["tag"] = args.tag; res["cost_bps"] = args.cost_bps; res["decile"] = args.decile
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{args.tag}.json")
    json.dump(res, open(p, "w"), indent=2, ensure_ascii=False)
    lo, ls = res["long_only"], res["long_short"]
    print(f"[{args.tag}] RankIC={res['rank_ic']:.4f}(t={res['rank_ic_t']:.2f}) cost={args.cost_bps}bps")
    print(f"  多头top{int(args.decile*100)}%: netSh={lo['net_sharpe']:+.2f} netAnn={lo['net_ann']:+.4f} "
          f"CIlo={lo['ci_lo']:+.3f} P>0={lo['p_gt0']:.2f} turn={lo['turnover']:.2f}")
    print(f"  多空decile: netSh={ls['net_sharpe']:+.2f} netAnn={ls['net_ann']:+.4f} "
          f"CIlo={ls['ci_lo']:+.3f} P>0={ls['p_gt0']:.2f} turn={ls['turnover']:.2f}")


if __name__ == "__main__":
    main()
