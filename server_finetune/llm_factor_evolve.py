"""RD-Agent 式「成本感知」LLM 因子演化: DeepSeek 反复提出因子表达式(对可解释特征做 elementwise 组合),
用 walk-forward 截面回测按「5bps 净夏普 + 换手」打分, 带反馈迭代, 对标个股赢家 2.29。

与原 RD-Agent 的区别(针对本项目瓶颈修正):
  1. 跑在强数据(6.4y 376股)而非弱 demo 池;
  2. 目标 = 成本后多空净夏普(自动扫 EWMA span 控换手), 而非仅 IC;
  3. 词表含赢家 TF 分数 + 上午微结构 + 截面 z, LLM 只需组合。

用法:
  DEEPSEEK_API_KEY=sk-xxx python llm_factor_evolve.py --feats data/factor_feats_bs.parquet \
      --rounds 30 --cost-bps 5 --tag bs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

from stock_bt import smooth_score
from stock_xs_tf import backtest_stock

HERE = os.path.dirname(os.path.abspath(__file__))
API_URL = "https://api.deepseek.com/chat/completions"

SAFE = {"np": np, "where": np.where, "log": np.log, "log1p": np.log1p, "sqrt": np.sqrt,
        "sign": np.sign, "abs": np.abs, "tanh": np.tanh, "clip": np.clip, "exp": np.exp,
        "minimum": np.minimum, "maximum": np.maximum, "power": np.power}

FEATURE_DOC = """可用特征(均为 elementwise 数组, 每个元素 = 某交易日某股):
  上午微结构:
    mom      上午收益(收盘/开盘-1)
    mom_h2   上午后半段收益(动能加速)
    vol      上午5分钟收益波动率
    rng      上午平均(高-低)/价 振幅
    vwapdev  收盘相对成交量加权均价偏离
    rskew    上午5分钟收益偏度
    volz     上午成交量相对个股20日均值的z(放量)
  趋势/反转:
    rev5     个股过去5日下午收益均值(反转/动量, 已shift防泄漏)
    tvol20   个股过去20日下午收益波动
  强基线:
    tf       赢家从零TF的截面分数(单独+EWMA≈2.29净夏普, 最强单信号)
  以上每个特征都有对应的「当日截面z」版本, 前缀 csz_ (如 csz_tf, csz_mom, csz_rev5 ...),
  截面z已去量纲, 组合时优先用 csz_* 更稳。
可用函数: np, where, log, log1p, sqrt, sign, abs, tanh, clip, exp, minimum, maximum, power。
"""


def deepseek_chat(messages, key, model="deepseek-chat", temperature=0.8, retries=4):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
    for i in range(retries):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"  [API {r.status_code}] {r.text[:120]}", flush=True)
        except Exception as e:
            print(f"  [API err] {e}", flush=True)
        time.sleep(6 * (i + 1))
    return None


def parse_expr(text):
    """从 LLM 回复里抽取 JSON 的 expr 字段(或代码块)。"""
    m = re.search(r'\{[^{}]*"expr"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0)).get("expr", "").strip()
        except Exception:
            pass
    m = re.search(r'"expr"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:python)?\s*(.+?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip().splitlines()[-1].strip()
    return None


def eval_expr(expr, cols):
    ns = dict(SAFE); ns["__builtins__"] = {}
    ns.update(cols)
    v = eval(expr, ns, {})           # noqa: S307  (受限命名空间, 研究用)
    v = np.asarray(v, dtype=float).reshape(-1)
    if v.shape[0] != len(next(iter(cols.values()))):
        raise ValueError("shape mismatch")
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate(score, F, cost_bps, spans=(0, 5, 15, 30)):
    """扫 EWMA span, 取多空净夏普最优。返回最优指标。"""
    best = None
    base = pd.DataFrame({"date": F["date"].values, "symbol": F["symbol"].values,
                         "score": score, "ret_pm": F["ret_pm"].values})
    for sp in spans:
        d = smooth_score(base, sp) if sp > 0 else base
        res = backtest_stock(d["score"].values, d["ret_pm"].values, d["date"].values,
                             d["symbol"].values, cost_bps, k=0.1)
        ls = res["long_short"]
        rec = {"span": sp, "ls_net_sharpe": ls["net_sharpe"], "ls_ci_lo": ls["ci_lo"],
               "ls_turn": ls["turnover"], "rank_ic": res["rank_ic"], "lo_net_sharpe": res["long_only"]["net_sharpe"]}
        if best is None or rec["ls_net_sharpe"] > best["ls_net_sharpe"]:
            best = rec
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--tag", default="bs")
    ap.add_argument("--extra-doc", default="", help="追加到特征说明的文本(如新增 Kronos 特征)")
    args = ap.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    assert key, "需要设置 DEEPSEEK_API_KEY"

    global FEATURE_DOC
    if args.extra_doc:
        FEATURE_DOC = FEATURE_DOC + "\n" + args.extra_doc

    F = pd.read_parquet(args.feats)
    feat_cols = [c for c in F.columns if c not in ("symbol", "date", "ret_pm", "sector")]
    cols = {c: F[c].values.astype(float) for c in feat_cols}
    print(f"特征表 {F.shape} | 因子列 {len(feat_cols)} | 交易日 {F['date'].nunique()}", flush=True)

    # 基线: 单独 tf
    base_tf = evaluate(F["tf"].values, F, args.cost_bps)
    print(f"[baseline tf] LS净夏普 {base_tf['ls_net_sharpe']:.2f} (span={base_tf['span']}, "
          f"turn={base_tf['ls_turn']:.2f}, RankIC={base_tf['rank_ic']:.4f})", flush=True)

    history = [{"expr": "csz_tf", "res": base_tf}]
    best = {"expr": "csz_tf", "res": base_tf}
    sys_prompt = ("你是量化因子研究员。任务: 用给定可解释特征组合出一个 elementwise 因子表达式, "
                  "预测A股个股「下午截面相对收益」, 目标是最大化【5bps成本后 top/bottom decile 多空年化净夏普】"
                  "(系统会自动扫 EWMA 平滑来控换手)。关键洞见: tf 是最强单信号(≈2.29), "
                  "但换手高、成本敏感; 你的价值在于加入正交信息(反转 rev5、放量 volz、振幅 rng、"
                  "偏度 rskew、动能加速 mom_h2 等)或做非线性/条件组合, 在控住换手的同时超过 2.29。"
                  "只输出一个 JSON: {\"expr\": \"<python numpy 表达式>\", \"rationale\": \"<一句话>\"}。"
                  "表达式必须是单行、elementwise、只用列出的特征名和函数。")

    out = {"tag": args.tag, "cost_bps": args.cost_bps, "baseline_tf": base_tf, "candidates": []}
    for rd in range(1, args.rounds + 1):
        top = sorted(history, key=lambda h: h["res"]["ls_net_sharpe"], reverse=True)[:4]
        feedback = "\n".join(
            f'  已试: expr={h["expr"]!r} -> 多空净夏普 {h["res"]["ls_net_sharpe"]:.2f} '
            f'(span={h["res"]["span"] if "span" in h["res"] else h["res"].get("span")}, '
            f'turn={h["res"]["ls_turn"]:.2f}, RankIC={h["res"]["rank_ic"]:.4f})'
            for h in top)
        recent = "; ".join(f'{h["expr"]!r}->{h["res"]["ls_net_sharpe"]:.2f}' for h in history[-6:])
        user = (f"{FEATURE_DOC}\n当前最好: expr={best['expr']!r} 多空净夏普 "
                f"{best['res']['ls_net_sharpe']:.2f}。\n表现最好的几个:\n{feedback}\n"
                f"最近尝试: {recent}\n请给一个【新的、不同于以上】的因子表达式, 力求超过当前最好。")
        reply = deepseek_chat([{"role": "system", "content": sys_prompt},
                               {"role": "user", "content": user}], key, model=args.model)
        if not reply:
            print(f"[round {rd}] API 无响应, 跳过", flush=True); continue
        expr = parse_expr(reply)
        if not expr:
            print(f"[round {rd}] 无法解析表达式: {reply[:80]}", flush=True); continue
        try:
            score = eval_expr(expr, cols)
            res = evaluate(score, F, args.cost_bps)
        except Exception as e:
            print(f"[round {rd}] expr={expr!r} 评估失败: {e}", flush=True)
            history.append({"expr": expr, "res": {"ls_net_sharpe": -9, "span": 0, "ls_turn": 0,
                                                  "rank_ic": 0, "error": str(e)[:60]}})
            continue
        history.append({"expr": expr, "res": res})
        out["candidates"].append({"round": rd, "expr": expr, "res": res})
        flag = ""
        if res["ls_net_sharpe"] > best["res"]["ls_net_sharpe"]:
            best = {"expr": expr, "res": res}; flag = "  <== 新最优"
        print(f"[round {rd}] {expr[:70]!r} -> LS {res['ls_net_sharpe']:.2f} "
              f"(span={res['span']}, turn={res['ls_turn']:.2f}, RankIC={res['rank_ic']:.4f}){flag}", flush=True)
        out["best"] = best
        json.dump(out, open(os.path.join(HERE, "data", f"llm_factor_evolve_{args.tag}.json"), "w"),
                  indent=2, ensure_ascii=False)

    print("\n===== 演化结束 =====", flush=True)
    print(f"基线 tf: {base_tf['ls_net_sharpe']:.2f} | 最优演化: {best['res']['ls_net_sharpe']:.2f} "
          f"expr={best['expr']!r}", flush=True)
    out["best"] = best
    json.dump(out, open(os.path.join(HERE, "data", f"llm_factor_evolve_{args.tag}.json"), "w"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
