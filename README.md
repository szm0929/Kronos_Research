# Kronos × RD-Agent: Intraday Sector / Style Rotation on A-Shares

> Studying how the **Kronos** high-frequency time-series foundation model and an
> **RD-Agent-style, cost-aware LLM factor-evolution loop** can be used to predict
> **"morning information → whole-day cross-sectional relative strength"** on Chinese
> A-shares, under a strict *cost-aware + multiple-testing-corrected + causal-control*
> evaluation protocol.

This repository open-sources the **necessary code, documentation, figures and result
evidence** behind the study. Raw minute K-lines, 832-dim representations and model
weights are excluded for size reasons but can be regenerated with the scripts below.

---

## TL;DR — What we found

We ran a systematic study over **6.4 years, 376 A-share stocks, 5-minute bars**
(27.47M raw K-line rows, ~572K stock-day samples), benchmarking the full
**mini / small / base** Kronos family against 8 baselines.

1. **Mechanism.** Kronos token/representation features carry a **real but weak** signal
   (net Sharpe ≈ 0.49, barely significant). The best hidden layer shifts with the data
   regime, and **scaling the model up does not help** (RankIC even becomes more negative).
2. **Prediction & strategy.** Morning information *does* predict whole-day relative
   strength: sector rotation reaches net Sharpe **1.58**; deepening to a **stock-level
   cross-section + EWMA turnover control** yields net Sharpe **2.29** (16.5% annualized)
   at 5 bps, with **PBO = 0**, significant DSR, still positive at 10 bps, and an
   execution-level effective capacity of ~300M CNY.
3. **The correct way to use a TSFM (core finding).** Kronos is *not* a good direct alpha
   predictor. It shines as:
   - a **generative data augmenter** — in the small-sample regime it lifts a from-scratch
     Transformer from ~0.5 to ~2.9 net Sharpe (shuffle/noise controls prove the gain comes
     from the learned "sequence → return" structure), and
   - an **uncertainty confidence gate** — feeding Kronos prediction entropy / confidence
     into an RD-Agent-evolved factor lifts net Sharpe **2.23 → 2.43** and cuts the
     probability of backtest overfitting **PBO 0.72 → 0.48**.
4. **Scale vs. fine-tuning.** The value is **largely independent of model size** and
   mostly comes from **domain fine-tuning** — the bottleneck is data / regime / cost,
   not model capacity.

A detailed, milestone-by-milestone research log (in Chinese) lives in
[`docs/03_复现说明_代码数据归档.md`](docs/03_复现说明_代码数据归档.md).

---

## Repository structure

```
Kronos_Research/
├── server_finetune/          # Full experiment pipeline (GPU encoding + CPU analysis)
│   ├── *.py                  # ~76 analysis / backtest / benchmark / plotting scripts
│   ├── *.sh                  # Cluster orchestration scripts
│   └── data/                 # Result JSONs (156) + figures (PNG) + CSV  (evidence)
├── demo/                     # Local WSL demo: Kronos small/base + RD-Agent integration
│   ├── *.py, *.sh            # Demo runners, universe definitions, config
│   └── rdagent_integration/  # RD-Agent hookup templates (.env.example, comparators)
├── docs/                     # Project documentation & reproduction notes (Chinese)
│   ├── 01_模型预测效能评估报告.md      # Model predictive-efficacy evaluation report
│   ├── 02_结题报告_论文初稿.md          # Final report / paper draft
│   ├── 03_复现说明_代码数据归档.md      # Reproduction guide + code/data archive
│   └── 04_论文框架.md                   # Paper outline
└── README.md
```

> **Excluded from this repo (by `.gitignore`):** raw minute K-lines (`*.parquet`),
> 832-dim representations (`repr_*.npz`), fine-tuned weights (`server_finetune/finetuned/`),
> caches, logs, and vendored third-party repos. The LaTeX final report (`paper/`) is kept
> local and not published here.

---

## Setup

```bash
# Python 3.10+ recommended
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn lightgbm matplotlib

# For GPU encoding / fine-tuning (optional, only needed to rebuild representations):
pip install torch --index-url https://download.pytorch.org/whl/cu121
# Kronos model code:  https://github.com/shiyu-coder/Kronos
# RD-Agent framework: https://github.com/microsoft/RD-Agent
```

Two third-party dependencies are **referenced by link, not vendored**:
- **Kronos** (foundation model & tokenizer) — https://github.com/shiyu-coder/Kronos
- **RD-Agent** (LLM-driven autonomous R&D) — https://github.com/microsoft/RD-Agent

---

## Reproduction

The pipeline cleanly separates a **one-off GPU encoding stage** from a
**deterministic, minute-scale, pure-CPU downstream stage**. `repr_*.npz` is the single
interface between the two, so once representations exist, every result/figure in the
study is re-runnable on CPU.

### Stage 1 — Encoding (GPU, one-off; rebuilds the excluded `repr_*.npz`)

```bash
cd server_finetune
# Encode morning sequences with the (fine-tuned) Kronos predictor → 832-dim reprs
python export_repr.py --pool market_bs --out data/repr_market_bs.npz
```

### Stage 2 — Downstream analysis (pure CPU, deterministic)

```bash
cd server_finetune
# Signal decoupling → portfolio construction → cost/capacity → multiple testing
python analyze_ic.py        --repr data/repr_market_bs.npz --tag market_bs
python harvest_ic.py        --repr data/repr_market_bs.npz --tag market_bs
python execution_neutral.py --repr data/repr_etf_zs_v2.npz \
        --aum 1e6 1e7 5e7 1e8 3e8 1e9 --tag etfv2_neutral
python deflated_sharpe.py   --harvest data/harvest_etfv2_c1p5.json --tag etfv2_c1p5
```

### Stage 3 — The three "roles" of Kronos

```bash
cd server_finetune
python kronos_augment_solid.py            # generative data augmentation + causal controls
python llm_factor_evolve.py --extra-doc kro   # RD-Agent-style cost-aware factor evolution
                                              #   (needs DEEPSEEK_API_KEY in the environment)
python robust_gate.py                     # robust uncertainty gate + DSR/PBO
```

### Stage 4 — Figures

```bash
cd server_finetune
python plot_supp_figs.py   # 8-way baseline / capacity+horizon / cross-regime, etc.
```

> **Result JSONs are already shipped** under `server_finetune/data/`, so Stage 2–4 can be
> re-verified directly against the committed evidence without rerunning the GPU stage.

### RD-Agent factor evolution

`llm_factor_evolve.py` reads the API key from the environment
(`DEEPSEEK_API_KEY`, never hard-coded). See
[`demo/rdagent_integration/.env.example`](demo/rdagent_integration/.env.example) for the
full set of environment variables needed to run the RD-Agent loop.

---

## Evaluation protocol (statistical rigor)

Every claim is filtered through five gates before being trusted:

1. **Walk-forward** expanding-window retraining (clean OOS after the encoder cutoff date).
2. **Moving block bootstrap** (block length 5 days × 5000) for 95% CIs and P(>0).
3. **Robustness grid** over weights / trading params / seeds / sub-periods.
4. **Execution-level cost model** (spread + √-impact + commission + liquidity + capacity).
5. **Deflated Sharpe (DSR)** for multiple-testing correction and **PBO (CSCV)** for the
   probability of backtest overfitting.

Anti-bias guardrails: T+1 settlement and price-limit removal guard against look-ahead,
survivorship and data-snooping biases.

---

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)).

Third-party components (Kronos, RD-Agent) retain their own licenses and are referenced by
link rather than redistributed here.
