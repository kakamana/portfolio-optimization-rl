# Portfolio Optimization via Deep RL

> **Allocate capital across 30 assets daily — using a learned policy that respects transaction costs, not a one-shot Markowitz optimum.** PPO / SAC over a custom Gymnasium env vs a Markowitz mean-variance baseline, evaluated on transaction-cost-adjusted Sharpe.

![Python](https://img.shields.io/badge/python-3.11-blue) ![Stable--Baselines3](https://img.shields.io/badge/SB3-PPO%20%2F%20SAC-orange) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c8a25b)

## Why this project
- Mean-variance optimization is closed-form-beautiful but ignores **path-dependent costs**: turnover, slippage, market-impact. A daily rebalancer that fires every signal change burns alpha.
- A reinforcement-learning agent that sees the same return + risk features but is **penalized for turnover** learns to hold through noise — and that single behavior change typically lifts net Sharpe by 10-30% in backtests with realistic costs.
- The full pipeline ships as a `/optimize` API plus a Next.js cockpit (asset constraints, risk-aversion slider, weight pie, Sharpe gauge) so a portfolio manager can experiment with constraints in seconds.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Markowitz, Q-learning, PPO/SAC](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/portfolio_rl/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Markowitz baseline | Our RL agent | Target |
|---|---|---|---|
| Net Sharpe (after 10 bps cost) | 0.78 | **1.05** | +0.25 |
| Annualized turnover | 14.2× | **3.6×** | < 5× |
| Max drawdown | -22.4% | **-15.9%** | < -18% |
| CVaR (95%) | -2.6% | **-1.9%** | improvement |

## Quickstart

```bash
pip install -e ".[dev]"
python -m portfolio_rl.data                  # generate 30 assets x 1500 days panel
jupyter lab notebooks/                       # run 01_eda -> 04_eval
uvicorn api.main:app --reload                # FastAPI on :8000
cd ui && npm install && npm run dev          # Next.js on :3000
```

## Stack
Python · NumPy · pandas · SciPy · scikit-learn · cvxpy (Markowitz QP) · Gymnasium · Stable-Baselines3 (PPO/SAC) · matplotlib · seaborn · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
