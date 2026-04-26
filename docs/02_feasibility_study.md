# Feasibility Study — Portfolio Optimization RL

## 1. Data feasibility
- **Synthetic asset panel**: 30 assets × 1500 daily observations (≈ 45,000 return rows; with market features the long-format panel is ≥ 50,000 rows). Returns are simulated as a regime-switching multivariate Gaussian with a **block-correlation** structure (sector blocks of size 5) so cross-asset correlation is realistic. Generator lives in `src/portfolio_rl/data.py` and is fully reproducible from `seed=42`.
- **Market features**: 30-day realized vol, 60-day momentum, market regime indicator (bull / sideways / bear), sector code.
- **Why synthetic only**: this is a methodology project, not a strategy. Synthetic returns let us *control* regime / correlation structure to test the agent's robustness — something a single 5-year history can never do.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Baseline: Markowitz mean-variance via `cvxpy` QP with weight + turnover constraints.
  - Notebook stand-in: **tabular Q-learning** over a discretized 5-asset, 11-bin weight space (small enough to run inside Dataiku in seconds).
  - Production: **PPO** and **SAC** via `stable-baselines3` on a custom `gymnasium.Env` with continuous Dirichlet actions.
- **Compute**: cvxpy QP solves in ≤ 50 ms for 30 assets; PPO trains 200k steps on CPU in 10-15 min.
- **Serving**: FastAPI loads the saved baseline + RL policy (`policy.zip`) and exposes `/optimize`.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small container (CPU) | ~$8 |
| Storage (parquet + policy) | ~$1 |
| **Total** | **~$9 / mo** |

Even a 10 bps net-Sharpe improvement on a $10M book is worth ~$10k annualized — orders of magnitude above hosting cost.

## 4. Operational feasibility
- **Retraining**: weekly walk-forward; trigger ad-hoc retrain on regime switch detection.
- **Monitoring**: track realized turnover vs cap, drawdown, weight-projection violations.
- **Human-in-the-loop**: the API ships **proposed** weights; the PM accepts or rejects.

## 5. Ethical / legal feasibility
- No real client capital is at stake; the artifact is research code.
- Model card will state explicitly that this is a **decision aid** and not investment advice.

## 6. Recommendation
**Go.** Pure-synthetic data sidesteps any market-data licensing; the cost model is conservative; the success metric (net Sharpe + turnover) is operational, not academic.
