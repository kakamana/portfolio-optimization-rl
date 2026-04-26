# Model Card — Portfolio Optimization RL

## Intended use
Research decision-aid that proposes daily asset weights under PM-defined constraints. **Not investment advice. Not for production capital deployment.**

## Training data
Synthetic 30-asset × 1500-day panel with regime-switching multivariate Gaussian + sector-block correlation (`src/portfolio_rl/data.py`). Fully reproducible from `seed=42`.

## Model family
- **Markowitz mean-variance** (cvxpy QP) — baseline.
- **Tabular Q-learning** on a 5-asset toy — Dataiku-friendly notebook fallback.
- **PPO / SAC** on a custom Gymnasium env (`src/portfolio_rl/env.py`) — production track.

## Metrics (target on held-out test regime)
| Metric | Target |
|--------|--------|
| Net Sharpe | ≥ 1.0 |
| Annualized turnover | ≤ 5× |
| Max drawdown | ≥ -18% |
| API p95 latency | < 250 ms |

## Limitations
- Purely synthetic returns; no fat-tail crisis simulation beyond Student-t (df=8).
- Cost model is proportional only — no slippage / market-impact term.
- Long-only by default; long-short variant requires re-training.
- Notebook fallback (Q-learning toy) is illustrative, not production-grade.

## Ethical considerations
- Disclaimer returned with every API response.
- All recommendations are projected onto the user's constraint set before return.
