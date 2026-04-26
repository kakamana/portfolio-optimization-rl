# Evaluation Plan — Portfolio Optimization RL

## 1. Held-out test
Walk-forward backtest, last 3 months of the synthetic panel.

## 2. Primary scorecard
| Policy | Net Sharpe | Turnover | MaxDD | CVaR(95%) |
|--------|-----------|---------|-------|-----------|
| Equal-weight (1/N) | – | – | – | – |
| Markowitz (no costs in obj) | – | – | – | – |
| Tabular Q-learning (toy) | – | – | – | – |
| PPO | – | – | – | – |
| SAC | – | – | – | – |

## 3. Sensitivity sweeps
- Cost grid: {5, 10, 20, 50} bps — Sharpe vs cost curve.
- Risk-aversion λ: {1, 5, 10, 25} — efficient-frontier sketch.
- Per-asset cap: {10%, 20%, 50%, 100%} — concentration analysis.

## 4. Robustness
- Train on regimes 1-2, **test only on regime 3**.
- Inject 10% noise into observations → measure Sharpe degradation.
- Drop momentum feature → measure Sharpe decay.

## 5. Constraint compliance
- Every action returned by the policy is **projected** onto the feasible simplex; we measure pre- vs post-projection L1 distance per step. Mean must be < 0.02.

## 6. Business impact simulation
On a $10M notional book at 10 bps cost: net Sharpe +0.25 ≈ +$25k–$60k annualized depending on vol. Reported in `docs/04_evaluation.md` after backtest.

## 7. Deployment readiness checklist
- [ ] Walk-forward Sharpe > Markowitz on test regime
- [ ] Turnover ≤ 5× annualized
- [ ] All `/optimize` responses pass constraint validator
- [ ] Model card (`mlops/model_card.md`) filled
- [ ] UI shows pie + Sharpe gauge live against API
