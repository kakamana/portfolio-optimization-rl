# Business Requirements — Portfolio Optimization via Deep RL

## 1. Problem Statement
A multi-asset portfolio manager (PM) rebalances daily across 30 instruments under turnover, leverage, and per-asset weight constraints. The current desk runs a textbook **Markowitz mean-variance** optimizer that ignores trading costs path-dependently — every signal change triggers a rebalance, dragging net Sharpe by an estimated 25% versus a cost-aware policy. The goal is a **decision-aid that proposes daily weights** that maximize **net Sharpe after transaction costs** subject to PM-defined constraints.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Portfolio Manager | Better net Sharpe, fewer rebalances | Net-of-cost Sharpe ≥ 1.0 over 1-year backtest |
| Risk officer | Drawdown + CVaR control | MaxDD ≤ -18%, CVaR(95%) within band |
| Trader / Execution | Predictable, low-turnover orders | Turnover ≤ 5× annually |
| Quant research lead | Reproducible policy + evidence trail | Markowitz vs PPO/SAC scorecard versioned |
| Compliance | Constraint satisfaction + audit log | 100% feasible weights returned by `/optimize` |

## 3. Business Objectives
1. Lift **net-of-cost Sharpe** by **+0.25** vs the Markowitz baseline.
2. Keep **annualized turnover ≤ 5×** (vs ~14× today).
3. Respect PM-set constraints (per-asset cap, sector cap, gross/net leverage) in **every** API response.
4. Ship an interactive cockpit so the PM can change `risk_aversion` and constraints and see the new portfolio in < 2 seconds.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Net Sharpe | (mean - rf - costs) / vol, annualized | ≥ 1.0 | 0.78 |
| Turnover | Σ\|Δw_t\| annualized | ≤ 5× | 14.2× |
| Max drawdown | min cumulative wealth - peak | ≤ -18% | -22.4% |
| CVaR (95%) | mean loss in worst 5% of days | ≥ -2.0% | -2.6% |
| API p95 latency | end-to-end | < 250 ms | n/a |

## 5. Scope
**In scope:** daily rebalance, 30 liquid assets, long-only or 130/30 long-short, single base currency. Public-style synthetic data with controlled regime + correlation structure for reproducibility.
**Out of scope:** intraday execution, order routing, hedging derivatives, multi-currency FX overlay.

## 6. Constraints & Assumptions
- Costs modeled as proportional bps per dollar traded; 10 bps default, configurable.
- Risk-free rate fixed at 3% annual for Sharpe normalization.
- Backtests assume immediate, no-slippage execution at the close — disclaimed in the model card.
- Compute: CPU-only training of PPO/SAC on a 1-year window completes in < 15 minutes on a laptop.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Policy overfits to simulated regime | High | High | Train on regimes 1-2, evaluate on regime 3 only |
| Constraint violation in live trading | Low | High | Project final action onto feasible simplex before returning |
| Look-ahead bias in features | Medium | High | All features computed with `.shift(1)` then validated in tests |
| Cost model too generous | Medium | Medium | Sensitivity sweep over 5/10/20/50 bps in evaluation report |

## 8. Timeline
- **Week 1** — synthetic asset-panel generator + EDA + Markowitz baseline
- **Week 2** — Gym env + tabular Q-learning on 5-asset toy
- **Week 3** — PPO + SAC on full 30-asset env
- **Week 4** — API, UI, model card, content
