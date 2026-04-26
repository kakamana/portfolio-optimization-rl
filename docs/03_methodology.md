# Methodology — Portfolio Optimization RL

Three policies, one scorecard:
1. **Markowitz mean-variance** (closed-form QP) — baseline.
2. **Tabular Q-learning** on a discretized 5-asset toy — Dataiku-friendly notebook fallback.
3. **PPO / SAC** on a full 30-asset Gymnasium env — production track.

---

## 1. Markowitz baseline

For expected returns $\mu \in \mathbb{R}^n$ and covariance $\Sigma \in \mathbb{R}^{n\times n}$, with risk-aversion $\lambda$:

$$ \max_{w}\; \mu^\top w - \tfrac{\lambda}{2}\, w^\top \Sigma w \quad \text{s.t.}\quad \mathbf{1}^\top w = 1,\; \underline{w} \le w \le \overline{w}. $$

We use a 60-day rolling window for $\hat\mu_t$ and Ledoit-Wolf shrinkage for $\hat\Sigma_t$. Solved with `cvxpy` (CLARABEL solver). **Transaction costs are NOT in the objective** — that is by design, to expose the baseline's blind spot.

## 2. Tabular Q-learning (notebook track)

Discretize each of $n=5$ asset weights to bins $\{0, 0.1, \ldots, 1.0\}$ subject to $\sum w_i = 1$ — the feasible action set is small (a few hundred tuples).

State: tuple of regime + last-action bin. Reward at step $t$:

$$ r_t = w_t^\top r_{t+1} - \tfrac{c}{2}\|w_t - w_{t-1}\|_1 - \kappa \cdot \mathrm{Var}(w_t^\top r_{t+1}) $$

Bellman update with learning rate $\alpha$ and discount $\gamma$:

$$ Q(s,a) \leftarrow Q(s,a) + \alpha\, [\, r + \gamma \max_{a'} Q(s', a') - Q(s,a)\,]. $$

Epsilon-greedy with decay $\epsilon_t = \max(0.05, 0.5 \cdot 0.995^t)$.

This is **the Dataiku-compatible track**: pure NumPy / pandas, no PyTorch, runs in < 1 minute.

## 3. PPO / SAC (production track)

Custom `PortfolioEnv(gymnasium.Env)`:
- **Observation**: vector of [last-30d returns z-scored, vol_30d, momentum_60d, sector one-hot, regime, current weights] of length $n \cdot k + R$.
- **Action**: continuous $a \in \mathbb{R}^n$, projected to the simplex with `softmax`, then onto user constraints via Euclidean projection.
- **Reward**: same per-step reward as Q-learning (with continuous turnover penalty).

PPO clipped objective:

$$ L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\big[\, \min\big( \rho_t(\theta)\hat A_t,\; \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat A_t \big)\big] $$

where $\rho_t(\theta) = \pi_\theta(a_t|s_t)/\pi_{\theta_\mathrm{old}}(a_t|s_t)$ and $\hat A_t$ is the GAE advantage.

SAC entropy-regularized objective:

$$ J(\pi) = \sum_t \mathbb{E}_{(s_t,a_t) \sim \rho_\pi}\big[\, r(s_t,a_t) + \alpha\, H(\pi(\cdot|s_t)) \big]. $$

Both via `stable_baselines3.PPO` / `SAC` with default MLP policy and `n_steps=2048`, `batch_size=64`.

> **Dataiku note**: `stable-baselines3` is pip-installable in Dataiku DSS but heavy. The notebooks stick to **Markowitz + tabular Q-learning**; the production training script (`src/portfolio_rl/models.py::train_ppo`) is fully reproducible outside Dataiku.

## 4. Cross-validation
- **Walk-forward** with 1-year train, 3-month test, 1-month roll.
- Train regimes 1-2; **evaluate only on regime 3** (a regime never seen in training) to stress-test generalization.

## 5. Evaluation metrics
| Policy | Primary | Secondary |
|--------|---------|-----------|
| Markowitz | Net Sharpe | Turnover, MaxDD |
| Q-learning toy | Net Sharpe vs grid-best | Convergence curve |
| PPO / SAC | Net Sharpe | Turnover, MaxDD, CVaR |

## 6. Interpretability
- **Weight stability**: heatmap of $w_t$ over time; clusters indicate regime adaptation.
- **Turnover decomposition**: per-asset contribution to Σ|Δw|.
- **Counterfactual**: re-run with cost = 0 to isolate cost-awareness gain.

## 7. References
- Markowitz, *Portfolio Selection*, J. Finance, 1952.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Haarnoja et al., *Soft Actor-Critic*, ICML 2018.
- Ledoit & Wolf, *Honey, I Shrunk the Sample Covariance Matrix*, 2003.
