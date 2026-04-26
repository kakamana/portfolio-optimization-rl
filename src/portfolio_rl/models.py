"""Three policies:

1. `markowitz_weights`  -- closed-form QP via cvxpy (production baseline).
2. `train_qlearning`    -- tabular Q-learning on a discretized 5-asset toy
                           (Dataiku-friendly notebook track).
3. `train_ppo`          -- Stable-Baselines3 PPO on the custom Gym env
                           (production track, optional dep).

All artifacts saved with joblib / numpy.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Markowitz mean-variance baseline
# ---------------------------------------------------------------------------

def markowitz_weights(mu: np.ndarray, Sigma: np.ndarray, risk_aversion: float = 5.0,
                      w_lo: float | np.ndarray = 0.0,
                      w_hi: float | np.ndarray = 1.0) -> np.ndarray:
    """Solve max mu^T w - (lambda/2) w^T Sigma w  s.t. 1^T w = 1, w_lo <= w <= w_hi.

    Uses cvxpy if available; otherwise falls back to a numpy projected-gradient
    solver so the function still runs in restricted notebook environments.
    """
    n = len(mu)
    try:
        import cvxpy as cp

        w = cp.Variable(n)
        obj = cp.Maximize(mu @ w - 0.5 * risk_aversion * cp.quad_form(w, cp.psd_wrap(Sigma)))
        cons = [cp.sum(w) == 1, w >= w_lo, w <= w_hi]
        cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
        if w.value is None:
            return np.full(n, 1.0 / n)
        return np.array(w.value).clip(min=0)
    except Exception:
        # Fallback: project the unconstrained optimum onto the simplex.
        try:
            inv = np.linalg.pinv(risk_aversion * Sigma)
            raw = inv @ mu
            return _project_simplex(raw)
        except Exception:
            return np.full(n, 1.0 / n)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Project v onto the probability simplex (Wang & Carreira-Perpinan 2013)."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1
    rho = np.where(u - cssv / (np.arange(n) + 1) > 0)[0]
    if len(rho) == 0:
        return np.full(n, 1.0 / n)
    rho = rho[-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)


def project_constraints(w: np.ndarray, w_lo: float = 0.0, w_hi: float = 1.0) -> np.ndarray:
    """Clip + renormalize so weights stay feasible."""
    out = np.clip(w, w_lo, w_hi)
    s = out.sum()
    return out / s if s > 0 else np.full_like(w, 1.0 / len(w))


# ---------------------------------------------------------------------------
# 2. Tabular Q-learning on a 5-asset, 11-bin toy
# ---------------------------------------------------------------------------

def _enumerate_simplex_actions(n_assets: int = 5, bins: int = 11) -> np.ndarray:
    """All weight tuples that sum to 1 over a 0..1 grid with `bins` ticks."""
    step = 1.0 / (bins - 1)
    out = []
    def rec(prefix, remaining_assets, remaining_mass):
        if remaining_assets == 1:
            out.append(prefix + [round(remaining_mass, 6)])
            return
        for k in range(bins):
            v = round(k * step, 6)
            if v <= remaining_mass + 1e-9:
                rec(prefix + [v], remaining_assets - 1, round(remaining_mass - v, 6))
    rec([], n_assets, 1.0)
    arr = np.array([a for a in out if abs(sum(a) - 1.0) < 1e-6])
    return arr


def train_qlearning(returns_wide: pd.DataFrame, n_episodes: int = 800,
                    cost_bps: float = 10.0, kappa: float = 5.0,
                    alpha: float = 0.15, gamma: float = 0.95,
                    seed: int = 42) -> dict[str, Any]:
    """Tabular Q-learning on a 5-asset toy carved from `returns_wide`.

    Returns a dict with the Q-table, action grid, and training reward curve.
    """
    rng = np.random.default_rng(seed)
    cols = list(returns_wide.columns[:5])
    R = returns_wide[cols].values
    T, n = R.shape
    actions = _enumerate_simplex_actions(n_assets=n, bins=11)
    A = len(actions)
    states = ["bull", "sideways", "bear"]
    S = len(states)

    Q = np.zeros((S, A, A))  # state = (regime, last_action_idx); action = next_action_idx
    epsilon = 0.5
    reward_curve = []

    cost = cost_bps / 10000.0

    for ep in range(n_episodes):
        # Random regime per episode (proxy)
        regime_idx = rng.integers(0, S)
        last_a = rng.integers(0, A)
        ep_reward = 0.0
        for t in rng.integers(60, T - 1, size=64):
            if rng.random() < epsilon:
                a = rng.integers(0, A)
            else:
                a = int(np.argmax(Q[regime_idx, last_a]))
            r_next = R[t]
            w = actions[a]
            w_prev = actions[last_a]
            port_ret = float(w @ r_next)
            turnover = float(np.abs(w - w_prev).sum())
            var_pen = float(kappa * (port_ret ** 2))
            r = port_ret - 0.5 * cost * turnover - var_pen
            ep_reward += r

            next_regime_idx = (regime_idx + (1 if rng.random() < 0.05 else 0)) % S
            target = r + gamma * float(np.max(Q[next_regime_idx, a]))
            Q[regime_idx, last_a, a] += alpha * (target - Q[regime_idx, last_a, a])

            regime_idx = next_regime_idx
            last_a = a
        epsilon = max(0.05, epsilon * 0.995)
        reward_curve.append(ep_reward)

    return dict(Q=Q, actions=actions, states=states, reward_curve=reward_curve)


# ---------------------------------------------------------------------------
# 3. PPO via Stable-Baselines3 (optional dep)
# ---------------------------------------------------------------------------

def train_ppo(returns_wide: pd.DataFrame, total_timesteps: int = 50_000,
              cost_bps: float = 10.0):
    """Train PPO on a custom PortfolioEnv. Returns the trained model."""
    try:
        from stable_baselines3 import PPO
        import gymnasium as gym  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "stable-baselines3 + gymnasium are required for the production track."
        ) from e

    from .env import PortfolioEnv  # local import; env defined below

    env = PortfolioEnv(returns_wide.values, cost_bps=cost_bps)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=2048, batch_size=64)
    model.learn(total_timesteps=total_timesteps)
    return model


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def save_qlearning(out: dict[str, Any], name: str = "qlearn_policy.npz") -> Path:
    path = MODEL_DIR / name
    np.savez(path, Q=out["Q"], actions=out["actions"],
             states=np.array(out["states"]),
             reward_curve=np.array(out["reward_curve"]))
    return path


def save_markowitz(state: dict[str, Any], name: str = "markowitz.pkl") -> Path:
    path = MODEL_DIR / name
    joblib.dump(state, path)
    return path


def load_markowitz(name: str = "markowitz.pkl") -> dict[str, Any]:
    return joblib.load(MODEL_DIR / name)
