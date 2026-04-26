"""Custom Gymnasium environment for portfolio rebalancing.

Used by `models.train_ppo`. Notebooks use the lighter Q-learning track
in `models.py` instead so they stay Dataiku-compatible.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False


if _HAS_GYM:

    class PortfolioEnv(gym.Env):
        """Daily-rebalance portfolio env with proportional transaction costs."""

        metadata = {"render_modes": []}

        def __init__(self, returns: np.ndarray, cost_bps: float = 10.0,
                     window: int = 30, kappa: float = 5.0, seed: int = 42):
            super().__init__()
            self.returns = np.asarray(returns)
            self.T, self.n = self.returns.shape
            self.cost = cost_bps / 10000.0
            self.kappa = kappa
            self.window = window
            self.rng = np.random.default_rng(seed)

            # Observation: last `window` returns z-scored, current weights
            obs_dim = self.window * self.n + self.n
            self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                                shape=(obs_dim,), dtype=np.float32)
            self.action_space = spaces.Box(low=-3.0, high=3.0, shape=(self.n,),
                                           dtype=np.float32)
            self.t = self.window
            self.w = np.full(self.n, 1.0 / self.n)

        def _obs(self) -> np.ndarray:
            window = self.returns[self.t - self.window:self.t]
            window = (window - window.mean(0)) / (window.std(0) + 1e-9)
            return np.concatenate([window.flatten(), self.w]).astype(np.float32)

        def reset(self, seed: int | None = None, options=None):
            super().reset(seed=seed)
            self.t = self.rng.integers(self.window, self.T - 200)
            self.w = np.full(self.n, 1.0 / self.n)
            return self._obs(), {}

        def step(self, action: np.ndarray):
            # Softmax-project action onto the simplex
            exp_a = np.exp(action - np.max(action))
            new_w = exp_a / exp_a.sum()
            r_next = self.returns[self.t]
            port_ret = float(new_w @ r_next)
            turnover = float(np.abs(new_w - self.w).sum())
            reward = port_ret - 0.5 * self.cost * turnover - self.kappa * (port_ret ** 2)
            self.w = new_w
            self.t += 1
            terminated = self.t >= self.T - 1
            return self._obs(), float(reward), bool(terminated), False, {}
