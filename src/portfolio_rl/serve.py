"""Inference wrapper: solve a Markowitz QP under user constraints + return
expected metrics. The PPO/SAC policy can be plugged in later via `policy.zip`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import models
from .data import PROCESSED
from .features import covariance_shrunk, expected_returns, long_to_wide_returns


@lru_cache(maxsize=1)
def _load_panel() -> pd.DataFrame:
    """Load the synthetic asset panel; regenerate on the fly if missing."""
    p = PROCESSED / "asset_panel.parquet"
    if p.exists():
        return pd.read_parquet(p)
    from .data import make_processed
    return make_processed()


def optimize_portfolio(constraints: dict[str, Any] | None = None,
                       risk_aversion: float = 5.0,
                       horizon_days: int = 60) -> dict[str, Any]:
    """Build the Markowitz allocation under PM-defined constraints.

    Parameters
    ----------
    constraints : dict
        Optional. Supports `weight_cap` (float, per-asset upper bound) and
        `assets` (list[str], subset to consider).
    risk_aversion : float
        Mean-variance trade-off coefficient.
    horizon_days : int
        Trailing window used to estimate mu and Sigma.
    """
    constraints = constraints or {}
    weight_cap = float(constraints.get("weight_cap", 0.20))

    panel = _load_panel()
    wide = long_to_wide_returns(panel)
    if "assets" in constraints:
        assets = [a for a in constraints["assets"] if a in wide.columns]
        if assets:
            wide = wide[assets]
    mu = expected_returns(wide, window=horizon_days).values
    Sigma = covariance_shrunk(wide, window=horizon_days)
    w = models.markowitz_weights(mu, Sigma, risk_aversion=risk_aversion,
                                 w_lo=0.0, w_hi=weight_cap)
    w = models.project_constraints(w, w_lo=0.0, w_hi=weight_cap)

    exp_ret = float(mu @ w)
    exp_vol = float(np.sqrt(max(w @ Sigma @ w, 1e-12)))
    sharpe = float((exp_ret - 0.03) / exp_vol) if exp_vol > 0 else 0.0

    weights_dict = {a: float(round(w[i], 6)) for i, a in enumerate(wide.columns)}
    return dict(
        weights=weights_dict,
        expected_sharpe=round(sharpe, 4),
        expected_return=round(exp_ret, 6),
        expected_vol=round(exp_vol, 6),
    )
