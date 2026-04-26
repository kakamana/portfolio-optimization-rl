"""Feature engineering: pivot the long panel back to wide return + feature
matrices, then build a sklearn-style preprocessor for any downstream model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["return", "vol_30d", "momentum_60d"]
CATEGORICAL_FEATURES = ["sector", "market_regime"]


def long_to_wide_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Convert long panel -> (T x N) wide returns DataFrame."""
    return panel.pivot(index="date", columns="asset_id", values="return").sort_index()


def expected_returns(returns_wide: pd.DataFrame, window: int = 60) -> pd.Series:
    """Trailing window mean as the expected-return estimator (annualized)."""
    return returns_wide.tail(window).mean() * 252


def covariance_shrunk(returns_wide: pd.DataFrame, window: int = 60,
                      shrink: float = 0.2) -> np.ndarray:
    """Ledoit-Wolf-style convex combination toward the diagonal."""
    sample = returns_wide.tail(window).cov().values * 252
    diag = np.diag(np.diag(sample))
    return (1.0 - shrink) * sample + shrink * diag


def build_feature_pipeline() -> Pipeline:
    """sklearn pipeline used by tests + Q-learning state encoder."""
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("pre", pre)])


def discretize_state(regime: str, last_action_bin: int) -> tuple[str, int]:
    """Tabular state used by the notebook Q-learning fallback."""
    return (regime, int(last_action_bin))
