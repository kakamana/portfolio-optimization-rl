"""Synthetic asset-panel generator.

30 assets x 1500 trading days, regime-switching multivariate Gaussian with
sector-block correlation and momentum/vol features. Writes a long-format
parquet to data/processed/ so notebooks can load it cheaply.

Run as:
    python -m portfolio_rl.data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

N_ASSETS = 30
N_DAYS = 1500
N_SECTORS = 6
ASSETS_PER_SECTOR = N_ASSETS // N_SECTORS  # = 5
SECTORS = [f"S{i}" for i in range(N_SECTORS)]
REGIMES = ["bull", "sideways", "bear"]

# Per-regime daily mean and vol scaling (annualized vol ~ 18%)
REGIME_MU = {"bull": 0.0006, "sideways": 0.0001, "bear": -0.0004}
REGIME_VOL = {"bull": 0.011, "sideways": 0.012, "bear": 0.018}

# Markov transition between regimes
REGIME_TRANS = np.array(
    [
        [0.97, 0.025, 0.005],  # bull -> ...
        [0.04, 0.93, 0.03],    # sideways -> ...
        [0.02, 0.06, 0.92],    # bear -> ...
    ]
)


def _block_correlation(n_assets: int, sector_ids: np.ndarray,
                       intra: float = 0.5, inter: float = 0.1) -> np.ndarray:
    """Return an n x n correlation matrix with block structure by sector."""
    same_sector = sector_ids[:, None] == sector_ids[None, :]
    corr = np.where(same_sector, intra, inter)
    np.fill_diagonal(corr, 1.0)
    return corr


def _sample_regime_path(n_days: int, seed: int = 42) -> np.ndarray:
    """Sample a Markov regime sequence."""
    rng = np.random.default_rng(seed)
    path = np.empty(n_days, dtype=int)
    path[0] = 0  # start in bull
    for t in range(1, n_days):
        path[t] = rng.choice(3, p=REGIME_TRANS[path[t - 1]])
    return path


def generate_returns(n_assets: int = N_ASSETS, n_days: int = N_DAYS,
                     seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate a (n_days, n_assets) return panel + regime path + sector ids."""
    rng = np.random.default_rng(seed)
    sector_ids = np.repeat(np.arange(N_SECTORS), ASSETS_PER_SECTOR)
    corr = _block_correlation(n_assets, sector_ids)
    L = np.linalg.cholesky(corr + 1e-6 * np.eye(n_assets))

    regime_path = _sample_regime_path(n_days, seed=seed)
    returns = np.zeros((n_days, n_assets))
    for t in range(n_days):
        regime = REGIMES[regime_path[t]]
        mu = REGIME_MU[regime]
        sigma = REGIME_VOL[regime]
        # Mix Gaussian with a small fat-tailed component (Student-t df=8)
        z = rng.standard_normal(n_assets)
        t_noise = rng.standard_t(df=8, size=n_assets) * 0.001
        eps = L @ z
        returns[t] = mu + sigma * eps + t_noise
    return returns, regime_path, sector_ids


def build_panel(seed: int = 42) -> pd.DataFrame:
    """Wide returns -> long-format panel with engineered features."""
    returns, regime_path, sector_ids = generate_returns(seed=seed)

    asset_ids = [f"A{i:02d}" for i in range(N_ASSETS)]
    dates = pd.bdate_range("2018-01-01", periods=N_DAYS)

    wide = pd.DataFrame(returns, index=dates, columns=asset_ids)

    # Features: 30d realized vol, 60d momentum (shifted to avoid look-ahead)
    vol_30 = wide.rolling(30).std().shift(1)
    mom_60 = wide.rolling(60).sum().shift(1)

    long = (
        wide.stack()
        .rename("return")
        .reset_index()
        .rename(columns={"level_0": "date", "level_1": "asset_id"})
    )
    long["vol_30d"] = vol_30.stack().reset_index(drop=True).values
    long["momentum_60d"] = mom_60.stack().reset_index(drop=True).values

    sector_map = dict(zip(asset_ids, [SECTORS[s] for s in sector_ids]))
    long["sector"] = long["asset_id"].map(sector_map)

    regime_map = dict(zip(dates, [REGIMES[r] for r in regime_path]))
    long["market_regime"] = long["date"].map(regime_map)

    # Drop early rows where features are NaN
    long = long.dropna().reset_index(drop=True)
    return long


def make_processed(seed: int = 42) -> pd.DataFrame:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = build_panel(seed=seed)
    out = PROCESSED / "asset_panel.parquet"
    df.to_parquet(out, index=False)
    # Also write a CSV companion for environments without pyarrow
    df.to_csv(PROCESSED / "asset_panel.csv", index=False)
    return df


if __name__ == "__main__":
    df = make_processed()
    print(f"wrote {len(df):,} rows -> data/processed/asset_panel.parquet")
    print(df.head())
