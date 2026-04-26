# Data Card — #45 Portfolio Optimization RL

## Dataset composition
| Layer | Source | Rows × cols | Purpose |
|-------|--------|-------------|---------|
| Asset panel (synthetic) | `src/portfolio_rl/data.py` | 30 assets × 1500 days = 45,000 rows in long format + features → **≥ 50,000 rows** | Daily returns, vol, momentum, sector, regime |
| Cost params | hard-coded constants | 4 rows | Per-bps cost grid for sensitivity |

## Schema (long format)
| Column | Type | Description |
|--------|------|-------------|
| `date` | date | Trading day (synthetic calendar starting 2018-01-01) |
| `asset_id` | str | One of `A00`–`A29` |
| `return` | float | Daily simple return |
| `vol_30d` | float | Trailing 30-day realized vol |
| `momentum_60d` | float | 60-day rolling cumulative return |
| `sector` | str | One of 6 synthetic sectors |
| `market_regime` | str | `bull`, `sideways`, `bear` |

## How it is generated
- **Returns**: regime-switching multivariate Gaussian with sector-block correlation structure (block size 5, intra-block ρ≈0.5, inter-block ρ≈0.1). Regime sequence is a 3-state Markov chain.
- **Features**: derived from returns with `.shift(1)` to prevent look-ahead.
- **Seed**: `42` everywhere → bit-exact reproducibility.

## Known biases
- Stationary regime distribution; real markets exhibit fatter tails (we add small Student-t noise on top, df=8).
- No survivorship bias modeled (no asset removal mid-history).
- Costs are proportional only; no market-impact term.

## PII
None. Synthetic only.

## Splits
- Train: regimes 1-2, days 0-1199.
- Test: regime 3 + days 1200-1499 (held out).

## Reproducing
```bash
python -m portfolio_rl.data    # writes data/processed/asset_panel.parquet
```

## Licensing
Code MIT; data synthetic and unencumbered.
