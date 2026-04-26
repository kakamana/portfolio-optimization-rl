# Data Sources — #45 Portfolio Optimization RL

## Primary
| # | Source | URL | Use | License |
|---|--------|-----|-----|---------|
| 1 | Synthetic asset-panel generator | `src/portfolio_rl/data.py` | 30 assets × 1500 days returns + features | MIT |

## Reference (for parameter calibration)
| Source | URL | Use |
|--------|-----|-----|
| Kenneth French data library | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | Sanity-check sector/factor return magnitudes |
| Ledoit-Wolf (2003) | https://www.ledoit.net/honey.pdf | Shrinkage covariance methodology |

## Synthetic fallback
The project is **synthetic-only by design** — no external feeds, no licenses.

## How to (re)generate
```bash
python -m portfolio_rl.data
```
