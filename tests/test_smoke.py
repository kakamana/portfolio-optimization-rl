from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_optimize_default():
    r = client.post("/optimize", json={
        "constraints": {"weight_cap": 0.20},
        "risk_aversion": 5.0,
        "horizon_days": 60,
    })
    assert r.status_code == 200
    body = r.json()
    assert "weights" in body
    total = sum(body["weights"].values())
    assert 0.95 <= total <= 1.05
    assert "expected_sharpe" in body
    assert "decision_aid_disclaimer" in body


def test_simplex_projection_module():
    import numpy as np
    from portfolio_rl.models import _project_simplex

    v = np.array([0.4, 0.3, 0.5, -0.2])
    p = _project_simplex(v)
    assert abs(p.sum() - 1.0) < 1e-6
    assert (p >= 0).all()


def test_data_module_smoke():
    from portfolio_rl.data import build_panel

    df = build_panel()
    assert {"date", "asset_id", "return", "vol_30d", "momentum_60d",
            "sector", "market_regime"}.issubset(df.columns)
    assert len(df) >= 30_000
