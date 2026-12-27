"""Cross-check funding arithmetic and covariance without needing private history."""

import json
import numpy as np
import pandas as pd
import pytest

from base import REF, ROOT, digest
from cash import finance, compounded, breakeven, intercept
from brief import payload


def test_cash_uses_prior_close_and_basis_points():
    ret = np.zeros(4)
    rf = np.full(4, 0.0002)
    gross = np.array([1.0, 0.5, 0, 0])
    funded = finance(ret, gross, rf, 0.0)
    np.testing.assert_allclose(funded, [0.0002, 0, 0.0001, 0.0002])
    assert compounded(funded) == pytest.approx(np.prod(1 + funded) - 1)
    assert breakeven(ret + 0.001 / 252, ret, rf) == pytest.approx(10)
    with pytest.raises(ValueError):
        finance(ret, gross * 2, rf, 10)


def test_explicit_bartlett_matrix():
    rng = np.random.default_rng(66)
    x = rng.normal(size=(100, 7))
    y = rng.normal(size=100)
    z = np.column_stack([np.ones(len(y)), x])
    p = np.linalg.pinv(z)
    err = y - z @ (p @ y)
    for lag in (0, 5, 22):
        coef, se = intercept(y, x, lag)
        np.testing.assert_allclose(coef, p @ y, atol=1e-12)
        ii = np.arange(len(y))
        weights = np.maximum(0, 1 - abs(ii[:, None] - ii) / (lag + 1))
        cov = p @ (weights * np.outer(err, err)) @ p.T * 100 / 92
        assert se**2 == pytest.approx(cov[0, 0], abs=1e-12)
    with pytest.raises(ValueError, match="Rank"):
        intercept(y, np.zeros_like(x), 5)


def test_funding_tables():
    for line in (ROOT / "CASH.sha256").read_text().splitlines():
        expected, name = line.split()
        if "inputs/" not in name:
            assert digest(ROOT / name) == expected
    c = pd.read_csv(REF / "cash.csv")
    assert len(c) == 16 and c.sessions.eq(5033).all() and c.cash.nunique() == 1
    assert (c.groupby(["group", "case"]).total.diff().dropna() < 0).all()
    np.testing.assert_allclose(c.total - c.cash, c.advantage)
    np.testing.assert_allclose(c.advantage / (1 + c.cash), c.relative)
    assert ((c.break_even_bp > c.drag_bp) == (c.advantage > 0)).all()
    a = pd.read_csv(REF / "attribution.csv")
    assert len(a) == 8 and (a.lower < 0).all() and (a.upper > 0).all()
    assert a.groupby(["group", "case"]).alpha.nunique().eq(1).all()


def test_offline_snapshot():
    saved = json.loads((REF / "brief.json").read_text())
    assert payload() == saved
    assert (ROOT / "report.html.in").read_text().count("__RESULTS__") == 1
