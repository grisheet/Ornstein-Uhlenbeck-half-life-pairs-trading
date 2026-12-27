"""Deterministic public tests for the release implementation."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from replicate import outcomes, account, lot, solve
from verify import decision


def test_no_earnings_before_entry_and_no_recovery_after_gap():
    p = np.zeros((4, 7, 4))
    p[:, :, 2:] = 10
    p[0, 1, 0] = 1.5
    p[1, 1, 3] = np.nan
    p[2:, 2, 3] = 0
    p[3, 3:, 0] = 3
    net, move = outcomes(p)
    assert net[0] == pytest.approx(-0.002 - 4 * 0.01 / 252)
    assert net[1] == 0 and move[0] == 0 and np.isnan(move[1:]).all()
    assert net[2] == net[3] and net[2] < -0.15


def test_exact_lots_and_subset_limit():
    x = SimpleNamespace(
        risk=0.01, price_long=25.0, price_short=25.0, beta_long=1.0, beta_short=1.0
    )
    # At equal prices the first maximum-gross lot can sit on the 1% boundary.
    a, b = lot(100000, [], x)
    assert (a, b) == (99, 101)
    assert 25 * (a + b) == 5000 and abs(a - b) / (a + b) == 0.01
    assert lot(100000, [(1501, 1000, x), (1000, 1501, x)], x) is None
    assert lot(100000, [(1, 1, x)] * 10, x) is None


def test_future_mark_cannot_change_equity_prefix():
    days = pd.bdate_range("2024-01-02", periods=10)
    t = pd.DataFrame(
        [
            dict(
                signal=days[i],
                eid=i,
                id_a=i,
                id_b=100 + i,
                score=1.0,
                risk=0.01,
                price_long=25.0,
                price_short=25.0,
                beta_long=1.0,
                beta_short=1.0,
            )
            for i in range(2)
        ]
    )
    p = np.zeros((2, 7, 4))
    p[:, :, 2:] = 25
    first, _ = account(t, p, days, "score", False)
    p[0, 4, 1] = 0.50
    second, _ = account(t, p, days, "score", False)
    pd.testing.assert_frame_equal(first.iloc[:4], second.iloc[:4])
    assert second["return"].iloc[4] < first["return"].iloc[4]


def test_flat_response_uses_free_intercept():
    x = np.arange(40).reshape(20, 2)
    days = pd.Series(np.repeat(np.arange(10), 2))
    np.testing.assert_allclose(solve(x, days, np.ones(20) * 0.03, x), 0.03, atol=1e-14)


def test_fail_closed_historical_screen():
    result = decision()
    assert result["comparisons"] == 28 and result["positive_lower_bounds"] == 0
    assert not result["capital_authorized"] and not result["change_original_approvals"]
    assert result["historical_screen"] == "fail"
