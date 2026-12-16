"""Tests for the backtest engine: look-ahead safety, cost accounting and half-life scaling."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest import (BacktestConfig, performance_metrics, position_weight, run_backtest,  # noqa: E402
                      stop_z_level, time_stop_days)
from ou import simulate_ou_exact  # noqa: E402
from pairs import PairSpec  # noqa: E402


@pytest.fixture(scope="module")
def synthetic() -> tuple[pd.DataFrame, list[PairSpec], pd.Timestamp]:
    """A synthetic cointegrated pair: log A = log B + OU spread (half-life about 10 days)."""
    rng = np.random.default_rng(42)
    n = 1_500
    idx = pd.bdate_range("2015-01-01", periods=n)
    log_b = math.log(50) + np.cumsum(0.01 * rng.standard_normal(n))
    spread = simulate_ou_exact(0.07, 0.0, 0.012, 0.0, n - 1, 1.0, 1, rng)[0]
    prices = pd.DataFrame({"A": np.exp(log_b + spread), "B": np.exp(log_b)}, index=idx)
    return prices, [PairSpec("Synthetic", "A", "B", 0.0, 1.0)], idx[600]


def test_no_lookahead(synthetic) -> None:
    """Truncating the future must leave every earlier equity value and trade unchanged."""
    prices, pairs, start = synthetic
    full = run_backtest(prices, pairs, start)
    cut = 1_100
    part = run_backtest(prices.iloc[:cut], pairs, start)
    # The last truncated day force-closes positions, so compare strictly before it.
    pd.testing.assert_series_equal(full.equity.iloc[: len(part.equity) - 1], part.equity.iloc[:-1])
    closed = part.trades[part.trades["exit_reason"] != "end_of_sample"]
    assert len(closed) > 0
    pd.testing.assert_frame_equal(full.trades.iloc[: len(closed)].reset_index(drop=True), closed.reset_index(drop=True))


def test_orders_execute_one_day_after_signal(synthetic) -> None:
    prices, pairs, start = synthetic
    res = run_backtest(prices, pairs, start)
    idx = prices.index
    for t in res.trades.itertuples():
        assert idx.get_loc(t.entry_date) - idx.get_loc(t.signal_date) == 1
        if t.exit_reason != "end_of_sample":
            assert idx.get_loc(t.exit_date) - idx.get_loc(t.exit_signal_date) == 1
        assert abs(t.z_signal) > 2.0


def test_strategy_profits_on_true_ou_and_costs_reduce_pnl(synthetic) -> None:
    prices, pairs, start = synthetic
    free = run_backtest(prices, pairs, start, BacktestConfig(cost_mult=0.0))
    paid = run_backtest(prices, pairs, start, BacktestConfig())
    stressed = run_backtest(prices, pairs, start, BacktestConfig(cost_mult=3.0))
    assert free.equity.iloc[-1] > 1.0                      # works when the model is true
    assert free.equity.iloc[-1] > paid.equity.iloc[-1] > stressed.equity.iloc[-1]
    assert (paid.trades["commission"] > 0).all()


def test_exposure_caps_respected(synthetic) -> None:
    prices, pairs, start = synthetic
    cfg = BacktestConfig()
    res = run_backtest(prices, pairs, start, cfg)
    assert res.gross_exposure.max() <= cfg.max_gross * 1.25      # drift after entry is allowed
    assert (res.trades["gross_frac_of_equity"] <= cfg.pair_gross_cap + 1e-9).all()
    assert (res.trades["duration_days"] <= res.trades["time_stop_days"]).all()


def test_half_life_scaling_rules() -> None:
    cfg = BacktestConfig(pair_gross_cap=10.0)
    w_short = position_weight(0.01, 10.0, 1.0, 1, cfg)
    w_ref = position_weight(0.01, 20.0, 1.0, 1, cfg)
    w_long = position_weight(0.01, 40.0, 1.0, 1, cfg)
    assert w_short == pytest.approx(w_ref)                 # min(1, HL_ref/HL) caps at 1
    assert w_long == pytest.approx(0.5 * w_ref)            # twice the half-life -> half the size
    assert w_ref == pytest.approx(0.10 / (0.01 * math.sqrt(252)))
    assert stop_z_level(5.0, cfg) < stop_z_level(20.0, cfg) < stop_z_level(40.0, cfg)
    assert stop_z_level(40.0, cfg) == stop_z_level(400.0, cfg) == pytest.approx(4.0)
    assert time_stop_days(10.0, cfg) == 30 and time_stop_days(40.0, cfg) == 120
    fixed = cfg.fixed_size()
    assert position_weight(0.01, 40.0, 1.0, 1, fixed) == pytest.approx(w_ref)
    assert stop_z_level(5.0, fixed) == stop_z_level(50.0, fixed) == pytest.approx(3.5)
    assert time_stop_days(5.0, fixed) == time_stop_days(50.0, fixed) == 60


def test_performance_metrics_known_values() -> None:
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02] * 50)
    m = performance_metrics(r)
    eq = (1 + r).cumprod()
    assert m["cagr"] == pytest.approx(eq.iloc[-1] ** (252 / len(r)) - 1)
    assert m["ann_vol"] == pytest.approx(r.std(ddof=1) * math.sqrt(252))
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert m["max_drawdown"] == pytest.approx((eq / eq.cummax() - 1).min())
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))
