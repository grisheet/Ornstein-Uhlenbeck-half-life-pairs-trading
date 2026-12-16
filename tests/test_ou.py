"""Unit tests for the OU estimator, simulator and rolling estimator. Run with ``pytest -q``."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ou import (LN2, autocorrelation, fit_ou_ols, passes_half_life_filter, rolling_ou,  # noqa: E402
                simulate_ou_exact, validate_ou)

THETA, MU, SIGMA = 0.05, 0.3, 0.02  # per trading day -> true half-life = 13.86 days


def _path(n: int, seed: int, theta: float = THETA) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x0 = MU + SIGMA / math.sqrt(2 * theta) * rng.standard_normal()
    return simulate_ou_exact(theta, MU, SIGMA, x0, n, 1.0, 1, rng)[0]


def test_recovers_theta_on_long_sample() -> None:
    """With 50,000 daily observations the OLS estimate must be within 10% of the true theta."""
    fit = fit_ou_ols(_path(50_000, seed=1))
    # OLS gives the Euler theta = 1 - exp(-theta_true); compare with both parameterisations.
    assert fit.theta_exact_daily == pytest.approx(THETA, rel=0.10)
    assert fit.theta_daily == pytest.approx(THETA, rel=0.10)
    assert fit.half_life == pytest.approx(LN2 / THETA, rel=0.10)
    assert fit.mu == pytest.approx(MU, abs=0.01)
    assert fit.sigma_daily == pytest.approx(SIGMA, rel=0.05)
    assert fit.theta_annual == pytest.approx(252 * fit.theta_daily)
    assert fit.sigma_annual == pytest.approx(math.sqrt(252) * fit.sigma_daily)


def test_average_estimate_over_seeds() -> None:
    """Averaged over 40 independent 5,000-day samples the estimate is within 5% of the truth."""
    thetas = [fit_ou_ols(_path(5_000, seed=s)).theta_exact_daily for s in range(40)]
    assert np.mean(thetas) == pytest.approx(THETA, rel=0.05)


def test_confidence_interval_coverage() -> None:
    """The 95% interval on theta should contain the (Euler-equivalent) truth about 95% of the time."""
    target = 1.0 - math.exp(-THETA)
    hits = 0
    for s in range(200):
        f = fit_ou_ols(_path(2_000, seed=1000 + s))
        hits += f.theta_ci_low_daily <= target <= f.theta_ci_high_daily
    assert hits / 200 >= 0.88


def test_half_life_ci_is_ordered_and_contains_estimate() -> None:
    f = fit_ou_ols(_path(3_000, seed=7))
    assert f.half_life_ci_low < f.half_life < f.half_life_ci_high


def test_ar1_cross_check_agrees() -> None:
    """ln(2)/theta (OLS) and -ln(2)/ln(phi) (AR(1)) differ only by the Euler approximation."""
    f = fit_ou_ols(_path(10_000, seed=3))
    assert f.phi == pytest.approx(1.0 + f.b)
    assert f.half_life_ar1 == pytest.approx(f.half_life, rel=0.05)
    # The gap is second order in b: HL_ols - HL_ar1 ~ ln(2)/2.
    assert 0.0 < f.half_life - f.half_life_ar1 < 0.5


def test_small_sample_bias_is_towards_faster_reversion() -> None:
    """Documented limitation: in short samples OLS over-states theta (half-life biased low)."""
    slow = 0.02  # true half-life 34.7 days, fitted on one-year windows
    thetas = [fit_ou_ols(_path(252, seed=5000 + s, theta=slow)).theta_daily for s in range(300)]
    assert np.mean(thetas) > 1.3 * slow


def test_no_mean_reversion_is_rejected() -> None:
    x = np.cumsum(np.full(500, 0.01)) * np.linspace(1, 2, 500)  # explosive drift -> b > 0
    f = fit_ou_ols(x)
    assert f.b >= 0 and math.isinf(f.half_life)
    ok, reason = passes_half_life_filter(f)
    assert not ok and "no mean reversion" in reason


def test_half_life_filter_bounds() -> None:
    fast = fit_ou_ols(_path(5_000, seed=11, theta=0.6))    # ~1.2 days
    slow = fit_ou_ols(_path(50_000, seed=12, theta=0.005))  # ~139 days
    good = fit_ou_ols(_path(5_000, seed=13))
    assert passes_half_life_filter(fast)[0] is False
    assert passes_half_life_filter(slow)[0] is False
    assert passes_half_life_filter(good)[0] is True


def test_exact_simulation_matches_stationary_moments() -> None:
    rng = np.random.default_rng(42)
    paths = simulate_ou_exact(THETA, MU, SIGMA, MU, 4_000, 1.0, 200, rng)[:, 500:]
    assert paths.mean() == pytest.approx(MU, abs=0.005)
    assert paths.var() == pytest.approx(SIGMA ** 2 / (2 * THETA), rel=0.05)
    acf = np.mean([autocorrelation(p, 20) for p in paths], axis=0)
    assert acf[10] == pytest.approx(math.exp(-THETA * 10), abs=0.03)


def test_simulation_is_reproducible_with_fixed_seed() -> None:
    a = simulate_ou_exact(THETA, MU, SIGMA, 0.0, 50, rng=np.random.default_rng(42))
    b = simulate_ou_exact(THETA, MU, SIGMA, 0.0, 50, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_rolling_matches_direct_fit_and_has_no_lookahead() -> None:
    x = pd.Series(_path(900, seed=21))
    roll = rolling_ou(x, window=252)
    assert roll["b"].iloc[:251].isna().all()
    for t in (251, 400, 899):
        f = fit_ou_ols(x.iloc[t - 251: t + 1])
        assert roll["b"].iloc[t] == pytest.approx(f.b, rel=1e-8)
        assert roll["mu"].iloc[t] == pytest.approx(f.mu, rel=1e-6)
        assert roll["sigma"].iloc[t] == pytest.approx(f.sigma_daily, rel=1e-6)
        assert roll["half_life"].iloc[t] == pytest.approx(f.half_life, rel=1e-6)
    # Changing the future must not change any earlier rolling estimate.
    y = x.copy()
    y.iloc[600:] += 5.0
    pd.testing.assert_frame_equal(rolling_ou(y, 252).iloc[:600], roll.iloc[:600])


def test_validation_accepts_a_true_ou_series() -> None:
    x = _path(1_800, seed=31)
    v = validate_ou(x, fit_ou_ols(x), n_paths=200, n_lags=40, seed=42)
    assert 0.5 < v["var_ratio_emp_to_stationary"] < 2.0
    assert v["acf_frac_inside_band"] > 0.8
