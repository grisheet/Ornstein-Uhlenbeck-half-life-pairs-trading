"""Ornstein-Uhlenbeck estimation, simulation and validation.

Model:  dX_t = theta (mu - X_t) dt + sigma dW_t

Estimation follows the "one-line OLS" recipe: regress the change in the spread on its lagged
level, ``dX_t = a + b X_{t-1} + eps_t``, then

    theta = -b / dt,   mu = -a / b,   sigma = std(eps) / sqrt(dt),   half-life = ln(2) / theta.

With ``dt = 1`` everything is per trading day; with ``dt = 1/252`` theta and sigma are annualised.
The half-life is always reported in trading days.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS: int = 252
LN2: float = math.log(2.0)


@dataclass(frozen=True)
class OUFit:
    """Result of the OLS fit. ``*_daily`` uses dt = 1 day, ``*_annual`` uses dt = 1/252."""

    n_obs: int
    a: float
    b: float
    se_b: float
    t_stat_b: float
    resid_std: float
    theta_daily: float
    theta_annual: float
    theta_se_daily: float
    theta_ci_low_daily: float
    theta_ci_high_daily: float
    mu: float
    sigma_daily: float
    sigma_annual: float
    half_life: float           # ln(2) / theta_daily, trading days
    half_life_ci_low: float    # from the upper end of the theta CI
    half_life_ci_high: float   # from the lower end of the theta CI (inf if that end is <= 0)
    phi: float                 # AR(1) coefficient = 1 + b
    half_life_ar1: float       # -ln(2) / ln(phi)
    theta_exact_daily: float   # -ln(phi): the theta implied by the exact discretisation
    stationary_var: float      # sigma^2 / (2 theta)
    stationary_sd: float

    def to_dict(self) -> dict[str, float]:
        """Plain dict for building tables."""
        return asdict(self)


def fit_ou_ols(x: np.ndarray | pd.Series, ci_z: float = 1.959964) -> OUFit:
    """Fit an OU process to an evenly spaced (daily) series by OLS of dX on lagged X.

    Parameters
    ----------
    x : spread levels, one observation per trading day.
    ci_z : normal quantile for the confidence interval (default 95%).

    Notes
    -----
    * The standard error of ``b`` is the classical OLS one. Under the null of a unit root the
      t-statistic of ``b`` follows the Dickey-Fuller distribution, not Student-t, so the interval
      is only meaningful *conditional on* the spread being stationary.
    * OLS ``b`` is biased towards faster mean reversion in small samples (Kendall/Marriott-Pope:
      E[phi_hat] - phi ~ -(1 + 3 phi)/n), so short-window half-lives are biased downward.
    * If ``b >= 0`` there is no mean reversion; theta <= 0 and the half-life is returned as inf.
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 10:
        raise ValueError("need at least 10 observations to fit an OU process")
    x_lag, dx = arr[:-1], np.diff(arr)
    n = dx.size
    x_bar, dx_bar = x_lag.mean(), dx.mean()
    sxx = float(((x_lag - x_bar) ** 2).sum())
    if sxx <= 0.0:
        raise ValueError("lagged series has zero variance")
    b = float(((x_lag - x_bar) * (dx - dx_bar)).sum() / sxx)
    a = float(dx_bar - b * x_bar)
    resid = dx - (a + b * x_lag)
    resid_std = float(math.sqrt((resid ** 2).sum() / (n - 2)))
    se_b = resid_std / math.sqrt(sxx)

    theta_d = -b                       # dt = 1 trading day
    theta_se = se_b
    th_lo, th_hi = theta_d - ci_z * theta_se, theta_d + ci_z * theta_se
    mean_reverting = b < 0.0
    half_life = LN2 / theta_d if mean_reverting else math.inf
    hl_lo = LN2 / th_hi if th_hi > 0 else math.inf
    hl_hi = LN2 / th_lo if th_lo > 0 else math.inf
    phi = 1.0 + b
    if 0.0 < phi < 1.0:
        hl_ar1, theta_exact = -LN2 / math.log(phi), -math.log(phi)
    else:
        hl_ar1, theta_exact = math.inf, float("nan")
    stat_var = resid_std ** 2 / (2.0 * theta_d) if mean_reverting else math.inf

    return OUFit(
        n_obs=n, a=a, b=b, se_b=se_b, t_stat_b=b / se_b, resid_std=resid_std,
        theta_daily=theta_d, theta_annual=theta_d * TRADING_DAYS, theta_se_daily=theta_se,
        theta_ci_low_daily=th_lo, theta_ci_high_daily=th_hi,
        mu=-a / b if b != 0 else float("nan"),
        sigma_daily=resid_std, sigma_annual=resid_std * math.sqrt(TRADING_DAYS),
        half_life=half_life, half_life_ci_low=hl_lo, half_life_ci_high=hl_hi,
        phi=phi, half_life_ar1=hl_ar1, theta_exact_daily=theta_exact,
        stationary_var=stat_var, stationary_sd=math.sqrt(stat_var) if math.isfinite(stat_var) else math.inf,
    )


def passes_half_life_filter(fit: OUFit, hl_min: float = 2.0, hl_max: float = 60.0) -> tuple[bool, str]:
    """Apply the rejection rule: b >= 0, or half-life outside [hl_min, hl_max] days."""
    if fit.b >= 0:
        return False, "b >= 0 (no mean reversion)"
    if fit.half_life < hl_min:
        return False, f"half-life < {hl_min:g} days"
    if fit.half_life > hl_max:
        return False, f"half-life > {hl_max:g} days"
    return True, "ok"


def simulate_ou_exact(
    theta: float, mu: float, sigma: float, x0: float | np.ndarray, n_steps: int,
    dt: float = 1.0, n_paths: int = 1, rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate OU paths with the exact (not Euler) transition density.

    X_{t+dt} = mu + (X_t - mu) e^{-theta dt} + sigma sqrt((1 - e^{-2 theta dt}) / (2 theta)) Z

    Returns an array of shape ``(n_paths, n_steps + 1)`` whose first column is ``x0`` (a scalar,
    or one starting value per path).
    ``theta`` and ``sigma`` must be expressed in the same time unit as ``dt``.
    """
    if theta <= 0:
        raise ValueError("theta must be positive to simulate a mean-reverting OU process")
    rng = rng or np.random.default_rng(0)
    decay = math.exp(-theta * dt)
    step_sd = sigma * math.sqrt((1.0 - math.exp(-2.0 * theta * dt)) / (2.0 * theta))
    z = rng.standard_normal((n_paths, n_steps))
    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = x0
    for t in range(n_steps):
        out[:, t + 1] = mu + (out[:, t] - mu) * decay + step_sd * z[:, t]
    return out


def autocorrelation(x: np.ndarray, n_lags: int) -> np.ndarray:
    """Sample autocorrelation for lags 0..n_lags (biased estimator, as in statsmodels.acf)."""
    arr = np.asarray(x, dtype=float)
    arr = arr - arr.mean()
    denom = float((arr ** 2).sum())
    return np.array([1.0] + [float((arr[k:] * arr[:-k]).sum() / denom) for k in range(1, n_lags + 1)])


def validate_ou(
    spread: np.ndarray | pd.Series, fit: OUFit, n_paths: int = 500, n_lags: int = 60, seed: int = 42,
) -> dict[str, object]:
    """Compare the fitted OU model with the data via simulation.

    Simulates ``n_paths`` paths of the same length as ``spread`` (starting at the first observed
    value) and compares variance and autocorrelation. Returns the empirical ACF, the theoretical
    ACF ``exp(-theta k)``, the simulated mean ACF with a 5-95% band, and variance diagnostics.
    """
    arr = np.asarray(spread, dtype=float)
    rng = np.random.default_rng(seed)
    paths = simulate_ou_exact(fit.theta_daily, fit.mu, fit.sigma_daily, arr[0], arr.size - 1, 1.0, n_paths, rng)
    sim_acf = np.vstack([autocorrelation(p, n_lags) for p in paths])
    sim_var = paths.var(axis=1, ddof=1)
    emp_acf = autocorrelation(arr, n_lags)
    lags = np.arange(n_lags + 1)
    emp_var = float(arr.var(ddof=1))
    return {
        "lags": lags,
        "acf_empirical": emp_acf,
        "acf_theory": np.exp(-fit.theta_daily * lags),
        "acf_sim_mean": sim_acf.mean(axis=0),
        "acf_sim_p05": np.percentile(sim_acf, 5, axis=0),
        "acf_sim_p95": np.percentile(sim_acf, 95, axis=0),
        "var_empirical": emp_var,
        "var_stationary": fit.stationary_var,
        "var_sim_mean": float(sim_var.mean()),
        "var_sim_p05": float(np.percentile(sim_var, 5)),
        "var_sim_p95": float(np.percentile(sim_var, 95)),
        "var_ratio_emp_to_stationary": emp_var / fit.stationary_var,
        "var_empirical_pctile_in_sim": float((sim_var < emp_var).mean()),
        "acf_rmse_emp_vs_sim": float(np.sqrt(np.mean((emp_acf[1:] - sim_acf.mean(axis=0)[1:]) ** 2))),
        "acf_frac_inside_band": float(np.mean(
            (emp_acf[1:] >= np.percentile(sim_acf, 5, axis=0)[1:]) & (emp_acf[1:] <= np.percentile(sim_acf, 95, axis=0)[1:])
        )),
        "sample_paths": paths[:5],
    }


def rolling_ou(spread: pd.Series, window: int = 252) -> pd.DataFrame:
    """Re-estimate the OU parameters on every trailing ``window``-day block of ``spread``.

    The row stamped ``t`` uses observations ``t-window+1 .. t`` only, so it is known at the close
    of day ``t`` and can be used for a trade executed on ``t+1`` without look-ahead.

    Columns: a, b, theta (per day), mu, sigma (per day), half_life (days), sigma_eq
    (= sigma / sqrt(2 theta), the stationary sd) and z (= (X - mu) / sigma_eq).
    theta <= 0 rows get half_life = inf and NaN sigma_eq / z.
    """
    x = spread.astype(float)
    x_lag, dx = x.shift(1), x.diff()
    n = window - 1  # number of (dX, X_lag) regression pairs in a window of `window` levels
    r_x, r_y = x_lag.rolling(n), dx.rolling(n)
    mean_x, mean_y = r_x.mean(), r_y.mean()
    sxx = (x_lag ** 2).rolling(n).sum() - n * mean_x ** 2
    sxy = (x_lag * dx).rolling(n).sum() - n * mean_x * mean_y
    syy = (dx ** 2).rolling(n).sum() - n * mean_y ** 2
    b = sxy / sxx
    a = mean_y - b * mean_x
    resid_var = ((syy - b * sxy) / (n - 2)).clip(lower=0.0)
    sigma = np.sqrt(resid_var)
    theta = -b
    ok = theta > 0
    half_life = (LN2 / theta).where(ok, np.inf).where(theta.notna())
    mu = (-a / b).where(ok)
    sigma_eq = (sigma / np.sqrt(2.0 * theta.where(ok))).where(ok)
    out = pd.DataFrame({
        "a": a, "b": b, "theta": theta, "mu": mu, "sigma": sigma,
        "half_life": half_life, "sigma_eq": sigma_eq, "z": (x - mu) / sigma_eq,
    })
    return out


def half_life_drift_summary(roll: pd.DataFrame, hl_min: float = 2.0, hl_max: float = 60.0) -> dict[str, float]:
    """Summarise how much the rolling half-life moves (the main source of model risk)."""
    hl = roll["half_life"].dropna()
    finite = hl[np.isfinite(hl)]
    q = finite.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if len(finite) else pd.Series([np.nan] * 5)
    return {
        "n_windows": int(len(hl)),
        "hl_p05": float(q.iloc[0]), "hl_p25": float(q.iloc[1]), "hl_median": float(q.iloc[2]),
        "hl_p75": float(q.iloc[3]), "hl_p95": float(q.iloc[4]),
        "hl_p95_over_p05": float(q.iloc[4] / q.iloc[0]) if len(finite) else float("nan"),
        "pct_no_mean_reversion": float((~np.isfinite(hl)).mean() * 100.0),
        "pct_outside_band": float(((hl < hl_min) | (hl > hl_max)).mean() * 100.0),
    }


def rolling_half_life_null(fit: OUFit, window: int = 252, n_sims: int = 5000, seed: int = 42) -> dict[str, float]:
    """Sampling distribution of a ``window``-day half-life estimate if the OU parameters never changed.

    Simulates ``n_sims`` independent windows from the fitted (constant-parameter) OU process, each
    started from its stationary distribution, re-fits each by the same OLS and returns quantiles
    of the estimated half-life. This is the yardstick for the rolling analysis: a rolling half-life
    that stays inside the 1-99% band is consistent with estimation noise alone; one that leaves it
    (or loses mean reversion altogether) is evidence of a regime change.
    """
    rng = np.random.default_rng(seed)
    x0 = fit.mu + fit.stationary_sd * rng.standard_normal(n_sims)
    paths = simulate_ou_exact(fit.theta_daily, fit.mu, fit.sigma_daily, x0, window - 1, 1.0, n_sims, rng)
    x_lag, dx = paths[:, :-1], np.diff(paths, axis=1)
    xc = x_lag - x_lag.mean(axis=1, keepdims=True)
    b = (xc * (dx - dx.mean(axis=1, keepdims=True))).sum(axis=1) / (xc ** 2).sum(axis=1)
    hl = np.where(b < 0, LN2 / np.where(b < 0, -b, 1.0), np.inf)
    q = np.percentile(hl, [1, 5, 25, 50, 75, 95, 99], method="nearest")  # no interpolation across inf
    return {
        "true_half_life": fit.half_life, "p01": float(q[0]), "p05": float(q[1]), "p25": float(q[2]),
        "median": float(q[3]), "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6]),
        "pct_no_mean_reversion": float(np.isinf(hl).mean() * 100.0),
    }


def flag_regime_breaks(roll: pd.DataFrame, null_low: float, null_high: float) -> pd.DataFrame:
    """Flag dates where the rolling fit is inconsistent with the formation-period OU model.

    * ``no_reversion``: rolling theta <= 0 (the window shows no mean reversion at all);
    * ``outside_null``: rolling half-life outside ``[null_low, null_high]``, the 1-99% range that
      estimation noise alone would produce under the formation fit (see
      :func:`rolling_half_life_null`).
    Returns a boolean frame with those two columns plus ``any``.
    """
    hl = roll["half_life"]
    valid = hl.notna()
    no_rev = valid & ~np.isfinite(hl)
    outside = valid & np.isfinite(hl) & ((hl > null_high) | (hl < null_low))
    out = pd.DataFrame({"no_reversion": no_rev, "outside_null": outside})
    out["any"] = out.any(axis=1)
    return out
