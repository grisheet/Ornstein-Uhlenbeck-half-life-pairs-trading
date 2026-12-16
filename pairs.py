"""Pair selection on the formation period only: Engle-Granger cointegration, Benjamini-Hochberg
correction, OLS hedge ratio, spread construction and ADF test."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint

from ou import fit_ou_ols, passes_half_life_filter


@dataclass(frozen=True)
class PairSpec:
    """A tradable pair with its formation-period hedge ratio. Spread = log A - beta log B - alpha."""

    group: str
    a: str
    b: str
    alpha: float
    beta: float

    @property
    def name(self) -> str:
        return f"{self.a}/{self.b}"


def hedge_ratio(log_a: pd.Series, log_b: pd.Series) -> tuple[float, float]:
    """OLS of log(A) on a constant and log(B). Returns ``(alpha, beta)``."""
    res = sm.OLS(log_a.to_numpy(), sm.add_constant(log_b.to_numpy())).fit()
    return float(res.params[0]), float(res.params[1])


def build_spread(prices: pd.DataFrame, pair: PairSpec) -> pd.Series:
    """Spread X_t = log A_t - beta log B_t - alpha, using the *fixed* formation alpha and beta.

    Can be evaluated on any date range; no parameter is re-estimated here.
    """
    x = np.log(prices[pair.a]) - pair.beta * np.log(prices[pair.b]) - pair.alpha
    return x.rename(pair.name)


def select_pairs(
    formation_prices: pd.DataFrame,
    candidates: list[tuple[str, str, str]],
    p_threshold: float = 0.05,
    hl_min: float = 2.0,
    hl_max: float = 60.0,
) -> tuple[pd.DataFrame, list[PairSpec]]:
    """Run the full selection pipeline on formation-period prices.

    Steps per candidate ``(group, A, B)``:
    1. Engle-Granger test on log prices (A dependent, constant included).
    2. Benjamini-Hochberg adjustment of the p-values across all candidates.
    3. Hedge ratio by OLS and spread construction.
    4. ADF test on the spread.
    5. OU fit and half-life filter.

    A pair is *selected* when raw EG p < ``p_threshold`` and it passes the half-life filter. The
    BH-adjusted p-value is reported next to it (``bh_reject`` says whether it would also survive
    the multiple-testing correction at the same level).

    Returns the full table (one row per candidate) and the list of selected ``PairSpec``.
    """
    logp = np.log(formation_prices)
    rows: list[dict[str, object]] = []
    specs: dict[str, PairSpec] = {}
    for group, a, b in candidates:
        if a not in logp or b not in logp:
            continue
        eg_stat, eg_p, _ = coint(logp[a], logp[b], trend="c", autolag="AIC")
        alpha, beta = hedge_ratio(logp[a], logp[b])
        spec = PairSpec(group, a, b, alpha, beta)
        spread = build_spread(formation_prices, spec)
        with warnings.catch_warnings():  # statsmodels announces a future return-type change
            warnings.simplefilter("ignore", FutureWarning)
            adf_stat, adf_p, adf_lags, *_ = adfuller(spread.to_numpy(), regression="c", autolag="AIC")
        fit = fit_ou_ols(spread)
        hl_ok, hl_reason = passes_half_life_filter(fit, hl_min, hl_max)
        specs[spec.name] = spec
        rows.append({
            "pair": spec.name, "group": group, "A": a, "B": b,
            "eg_stat": eg_stat, "eg_pvalue": eg_p,
            "alpha": alpha, "beta": beta,
            "adf_stat": adf_stat, "adf_pvalue": adf_p, "adf_lags": adf_lags,
            "ou_b": fit.b, "half_life_days": fit.half_life,
            "hl_filter_pass": hl_ok, "hl_filter_reason": hl_reason,
        })
    table = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(table["eg_pvalue"].to_numpy(), alpha=p_threshold, method="fdr_bh")
    table.insert(6, "eg_pvalue_bh", p_adj)
    table.insert(7, "bh_reject", reject)
    table["coint_pass_raw"] = table["eg_pvalue"] < p_threshold
    table["selected"] = table["coint_pass_raw"] & table["hl_filter_pass"]
    table = table.sort_values("eg_pvalue").reset_index(drop=True)
    selected = [specs[name] for name in table.loc[table["selected"], "pair"]]
    return table, selected
