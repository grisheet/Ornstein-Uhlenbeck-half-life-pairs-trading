"""Builds and executes ``ou_pairs_walkthrough.ipynb`` so that it ships with outputs.

Usage: python build_notebook.py   (run ``python main.py`` first so the price cache exists)
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Ornstein-Uhlenbeck half-life on a real pairs-trading spread

This notebook walks through the whole study step by step, using the modules in this folder
(`data.py`, `pairs.py`, `ou.py`, `backtest.py`). It follows the slide:

$$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \text{half-life} = \frac{\ln 2}{\theta}$$

Plan:

1. Download prices and split them 60% formation / 40% out-of-sample.
2. Pick cointegrated pairs **using formation data only**.
3. Estimate θ with a one-line OLS, get the half-life, cross-check and validate it.
4. See how stable the half-life is over time.
5. Turn the half-life into holding period, stop width and position size, and backtest out of sample.
6. Ask honestly whether it worked.

Text that quotes specific numbers refers to the run on prices through 2026-12-11; the code cells recompute
everything, so re-running on newer data may change them. Research code, not financial advice.
""")

code(r"""
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

from data import candidate_pairs, download_prices, split_formation_trading
from pairs import build_spread, select_pairs
from ou import (fit_ou_ols, simulate_ou_exact, validate_ou, rolling_ou, rolling_half_life_null,
                half_life_drift_summary, flag_regime_breaks)
from backtest import (BacktestConfig, prepare_signals, run_backtest, performance_metrics, trade_metrics,
                      buy_and_hold, drawdown_series, add_half_reversion_times, decay_curve,
                      position_weight, stop_z_level, time_stop_days, sensitivity_grid, cost_stress)

SEED = 42
np.random.seed(SEED)
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 4)
plt.rcParams.update({"figure.figsize": (10, 3.6), "axes.grid": True, "grid.color": "#E6E6E6",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
TEAL, RUST, DARK, GREY = "#20808D", "#A84B2F", "#1B474D", "#8A8F98"
""")

md(r"""
## 1. Data and split

Daily **adjusted** closes from Yahoo Finance (yfinance), 2015-01-01 onward. The download is cached in `data/`
so the notebook is reproducible; `download_prices(refresh=True)` fetches fresh data. If a ticker fails after
three retries a similar ticker is substituted and the swap is recorded in `notes`.

The first 60% of days is the **formation** period, the last 40% is the **trading** period. Nothing from the
trading period is used to choose pairs or estimate the hedge ratio.
""")

code(r"""
pdata = download_prices(cache_dir="data")
prices = pdata.prices
formation, trading = split_formation_trading(prices, 0.60)
split_date = trading.index[0]
print(*pdata.notes, sep="\n")
print(f"{prices.shape[1]} tickers, {len(prices)} days")
print(f"formation: {formation.index[0].date()} -> {formation.index[-1].date()}  ({len(formation)} days)")
print(f"trading:   {trading.index[0].date()} -> {trading.index[-1].date()}  ({len(trading)} days)")
prices.tail(3)
""")

md(r"""
## 2. Pair selection on the formation period

For every candidate pair (all combinations inside Energy, Banks and Staples, plus three ETF pairs = 18 tests):

1. **Engle-Granger** cointegration test on log prices.
2. **Benjamini-Hochberg** adjustment, because 18 tests at the 5% level produce about one false positive by chance.
3. Hedge ratio from `log A = α + β log B + ε`, spread `X = log A − β log B − α`.
4. **ADF** test on the spread.
5. OU fit and the half-life filter (reject if b ≥ 0, or half-life < 2 or > 60 days).

A pair is *selected* when the raw p-value is below 0.05 and it passes the half-life filter.
""")

code(r"""
cfg = BacktestConfig()
table, selected = select_pairs(formation, candidate_pairs(pdata.substitutions), 0.05, cfg.hl_min, cfg.hl_max)
exploratory = [p for p in
               (__import__("pairs").PairSpec(r.group, r.A, r.B, r.alpha, r.beta) for r in table.itertuples() if r.hl_filter_pass)]
print("selected:   ", [p.name for p in selected])
print("exploratory:", [p.name for p in exploratory], "(pass the half-life filter only; used for diagnostics)")
print(f"raw p<0.05: {int(table.coint_pass_raw.sum())} of {len(table)};  significant after BH: {int(table.bh_reject.sum())}")
table[["pair", "group", "eg_stat", "eg_pvalue", "eg_pvalue_bh", "beta", "adf_stat", "adf_pvalue", "half_life_days", "selected"]].round(3)
""")

md(r"""
**Reading the table.** Two staples pairs pass at the raw 5% level, and none survives the multiple-testing
correction (the smallest adjusted p-value is about 0.30). Finding two "significant" pairs out of 18 is roughly
what chance alone delivers, so the evidence for cointegration is weak from the start. Both selected pairs also
contain PEP, so they are not independent bets. The brief says to keep raw p < 0.05, so we continue, with that
caveat attached to everything that follows.
""")

code(r"""
fig, axes = plt.subplots(len(selected), 1, figsize=(10, 3.2 * len(selected)), sharex=True, squeeze=False)
for ax, pair in zip(axes[:, 0], selected):
    for tkr, col in ((pair.a, TEAL), (pair.b, RUST)):
        ax.plot(100 * prices[tkr] / prices[tkr].iloc[0], color=col, lw=1.1, label=tkr)
    ax.axvline(split_date, color=DARK, ls=":")
    ax.set_title(f"{pair.name}: adjusted close rebased to 100 (dotted line = start of out-of-sample)")
    ax.legend(loc="upper left", ncols=2, frameon=False)
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. OU parameters from a one-line OLS

Discretising the OU equation over one step Δt gives

$$\Delta X_t = \underbrace{\theta\mu\,\Delta t}_{a} + \underbrace{(-\theta\,\Delta t)}_{b}\,X_{t-1} + \varepsilon_t$$

so regressing the change in the spread on its lagged level gives everything:

| quantity | formula |
| --- | --- |
| mean-reversion speed | θ = −b / Δt |
| long-run mean | μ = −a / b |
| volatility | σ = sd(ε) / √Δt |
| half-life | ln 2 / θ |

With Δt = 1 the units are "per trading day"; with Δt = 1/252 they are annualised. Here is the regression done
literally in one line, then the same thing through `fit_ou_ols`, which adds standard errors.
""")

code(r"""
pair = selected[0]
x = build_spread(formation, pair)                         # formation-period spread
b, a = np.polyfit(x.shift(1).dropna(), x.diff().dropna(), 1)   # <- the one-line OLS:  dX = a + b * X_lag
print(f"{pair.name}: b = {b:.5f}, a = {a:.6f}")
print(f"theta = {-b:.5f} per day = {-b * 252:.3f} per year;  mu = {-a / b:.4f};  half-life = {math.log(2) / -b:.1f} trading days")
""")

code(r"""
fits = {p.name: fit_ou_ols(build_spread(formation, p)) for p in exploratory}
cols = ["b", "se_b", "theta_daily", "theta_annual", "mu", "sigma_daily", "sigma_annual",
        "half_life", "half_life_ci_low", "half_life_ci_high", "phi", "half_life_ar1", "stationary_var"]
ou_table = pd.DataFrame({n: f.to_dict() for n, f in fits.items()}).T[cols].astype(float)
ou_table.round(4)
""")

md(r"""
**Confidence interval.** `half_life_ci_low/high` come from b ± 1.96·SE(b). Even with seven years of data the
interval is wide: a point estimate of about 42 days is compatible with anything from roughly 29 to 80-90 days.

**AR(1) cross-check.** The same regression can be written `X_t = c + φ X_{t−1} + ε` with φ = 1 + b, and the
exact half-life is −ln 2 / ln φ. The two differ by about 0.35 days (= ln 2 / 2, the Euler approximation
ln(1+b) ≈ b), far inside the confidence interval, so they agree.
""")

code(r"""
check = ou_table[["half_life", "half_life_ar1"]].copy()
check["difference_days"] = check["half_life"] - check["half_life_ar1"]
check["difference_pct"] = 100 * check["difference_days"] / check["half_life"]
check.round(3)
""")

md(r"""
### Does the estimator work? A test on simulated data

Before trusting it on real data, simulate an OU process with a **known** θ using the exact discretisation

$$X_{t+\Delta} = \mu + (X_t-\mu)e^{-\theta\Delta} + \sigma\sqrt{\frac{1-e^{-2\theta\Delta}}{2\theta}}\;Z$$

and check that the OLS recovers it. (The same check is automated in `tests/test_ou.py`.) Then repeat on
one-year samples to see the **small-sample bias**.
""")

code(r"""
true_theta, true_mu, true_sigma = 0.05, 0.3, 0.02            # true half-life = 13.86 days
rng = np.random.default_rng(SEED)
long_path = simulate_ou_exact(true_theta, true_mu, true_sigma, true_mu, 50_000, rng=rng)[0]
f = fit_ou_ols(long_path)
print(f"50,000 days: theta_hat = {f.theta_daily:.4f} (true {true_theta}),  mu_hat = {f.mu:.3f},  "
      f"sigma_hat = {f.sigma_daily:.4f}")
print(f"             half-life: ln2/theta = {f.half_life:.2f}, AR(1) form = {f.half_life_ar1:.2f}, true = {math.log(2) / true_theta:.2f} days")

# Small-sample bias: true half-life 42 days, estimated on 252-day samples
th = math.log(2) / 42
rng = np.random.default_rng(SEED)
starts = (0.01 / math.sqrt(2 * th)) * rng.standard_normal(3000)
paths = simulate_ou_exact(th, 0.0, 0.01, starts, 251, n_paths=3000, rng=rng)
hl_hat = np.array([fit_ou_ols(p).half_life for p in paths])
print(f"\nTrue half-life 42 days, 252-day samples: median estimate = {np.median(hl_hat):.1f} days, "
      f"5-95% range = {np.percentile(hl_hat, 5):.0f} to {np.percentile(hl_hat, 95):.0f} days")
plt.hist(np.clip(hl_hat, 0, 150), bins=60, color=TEAL, alpha=0.85)
plt.axvline(42, color=RUST, lw=2, label="true half-life (42 d)")
plt.axvline(np.median(hl_hat), color=DARK, lw=2, ls="--", label=f"median estimate ({np.median(hl_hat):.0f} d)")
plt.title("Half-life estimated on one year of data when the truth is 42 days")
plt.xlabel("Estimated half-life (days, clipped at 150)"); plt.legend(frameon=False); plt.show()
""")

md(r"""
With a long sample the estimator is accurate. With **one year** of data it is biased towards *faster* mean
reversion: a true 42-day half-life is typically reported as about 22 days, and the estimate can land anywhere
from about 10 to 70 days purely by chance. This matters later, because the trading rules use one-year rolling
estimates.

### Validating the fitted model against the data

Simulate the fitted process and compare it with the formation spread: the variance against the stationary
variance σ²/(2θ), and the autocorrelation against exp(−θk).
""")

code(r"""
fig, axes = plt.subplots(len(selected), 2, figsize=(12, 3.4 * len(selected)), squeeze=False,
                         gridspec_kw={"width_ratios": [1.5, 1]})
rows = []
for row, pair in zip(axes, selected):
    x, fit = build_spread(formation, pair), fits[pair.name]
    val = validate_ou(x, fit, n_paths=500, n_lags=60, seed=SEED)
    rows.append({"pair": pair.name, "sample variance": val["var_empirical"], "sigma^2/(2 theta)": val["var_stationary"],
                 "ratio": val["var_ratio_emp_to_stationary"], "simulated var (mean)": val["var_sim_mean"],
                 "sim 5%": val["var_sim_p05"], "sim 95%": val["var_sim_p95"],
                 "share of ACF lags inside sim band": val["acf_frac_inside_band"]})
    for p in val["sample_paths"][:4]:
        row[0].plot(x.index, p, color=GREY, lw=0.6, alpha=0.7)
    row[0].plot(x.index, x, color=TEAL, lw=1.2)
    row[0].axhline(fit.mu, color=RUST, lw=0.9)
    for k in (-2, 2):
        row[0].axhline(fit.mu + k * fit.stationary_sd, color=RUST, lw=0.9, ls="--")
    row[0].set_title(f"{pair.name}: actual spread (teal) vs simulated OU paths (grey), with μ ± 2σ")
    row[1].fill_between(val["lags"], val["acf_sim_p05"], val["acf_sim_p95"], color=GREY, alpha=0.3, label="simulated 5-95%")
    row[1].plot(val["lags"], val["acf_theory"], color=RUST, ls="--", label="theory")
    row[1].plot(val["lags"], val["acf_empirical"], color=TEAL, label="empirical")
    row[1].set_title("Autocorrelation"); row[1].set_xlabel("Lag (days)"); row[1].legend(frameon=False)
plt.tight_layout(); plt.show()
pd.DataFrame(rows).set_index("pair").round(5)
""")

md(r"""
For the two selected pairs the OU model is a reasonable description **of the formation period**: the sample
variance is close to σ²/(2θ) and the empirical autocorrelation sits inside the simulated band. (For the
exploratory ETF pairs it is not; see `REPORT.md`.) A good in-sample fit says nothing yet about the future.

## 4. Rolling stability of the half-life

Re-estimate θ on every trailing 252-day window. The shaded band is the 1-99% range a one-year estimate would
show **if the parameters never changed** (from 5,000 simulations of the fitted process). Leaving the band, or
losing mean reversion altogether (θ ≤ 0), is flagged as a regime break.
""")

code(r"""
signals = prepare_signals(prices, exploratory, cfg.window)       # spread + rolling OU, trailing windows only
nulls = {p.name: rolling_half_life_null(fits[p.name], cfg.window, 5000, SEED) for p in exploratory}

fig, axes = plt.subplots(len(selected), 1, figsize=(10, 3.0 * len(selected)), sharex=True, squeeze=False)
drift = []
for ax, pair in zip(axes[:, 0], selected):
    roll, null, fit = signals[pair.name], nulls[pair.name], fits[pair.name]
    hl = roll["half_life"].dropna()
    brk = flag_regime_breaks(roll, null["p01"], null["p99"])["any"].reindex(hl.index)
    ax.fill_between(hl.index, 1, 1000, where=brk.to_numpy(), color=RUST, alpha=0.18, lw=0, label="regime-break flag")
    ax.axhspan(null["p01"], null["p99"], color=TEAL, alpha=0.12, label="noise band (constant parameters)")
    ax.plot(hl.where(np.isfinite(hl)).clip(upper=1000), color=DARK, lw=1.0, label="rolling half-life")
    ax.axhline(fit.half_life, color=TEAL, ls="--", label="formation half-life")
    ax.axvline(split_date, color=DARK, ls=":")
    ax.set_yscale("log"); ax.set_ylim(1, 1000); ax.set_ylabel("days (log)")
    ax.set_title(f"{pair.name}: rolling 252-day half-life (formation estimate {fit.half_life:.1f} d)")
    oos = roll.loc[split_date:]
    drift.append({"pair": pair.name, "formation HL": fit.half_life, "noise median": null["median"],
                  **half_life_drift_summary(oos, cfg.hl_min, cfg.hl_max), "noise p95/p05": null["p95"] / null["p05"],
                  "pct_days_flagged": 100 * float(brk.loc[split_date:].mean())})
axes[0, 0].legend(loc="lower left", ncols=4, frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
pd.DataFrame(drift).set_index("pair").rename(columns={"pct_outside_band": "pct_outside_2_60d"}).round(1)
""")

md(r"""
`pct_outside_2_60d` is the share of out-of-sample days on which the rolling half-life was outside the tradable
2-60 day range (no new entries on those days); `pct_days_flagged` is the share flagged as a regime break.

The rolling half-life is anything but a constant. Out of sample its 5th-to-95th percentile range spans a factor
of 10 (PEP/PG) and almost 30 (KO/PEP), against about 7 from estimation noise alone, and KO/PEP shows no mean
reversion at all on a meaningful share of days. **This is the main model risk**: every rule below takes the
half-life as an input, and that input is both noisy and drifting.

## 5. Trading rules driven by the half-life

All inputs are rolling estimates known at the close of the signal day; orders fill at the **next day's close**.

| rule | implementation |
| --- | --- |
| z-score | z = (X − μ) / (σ / √(2θ)) |
| entry | \|z\| > 2, rolling half-life between 2 and 60 days |
| exit | \|z\| < 0.5 |
| time stop | 3 × half-life trading days |
| stop-loss | \|z\| > 3 + 0.5 · min(HL / 20, 2) |
| size | (10% / √N) / annualised spread vol × min(1, 20 / HL), capped at 1x gross per pair and 2x in total |
| costs | 5 bps per side per leg, 50 bps a year borrow on the short leg |

The table below shows how the three half-life-driven quantities respond. Short half-life: tight stop, short
leash, full size. Long half-life: wider stop, longer leash, smaller size.
""")

code(r"""
demo = pd.DataFrame([{"half-life (days)": h,
                      "stop-loss |z|": stop_z_level(h, cfg),
                      "time stop (days)": time_stop_days(h, cfg),
                      "leg-A weight (x equity)": position_weight(0.008, h, 0.75, len(selected), cfg),
                      "fixed-size weight": position_weight(0.008, h, 0.75, len(selected), cfg.fixed_size())}
                     for h in (3, 5, 10, 20, 40, 60)]).set_index("half-life (days)")
demo.round(3)
""")

md(r"""
## 6. Out-of-sample backtest

Three curves: the half-life-driven strategy, a fixed-size version that ignores the half-life (same signals,
no size scaling, fixed 3.5σ stop, fixed 60-day time stop) and SPY buy and hold.
""")

code(r"""
res_hl = run_backtest(prices, selected, split_date, cfg, signals)
res_fx = run_backtest(prices, selected, split_date, cfg.fixed_size(), signals)
spy = buy_and_hold(prices["SPY"], split_date)

perf = pd.DataFrame({
    "Half-life sized": {**performance_metrics(res_hl.returns), **trade_metrics(res_hl.trades)},
    "Fixed size": {**performance_metrics(res_fx.returns), **trade_metrics(res_fx.trades)},
    "SPY buy & hold": performance_metrics(spy),
})
perf.round(3)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot((1 + spy).cumprod(), color=GREY, label="SPY buy & hold")
axes[0].plot(res_hl.equity, color=TEAL, lw=1.6, label="Half-life sized")
axes[0].plot(res_fx.equity, color=RUST, lw=1.3, label="Fixed size")
axes[0].set_title("Growth of $1, net of costs"); axes[0].legend(frameon=False)
axes[1].fill_between(spy.index, 100 * drawdown_series((1 + spy).cumprod()), 0, color=GREY, alpha=0.35, label="SPY")
axes[1].plot(100 * drawdown_series(res_hl.equity), color=TEAL, lw=1.4, label="Half-life sized")
axes[1].plot(100 * drawdown_series(res_fx.equity), color=RUST, lw=1.2, label="Fixed size")
axes[1].set_title("Drawdown (%)"); axes[1].legend(frameon=False, loc="lower center")
plt.tight_layout(); plt.show()
""")

md(r"""
### The trades

`gap_closed_frac` is the share of the entry deviation (measured against the entry-date μ) that the spread itself
had closed by the exit. A value near 1 is a real reversion; a negative value means the spread moved further
away.
""")

code(r"""
trades = add_half_reversion_times(res_hl.trades, signals)
view = trades[["pair", "direction", "entry_date", "exit_date", "exit_reason", "duration_days", "z_signal", "half_life_entry",
                "stop_z", "time_stop_days", "gross_frac_of_equity", "net_return_on_gross", "mae_sigma", "gap_closed_frac",
                "half_rev_days_posthoc", "ou_fpt_median_days"]].copy()
num = view.select_dtypes("number").columns
view[num] = view[num].round(3)
view
""")

md(r"""
Only a handful of trades in almost five years, most of them losers. Look at the exits labelled `reverted` with a
**negative** `gap_closed_frac`: the z-score came back inside ±0.5 not because the spread returned, but because
the rolling μ and σ moved toward the spread as the window absorbed the move. The next cell shows one such trade.
""")

code(r"""
bad = trades[(trades.exit_reason == "reverted") & (trades.gap_closed_frac < 0.5)]
if len(bad):
    t = bad.iloc[0]
    w = signals[t.pair].loc[t.signal_date - pd.Timedelta(days=45): t.exit_date + pd.Timedelta(days=20)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    axes[0].plot(w["spread"], color=DARK, label="spread")
    axes[0].plot(w["mu"], color=RUST, label="rolling μ")
    axes[0].fill_between(w.index, w["mu"] - 2 * w["sigma_eq"], w["mu"] + 2 * w["sigma_eq"], color=TEAL, alpha=0.15, label="rolling μ ± 2σ")
    lo, hi = w["spread"].min(), w["spread"].max()
    axes[0].set_ylim(lo - 0.6 * (hi - lo), hi + 0.6 * (hi - lo))
    axes[1].plot(w["z"], color=TEAL); axes[1].axhline(0, color=GREY, lw=0.8)
    for lvl in (cfg.entry_z, -cfg.entry_z, cfg.exit_z, -cfg.exit_z):
        axes[1].axhline(lvl, color=GREY, ls=":")
    axes[1].set_ylim(-4.5, 4.5)
    for ax in axes:
        ax.axvline(t.entry_date, color=DARK, ls="--"); ax.axvline(t.exit_date, color=DARK, ls="--")
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_title(f"{t.pair} {t.direction}: spread and rolling band (dashed = entry / exit)"); axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title("Rolling z-score: 'reverts' without the spread reverting")
    plt.tight_layout(); plt.show()
else:
    print("No 'reverted' exit with less than half of the gap closed in this run.")
""")

md(r"""
### Realised reversion against the OU prediction

For the diagnostics that need more trades and a wider range of half-lives, the same rules are also run on the
five *exploratory* pairs (those that pass the half-life filter whether or not they are cointegrated). This run
is for diagnosis only.

The chart measures time in units of each trade's entry half-life. If the model were right, the average
remaining deviation would follow the dashed curve and cross 0.5 at exactly one half-life.
""")

code(r"""
exp_hl = run_backtest(prices, exploratory, split_date, cfg, signals)
exp_fx = run_backtest(prices, exploratory, split_date, cfg.fixed_size(), signals)
t_exp = add_half_reversion_times(exp_hl.trades, signals)
dc = decay_curve(t_exp, signals)
plt.figure(figsize=(8, 4))
plt.plot(dc.half_lives, dc.predicted, color=RUST, ls="--", lw=1.6, label="OU prediction")
plt.plot(dc.half_lives, dc.realised_mean, color=TEAL, marker="o", ms=4, label="realised, mean")
plt.plot(dc.half_lives, dc.realised_median, color=DARK, marker="s", ms=3, label="realised, median")
plt.axhline(0.5, color=GREY, ls=":"); plt.ylim(-0.05, 1.35)
plt.xlabel("Time since entry signal (multiples of entry half-life)"); plt.ylabel("Remaining / entry deviation")
plt.title(f"{len(t_exp)} out-of-sample entries"); plt.legend(frameon=False); plt.show()

summary = t_exp.groupby("pair").agg(
    trades=("net_pnl", "size"), entry_half_life=("half_life_entry", "median"),
    ou_first_passage_days=("ou_fpt_median_days", "median"),
    pct_halved_in_trade=("half_rev_days_in_trade", lambda s: 100 * s.notna().mean()),
    days_to_half_posthoc=("half_rev_days_posthoc", "median"),
    avg_duration=("duration_days", "mean"), win_rate=("net_pnl", lambda s: (s > 0).mean()))
summary.round(2)
""")

md(r"""
Out of sample the deviations did **not** decay at the predicted rate: after one predicted half-life roughly
two thirds of the deviation was still there, and it never reached one half on average. `ou_first_passage_days`
is the model's median time for a deviation to *first touch* half its entry size; it is shorter than the
half-life because noise lets individual paths touch the level early, whereas the half-life describes the
average path.

### Half-life against drawdown

The slide says long half-life trades need more room and smaller size. Left: the room each trade needed (maximum
adverse excursion in entry-σ units) at fixed size. Right: the worst running loss per trade in % of equity, with
and without half-life sizing.
""")

code(r"""
display(Image("charts/07_half_life_vs_drawdown.png", width=950))
tf, th_ = exp_fx.trades, exp_hl.trades
split_hl = cfg.hl_ref
out = {}
for label, t in (("fixed size", tf), ("half-life sized", th_)):
    g = t.groupby(np.where(t.half_life_entry <= split_hl, f"HL <= {split_hl:g} d", f"HL > {split_hl:g} d"))
    out[label] = g.agg(trades=("net_pnl", "size"), mae_sigma_mean=("mae_sigma", "mean"), mae_sigma_max=("mae_sigma", "max"),
                       loss_pct_equity_mean=("max_trade_drawdown_on_equity", lambda s: 100 * s.mean()),
                       loss_pct_equity_max=("max_trade_drawdown_on_equity", lambda s: 100 * s.max()))
pd.concat(out).round(2)
""")

md(r"""
The evidence for the claim is mixed at best. In σ units, long half-life trades did not need more room; the
largest adverse moves came from trades entered when the rolling half-life looked *short*. In equity terms the
long half-life trades did lose more at fixed size, and half-life sizing reduced that, but the comparison is
dominated by SPY/IVV (tiny spread, most of the short half-life trades). Sizing down for long half-lives is a
sensible risk control; it is not evidence that the half-life forecasts how much room a trade needs.

### Sensitivity and cost stress
""")

code(r"""
grid = sensitivity_grid(prices, selected, split_date, cfg, signals)
print("Net Sharpe by entry z (rows) and time-stop multiple (columns), selected pairs:")
display(grid.pivot(index="entry_z", columns="time_stop_mult", values="sharpe").round(2))
print("Number of trades:")
display(grid.pivot(index="entry_z", columns="time_stop_mult", values="n_trades"))
print("Cost stress (0x = before costs):")
cost_stress(prices, selected, split_date, cfg, signals)[["cost_mult", "commission_bps_per_side", "borrow_bps_per_year",
                                                         "total_return", "cagr", "sharpe", "max_drawdown", "total_costs_pct_equity"]].round(4)
""")

md(r"""
No region of the grid rescues the strategy, and it loses money even at zero cost, so costs are not the problem.

## 7. Conclusion

**Does it work after costs? No, not on this universe and period.**

- The estimation recipe is sound. The one-line OLS recovers a known θ, agrees with the AR(1) formula, and the
  fitted process matches the formation-period variance and autocorrelation of the selected spreads.
- The inputs are weak. Two of 18 pairs pass at the raw 5% level and none after correcting for multiple tests.
- The half-life is not stable. One-year estimates are biased short and swing by an order of magnitude, and
  both selected spreads drifted far outside their formation range out of sample.
- The rules lost a little money on very few trades, before and after costs. Half-life sizing lost less than
  fixed size mainly because it held smaller positions.
- With so few trades, none of the performance numbers is statistically meaningful.

**Limitations.** OLS bias in θ for small samples; non-stationary parameters; cointegration breakdown; a
hand-picked universe of surviving large caps and textbook ETF pairs; idealised fills at the next close with
flat costs; many arbitrary design choices. This is an educational replication, not financial advice.

The full write-up with every table is in `REPORT.md`; all numbers are in `csv/`.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
out = HERE / "ou_pairs_walkthrough.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
