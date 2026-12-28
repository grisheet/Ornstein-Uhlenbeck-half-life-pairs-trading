# Ornstein–Uhlenbeck half-life pairs trading

**Research release 1.0 · No capital authorized**

[Interactive results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/) · [Watch the 46-second overview](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#video) · [Downloads](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#downloads) · [Technical paper](research/reports/Research-Release.pdf) · [Audit and replication](research/release/README.md) · [Release files](https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading/releases/tag/v1.0.0)

Can the time it takes a price gap to shrink help identify profitable trades? The raw estimate overstated how far prices would move during a four-session trade. Adding information about market conditions improved results in one portfolio. Neither portfolio established reliable profitability.

| Simulated total return, 2005–2024 | Across rank 2,100 | Combined groups |
|---|---:|---:|
| Base costs | +6.52% | +2.20% |
| Annualized base return | +0.32% | +0.11% |
| Slower execution and doubled charges | +1.54% | −0.69% |
| Same stress, excluding 2008 and 2020 from training and trading | −1.86% | −1.60% |

Each simulation started with $100,000. Idle cash earned zero in this table. The groups overlap in time. All 28 adjusted intervals included zero. See [the trading and cash assumptions](research/fieldwork/README.md), [the study archive](research/README.md) and [the interactive cost explorer](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/fieldwork/).

**Development stops here.** The parameters and approval rules are frozen. The [2027 paper workflow](research/fieldwork/OPERATIONS.md) requires new, verified data before collection. It is inactive. A full prospective record and independent review remain outstanding. This is educational research and is not financial advice.

## The original experiment

[Original report](REPORT.md) · [Notebook](ou_pairs_walkthrough.ipynb)

The original study fits an Ornstein–Uhlenbeck spread with ordinary least squares. Half-life determines the holding limit, stop width and size. This experiment lost 3.82% after costs on just four trades. Its code, tables and notebook remain intact. The later experiments use a fixed holding period and separate entry models.

## Quick start

The original replication uses Yahoo Finance daily adjusted closes via [yfinance](https://github.com/ranaroussi/yfinance). A cached copy in `data/` lets it run without a fresh download.

```bash
pip install -r requirements.txt
python main.py              # full pipeline using the cached prices in data/ (reproduces the delivered numbers)
python main.py --refresh    # re-download prices from Yahoo Finance first (numbers will move with new data)
pytest -q tests             # 18 unit tests
python build_notebook.py    # rebuild and re-execute the walkthrough notebook
```

`main.py` rewrites `csv/`, `charts/` and `REPORT.md` in this folder (or in `--output DIR`). The random seed is
fixed at 42, so the same prices give the same output.

## Research website

See [site/README.md](site/README.md) for local setup, verification and GitHub Pages deployment. The site reads the generated tables and charts at build time.

## Where to start reading

| file | what it is |
| --- | --- |
| `REPORT.md` | Methodology, every results table, limitations and the conclusion |
| `ou_pairs_walkthrough.ipynb` | Step-by-step notebook with explanations and outputs embedded |
| `charts/` | Nine PNG charts (prices, spread with bands, OU simulation vs actual, rolling half-life, equity curves, drawdowns, half-life vs drawdown, sensitivity grid, decay vs OU prediction) |
| `research/` | [Follow-up studies](research/README.md), fitted models, public results and six reports |
| `csv/` | Pair-selection table, OU parameters, trade log, performance metrics eight supporting tables and daily paths for equity and rolling half-life |

## Project structure

| module | responsibility |
| --- | --- |
| `data.py` | Universe, yfinance download with retry / ticker substitution / cache, candidate pairs, 60/40 split |
| `pairs.py` | Engle-Granger test, Benjamini-Hochberg correction, OLS hedge ratio, spread, ADF, half-life filter |
| `ou.py` | OLS estimator of θ, μ, σ and half-life with SE and 95% CI, AR(1) cross-check, exact simulation, validation against ACF and variance, rolling 252-day estimates, regime-break flags |
| `backtest.py` | Rolling z-score, entry/exit/stop/time-stop rules, half-life sizing, costs, metrics, reversion diagnostics, sensitivity grid, cost stress |
| `report.py` | Charts and the Markdown report |
| `main.py` | Runs everything end to end |
| `build_notebook.py` | Generates and executes the notebook |
| `tests/test_ou.py` | Estimator recovers a known θ on simulated OU data, CI coverage, AR(1) agreement, small-sample bias, rolling = direct fit, no look-ahead |
| `tests/test_backtest.py` | No look-ahead, one-day execution lag, exposure caps, half-life scaling rules, metric formulas |

## Method in brief

1. **Data.** Daily adjusted closes from Yahoo Finance via yfinance, 2015-01-01 onward. Energy (XOM, CVX, COP),
   banks (JPM, BAC, WFC, C), staples (KO, PEP, PG, CL), all pairs within each group, plus GLD/GDX, EWA/EWC and
   SPY/IVV: 18 candidate pairs. First 60% of days = formation, last 40% = out-of-sample trading.
2. **Selection (formation only).** Engle-Granger on log prices, keep raw p < 0.05, report Benjamini-Hochberg
   adjusted p-values, hedge ratio from `log A = α + β log B + ε`, ADF on the spread.
3. **OU fit.** `ΔX_t = a + b X_{t−1} + ε`; θ = −b/Δt, μ = −a/b, σ = sd(ε)/√Δt, half-life = ln 2/θ. Pairs with
   b ≥ 0 or a half-life outside 2-60 days are rejected.
4. **Rules.** z = (X − μ)/(σ/√(2θ)) from a trailing 252-day fit. Enter at |z| > 2, exit at |z| < 0.5, time stop
   at 3 × half-life, stop-loss at |z| > 3 + 0.5·min(HL/20, 2). Size = volatility target (10%) × min(1, 20/HL),
   at most 1x gross per pair and 2x in total. Costs: 5 bps per side per leg and 50 bps a year borrow.

## Conventions and assumptions

- **Execution lag.** A signal computed at the close of day t is filled at the **close of day t+1**. Stops use
  the same lag.
- **No look-ahead.** Pair choice, hedge ratio and the formation fit use formation data only. Out-of-sample
  z-scores use trailing windows that end on the signal day. Two unit tests check this by altering future data.
- **"Selected" vs "exploratory".** Selected = raw Engle-Granger p < 0.05 and half-life filter passed; only
  these are in the headline backtest. Exploratory = half-life filter passed but not cointegrated; traded only in
  a separately labelled diagnostic run to get a wider range of half-lives.
- **Fixed-size benchmark.** Same signals, no half-life scaling, fixed 3.5σ stop, fixed 60-day time stop.
- **Extra rules not in the brief.** A position is closed if the rolling θ turns non-positive; after a stop or
  time stop the pair is re-armed only once |z| is back inside the entry threshold; no entry if |z| is already
  beyond the stop level.
- **Returns.** Close-to-close on adjusted prices, share counts fixed from entry to exit, Sharpe with a 0%
  risk-free rate, no interest on cash.
- **Data substitution.** If a ticker fails after three attempts, a similar ticker from `data.SUBSTITUTES` is
  used and the swap is written to the report. In the delivered run all 17 tickers downloaded without
  substitution.

## Results of the delivered run (prices through 2026-12-11)

Out-of-sample period 2022-03-01 to 2026-12-11, net of costs.

| | CAGR | vol | Sharpe | max drawdown | trades |
| --- | ---: | ---: | ---: | ---: | ---: |
| Half-life sized (PEP/PG, KO/PEP) | -0.8% | 1.7% | -0.47 | -4.9% | 4 |
| Fixed size, same signals | -1.7% | 2.7% | -0.62 | -9.1% | 4 |
| SPY buy and hold | 12.4% | 17.5% | 0.76 | -22.1% | n/a |

- 2 of 18 pairs pass at raw p < 0.05 and none after the Benjamini-Hochberg correction.
- Formation half-lives are about 42 days with a 95% interval of roughly 28 to 90 days.
- The rolling one-year half-life swings by 10x to 28x out of sample and both spreads left their formation range.
- The strategy lost money before costs as well (-3.5% in total at zero cost), so the signal failed, not the
  cost assumption. Half-life sizing lost less than fixed size mainly because positions were smaller.
- Four trades is far too few for any statistical claim.

## Limitations

- **OLS bias in θ.** In small samples the estimate is biased toward faster mean reversion; on a 252-day window
  a true 42-day half-life is typically estimated at about 22 days. No correction is applied.
- **Non-stationarity.** μ, θ and σ are assumed constant and are not.
- **Cointegration breakdown.** In-sample cointegration is not guaranteed to persist, and here it did not.
- **Survivorship and selection.** The universe is a hand-picked list of currently listed large caps and
  well-known ETF pairs; nothing delisted is included.
- **Execution.** Idealised fills at the next close, flat costs, borrow always available, no margin modelling.
- **Not financial advice.** This is a study of a method, not a trading recommendation.

See `REPORT.md` for the full list and the evidence behind each point.
