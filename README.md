# OU half-life pairs trading: replication and out-of-sample test

**[Open the interactive study](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/)** · [Watch the 53-second overview](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#video) · [Full report](REPORT.md) · [Notebook](ou_pairs_walkthrough.ipynb)

Models a pairs-trading spread as an Ornstein-Uhlenbeck process, `dX = θ(μ − X)dt + σ dW`, estimates θ with a
plain OLS regression of the change in the spread on its lagged level (no Kalman filter), converts it to a
half-life `ln 2 / θ`, and uses that half-life to set the holding period, the stop width and the position size.
The result is backtested out of sample, net of costs, against a fixed-size version and SPY buy and hold.

Educational research code. Nothing here is financial advice.

## Beyond the original four trades

[Compare 20 years of results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#validation) · [Explore costs and fills](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/) · [All studies and research code](research/README.md)

**The strategy remains unproven.** The [new market conditions model](research/fieldwork/README.md) gained **6.52% and 2.20% in total over 2005–2024**. Delayed trades and doubled charges reduced those results to **+1.54% and −0.69%**. Excluding 2008 and 2020 from both training and trading left losses in both groups under stress. All 28 statistical intervals included zero. The [2027 paper workflow](research/fieldwork/OPERATIONS.md) is ready for supplied data. No live collection or trading is active.

The [earlier four-day study](research/horizon/README.md) trained the model to predict four trading sessions of profit after costs. The two main simulations gained **3.52% and 2.31% in total over 2005–2024**. With one more day of delay and double the costs, they lost 1.40% and 1.68%. The half-life formula overestimated how much the gap between two stocks would close. No real trades were placed.

The earlier mid-cap rule checked open trades after five and ten sessions. It lost **2.12% on 157 trades** over 2005–2024. A separate, exploratory four-session exit across two additional groups gained **1.59% on 290 trades** over the full 20 years. Removing 2008 left a gain of 0.07%. Slower fills and doubled charges produced a 1.95% loss. These simulations do not establish a reliable profit.

Read the [plain-language findings](research/midcap/payoff/OVERVIEW.md), [six-page PDF](research/reports/Payoff-Study.pdf) or [paper recorder guide](research/midcap/payoff/PAPER.md). The public archive includes fitted models and summary tables. Full historical replays of the follow-up studies use separate private snapshots.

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
| `research/` | [Follow-up studies](research/README.md), fitted models, public results and five reports |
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
