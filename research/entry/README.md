# Study 07 · When does the return arrive?

**Keep this model in research.** Waiting one session cost the strategy much of its apparent profit. Acting sooner produced small gains concentrated in 2008. The review rule gained 0.71% in the second decade. Both early-entry variants lost money over that period. All three lost money under delayed, higher-cost execution.

## Combined account

One simulated $100,000 account shared by two disjoint groups of stock pairs. Returns below compound over 2005–2024. The comparison uses 5,033 market sessions, whole shares and idle cash earning zero. The portfolio was usually in cash.

| Decision | Trades | Base total | Without 2008 | 2015–2024 | Slower fills | Double costs | Both stresses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Review after one session, hold four | 130 | −0.19% | −0.38% | +0.71% | −0.49% | −1.57% | −1.73% |
| Decide immediately, hold one | 101 | +0.82% | +0.15% | −0.38% | −0.23% | −0.07% | −1.14% |
| Same early forecast, hold four | 99 | +1.92% | −0.31% | −0.92% | +0.54% | +0.83% | −0.32% |

[Annual returns](reference/calendar.csv) · [Early forecast results](reference/stress.csv) · [Original design](DESIGN.md) · [Exploratory follow-up](EARLY.md)

The early rule decides at the signal close and can first fill at the next close. The review rule observes one additional session before deciding. Both ignore returns up to the entry fill. Slower fills move both entry and exit back one session. Ordinary costs are 0.10% of dollars traded plus 2% annualized short borrowing. Stress doubles both charges. A further delay of the early one-session exit produced −1.70% under delayed entry and double costs.

### Why we investigated earlier entries

- For the preceding study's 290 approvals, equal dollars on each leg produced an average net gain of **0.219% per four-session trade**. Moving both fills back one session changed the average to **−0.054%**. All 290 histories were complete. This was a matched diagnostic, separate from account returns. [Full comparison](reference/timing.csv)
- The review model's primary combined portfolio earned $1,131.76 before costs and paid $1,325.24 in trading and borrowing charges, losing $193.47 after rounding. Trading costs would have needed to fall below about 8.42 basis points per dollar for the same positions to break even at the modeled borrow rate. [Cost sensitivity](reference/costs.csv)
- The early one-session account made $822.41. It took 46 of its 101 trades in 2008 and held positions on only 76 of 5,033 dates. Mean gross exposure was 0.09% of account value. Scaling up could change borrowing, available liquidity and losses.
- On the separate cross-band comparison, a short leg's final record on April 18, 2005 had no valid price or return. The primary 30% adverse move leads to −0.06% for that account. A flat mark produces +0.37% and a 100% adverse move produces −1.15%. Settlement is unknown. This trade was outside the combined book. [Sensitivity](reference/missing.csv)

### What the evidence supports

The main forecast predicted the remaining net return after the review. Aggregate error was slightly worse than a simpler model in the combined book, the original mid-cap book and the cross-band comparison. Of 2,173 combined signals, 2,107 still qualified at review. Of 193 positive full forecasts, 62 were vetoed for correlation, slope or volatility changes. One of the remaining 131 could not be sized. The veto improved the account relative to the unrestricted positive forecast, with no conclusive statistical advantage. [Forecasts](reference/forecasts.csv) · [Controls](reference/comparison.csv)

The analysis resampled aligned calendar quarters 30,000 times for both one- and two-year blocks. None of 36 adjusted main intervals or 30 separately adjusted early intervals established a positive advantage. Main and early experiments share previously studied data. Choosing the early question followed inspection of the review experiment. The corrections cannot undo this selection. Probability of future profits is unknown. [Main uncertainty](reference/intervals.csv) · [Early uncertainty](reference/early_intervals.csv)

The study's interval estimates use summed daily simple returns divided by calendar years. The account files also give mean daily return times 252, close-to-close drawdown and a zero-cash-rate annualized Sharpe ratio. The omitted-year and half-period figures compound saved daily returns with original sizing and fits. They do not refit a hypothetical history.

## Risk control finding

An October 2008 order was sized with credit for opposing exposure from trades about to close. The exposure of the new positions alone exceeded the 2% estimated market sensitivity limit. Even setting aside half of the exposure budget left one breach in each early combined scenario.

The follow-up check in [guard.py](guard.py) keeps that buffer and requires every possible subset of intact pairs to fit the risk budget at current prices. For each risk measure, the largest subset sum is the sum of positive contributions, and the smallest is the sum of negative contributions. The sizing code uses the equivalent midpoint and radius. A second implementation rebuilt open positions and enumerated 4,796 subsets at accepted orders. The guard produced zero observed end-of-day breaches across 28 historical scenarios. The buffered combined review and early accounts with the guard still returned **−1.27% and −2.07% under stress**. This follow-up was developed after observing failures. The check cannot prevent future price jumps, partial fills, stock recalls or changes in true market sensitivity. [Buffer](reference/limits.csv) · [Subset guard](reference/guard.csv)

## Data and validation

There are 9,413 archived events, including training examples. The 4,545 evaluation signals include four size groups plus 233 and 105 signals in two MDY coverage windows. The primary combined group pairs ranks 101–500 with 501–900, and 901–1,300 with 1,301–1,700. The separate rank and cross comparisons share stocks with these groups. Do not add the portfolios. MDY windows are diagnostic only. The later review sample produced just one trade.

The annual training sample contains earlier rank signals with a complete 22-session maturity before a five-session embargo. The 2025 fit stays frozen in 2026. Modeling uses 252 trailing daily returns and the eligible-universe average log return. The risk check uses stock sensitivities relative to the respective group's eligible universe, a proxy for broad market exposure. [Folds](reference/folds.csv)

[Study 06](../lab/README.md) checked the historical archive against normalized records and quarterly panels. [Study 05](../midcap/payoff/README.md) describes the earlier signals and data sources, including the rehosted historical file and lagged MDY disclosures. Membership revisions, delisting payments, survivorship, loan availability, market impact and actual auction fills remain unverified. The return paths do not supply transaction-level liquidity. No independent forward track record has been accumulated.

## Run locally

From this folder use Python 3.12 and the supplied dependency versions.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python report.py
```

Open `runs/Entry-Study.html`. The report reads only aggregate references and requires no internet access. See [the journal guide](JOURNAL.md) for a synthetic example with a unique decision key and a later, separately supplied outcome.

### Private numerical replay

The complete download includes compact inputs and detailed results. Keep that package private. The source repository contains aggregate tables, calendar dates, coefficients, code and tests. The numerical rebuild runs from the root of the extracted archive.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python validate.py
```

The command verifies inputs, both account engines, forecast coefficients, daily returns, sensitivity checks and public summary tables. It independently scores each usable snapshot and verifies the corresponding equal-dollar label using only subsequent marks. `--skip-snapshots` omits that final stage for quicker iteration. All writes go to `runs/`. `source.py /path/to/midcap` is optional upstream assembly and requires the earlier private studies, cache panels and extended size-band archive. It is unnecessary for the downloaded replay.

## Decision before further development

Freeze the rules and collect genuinely later observations with quote timestamps, bid and ask, available short inventory, borrow fees and executable fills. Keep skipped and failed orders. Compare net performance with the frozen alternatives and report periods of missing data. The stricter exposure calculation is a useful control for future simulations. The evidence does not support allocating capital.

Historical research only. This is not financial advice.
