# Study 06 · Hedging and convergence timing

**Research decision — keep the current trading rules unchanged.** A rolling hedge reduced the loss in the main 2005–2024 simulation. It made a small profit in the cross-band simulation. Both lost money at higher costs and slower fills. The gains relative to equal dollars came from exposure to shared stock movements. We have no evidence that the new hedge captures more profit from convergence.

## What we measured

The original model looks for two stocks that usually move together, buys the laggard and sells the leader short. This study asks two separate questions. Does changing the dollars on each side reduce risk and improve returns? Can we predict whether the gap will shrink halfway before it widens halfway? The timing model has no say in the orders in this study.

| Portfolio | Signals | Trades | Equal dollars | Fixed regression | Fixed Kalman | Rolling Kalman | Rolling under stress |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mid-cap | 1,023 | 157 | −2.12% | −0.49% | −0.85% | −0.96% | −3.29% |
| Cross-band | 1,011 | 163 | −0.66% | −0.31% | +0.23% | +0.28% | −1.73% |

These are compounded **20-year totals** on separate $10,000 accounts. The first group pairs stocks ranked 501–900 by market value as of the prior quarter end. Each cross-band pair has one member in that group and one ranked 901–1,300. Groups share time and stocks. The average rolling gross exposure in each group was about 1.35% of account value. Idle cash earned zero.

### Why the improvement needs caution

| Rolling hedge | Relative returns | Shared movement | Trading and borrow costs | Net |
|---|---:|---:|---:|---:|
| Mid-cap | −$24.14 | +$112.15 | −$184.05 | −$96.04 |
| Cross-band | +$143.60 | +$75.84 | −$191.46 | +$27.98 |

Each day's gross gain is the sum of the average position size times the difference in leg returns, and the difference in position sizes times the average leg return. The first component was −$18.36 and +$162.36 with equal starting dollars. Both deteriorated under the rolling hedge. The second component reflects exposure to shared moves, which can include market or sector risk. It is an accounting identity and does not estimate factor-adjusted alpha. This decomposition was added after the initial runs.

### How well did timing work?

Scores average the three-outcome Brier loss at 5, 10 and 20 sessions. Lower is better.

| Group | Scorable signals | Training frequencies | Previous model | New model |
|---|---:|---:|---:|---:|
| Mid-cap | 1,023 | 0.5700 | 0.5491 | 0.5458 |
| Cross-band | 1,009 | 0.5502 | 0.5285 | 0.5251 |

The new model beat training frequencies in both samples at both block lengths. Its advantage over the earlier direct model was inconclusive. None of the other five endpoints cleared the joint criterion. In mid-caps the new model predicted a stop by session 10 about 20.0% of the time versus 22.9% observed. A forecast starts at signal close, so an early hit can occur before the account can earn anything. We retain first hits known before a missing mark. This adds one mid-cap observation compared with the original direct study. Two cross-band outcomes are unknown by session 20. One cross-band signal lacks a usable hedge observation. No matched trade required a missing-price or midpoint fill.

See [the design](PLAN.md), [yearly folds](reference/folds.csv), [diagnostics by regime](reference/metrics.csv), [calibration](reference/calibration.csv), [accounts](reference/accounts.csv), [annual returns](reference/years.csv) and [adjusted intervals](reference/intervals.csv). The design hash is a local change check. The years had already been used for development. This is retrospective evidence.

## Reproduce the public checks

From this directory, use Python 3.12. The report and tests run without the private market data.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python report.py
```

Open `runs/Hedge-Study.html`. The report reads public reference tables. Tests cover event ordering, censoring, embargoes, gradient accuracy, forecast independence, lagged fills, shared exposure, capacity accounting, fees, circular blocks, table reconciliation and error handling.

### Replay a historical forecast

`python snapshot.py signal.csv` accepts an already-selected signal from 2005–2024. Supply exactly 252 exchange sessions through the signal close in ascending order. The columns are `date,long_return,short_return,market_log_return`. Use decimal total returns, with the laggard first. The last column is the daily average log return across the quarter's eligible stocks, using zero for an unavailable observation as in the prior feature generator. Use the combined universe for cross-band signals. The caller supplies a valid exchange calendar and previously selected pair. This tool does not select stocks or authorize trades. It checks date order, weekdays, year, direction, deviation and half-life. It returns the two slopes, diagnostic flags and probabilities of recovery, stop and neither. The coefficients are fitted separately for each year using only earlier data. Future years require a new training and review process.

### Replay the private archive

The private bundle contains the frozen inputs, example, detailed outputs and source. It omits the original vendor archive. Keep the data extracts private.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py --verify
python snapshot.py runs/example.csv
```

The rebuild verifies file hashes and the signal calendar, reconstructs the seven timing inputs from trailing histories, fits 20 yearly folds and compares the original rank predictions against the previous study. It scores all 2,034 test signals again using isolated trailing snapshots. It checks six result tables and the model coefficients. Outputs include daily books, trades, signal scores, parameters and a software manifest under `runs/`. The files under `reference/` remain unchanged.

The execution comparison reuses the previous payoff study's order schedule. The simulator enters at up to 5% of marked equity, with a 20-position limit and 100% gross entry capacity. It marks both legs, charges stock loan on prior short value and pays costs on every dollar traded. The stress schedule adds a session of delay on both orders and doubles both charges. Rebalances use the same delay. The split is applied to marked gross at fill, a fractional-dollar execution assumption. Check the simulated fills against actual broker data before any practical use. The equal-dollar control must match the previous daily returns, exposure, sizes and net dollars. A separate cash and units ledger uses an information-form filter and verifies all 16 accounts day by day, including every trade's attribution. Both engines share marks and order dates.

### Upstream checks and limits

The [third-party archive](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24) contains 95,844,006 rows from 1968–2024. The audit compared seven normalized fields to 57 yearly files, then rebuilt 460 quarterly memberships and their price and return panels. [Panel diagnostics](reference/panels.csv) identify missing values, midpoint flags and large moves. `prepare.py` checked 6,902 oriented histories and following paths from the earlier studies. These checks establish internal consistency. The rehost has no separate delisting return and lacks independent confirmation from a licensed provider. Historical revisions, stock loan availability, recalls, impact, auction execution and financing remain limitations.

The optional upstream commands require the original research workspace with `raw/history.zip`, `cache`, `selection/work` and the earlier private payoff and direct model artifacts beside their source code. The compact archive starts after this step.

```sh
python audit.py /path/to/midcap runs/panels.csv
python prepare.py /path/to/midcap/cache
```

## Next decision

Test whether a forecast made at the first tradable close predicts **remaining** after-cost returns while constraining net dollars and market exposure. Lock the rule and comparisons in advance. Reserve later unseen data for confirmation, and evaluate borrow availability and real fill quality in paper trading. Do not promote this hedge on the present evidence.

Historical simulations only. This is not financial advice.
