# OU Research | Mid-cap convergence study

[Read the report (PDF)](../reports/Midcap-Validation.pdf) · [All studies](../README.md) · [Interactive results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/)

This public directory includes the research code and summary tables. Full historical replays use separate private data snapshots. The archive instructions below apply to those copies.

**Decision as of 24 December 2026 — research only.** A forecast can correctly say how often two stocks move closer while failing to say which trades will pay. The updated timing model improved on the original OU assumption. It did not establish an advantage over a simple random walk. The proposed trading rule lost 4.72% after costs in the main 20-year simulation. No funds were deployed.

The [paper evaluation guide](FORWARD.md) explains how to record new predictions and check them later. The [primary results table](reference/performance.csv) and [decision tests](reference/decisions.csv) are available with the source.

**Private research bundle.** The supplied Midcap-Research.zip includes the [eight-page report](../reports/Midcap-Validation.pdf), all research tables and the frozen inputs for offline replication. The source directory in the project excludes the raw provider histories from version control. When using a source-only checkout, extract the bundle separately and run from that copy, or copy its inputs, cache, output and model directories here first. Do not publish the vendor extracts. Python is only required to repeat the study or use the recorder.

## What the research found

These figures show separate accounts, each with zero interest on idle cash. Each return covers the entire period. The fund checks use the latest eligible public disclosures for the SPDR S&P MidCap 400 ETF Trust (MDY). They do not track the ETF itself.

| Stock sample | Dates | Signals | Trades | Standard costs | Double costs |
|---|---|---:|---:|---:|---:|
| Size ranks 501–900, primary | Jan 2005 – Dec 2024 | 1,023 | 292 | −4.72% | −8.05% |
| Same ranks, early check | Jan 1995 – Dec 2004 | 387 | 222 | +2.08% | −0.65% |
| Lagged MDY holdings | Apr 2020 – Dec 2024 | 233 | 52 | −1.61% | −2.21% |
| Lagged MDY holdings, available histories | Jan 2025 – 11 Dec 2026 | 105 | 17 | +0.68% | +0.48% |

The samples share market periods, stocks or training history. Keep the accounts separate. Among the 17 recent trades, removing the largest winner left a gain of 0.15%. There is no independently recorded live sample.

- **Timing.** Out of 1,022 fully observed primary events, 258 reached halfway by the tenth close. That is 25.2%, compared with 23.9% predicted by the new method and 50.9% under an OU simulation. Probability error across the three deadlines fell by 31.6% compared with OU. The random walk had a slightly lower error than the new model. Whether that small difference was real remains unresolved.
- **Persistence.** On the tenth close, the average signed distance was 101.2% of its initial value. A gap can narrow, trigger an exit signal and widen again before a fill. The OU conditional mean and the chance of a first touch describe different outcomes.
- **Trade selection.** The 292 approved trades had a mean predicted return of +0.50% on gross trade value. Their mean realized return was −0.33%. The 731 skipped signals would have averaged −0.31% with the same forecast-based deadlines and charges. The model traded less and failed to separate winners from losers. These are per-trade averages. The account used up to 5% gross on each trade and earned zero on idle cash.
- **Sizing and execution.** The strategy lost 1.26% even with all explicit charges removed. Keeping the same entries and setting every time limit to 10 days produced −4.73%, versus −4.72% with the new timing. Taking all qualifying signals with a fixed limit lost 14.34% and committed more capital. Matching average exposure after the fact reduced that comparison loss to 5.85%. The last comparison is descriptive and cannot be used to size a trade in advance.
- **Earlier result.** All 160 known trades and daily balances from March 2022 through 11 December 2026 were reconciled. The historical gain was 15.46% at the earlier charge rates, or 12.43% when repricing those same fixed dollar positions at the new rates. Of the original gain, 4.89 percentage points came from 38 positions with both stocks on the same side of the market. The original screen used current survivors, industry labels, fitted hedge ratios, different risk limits and other entry and exit rules. The 20-year study tests a newly specified strategy. It does not directly estimate the historical return of that old strategy on past index constituents.
- **Exploratory check.** After the main result was known, removing five common price patterns from signals narrowed the main loss to 1.84% but lost 3.91% in ranks 901–1,300. Both failed the stated stress standard. No profitable subset replaced the primary result.

## Repeat the results

Use a fresh extraction, because the research scripts write new results into the output directory. Tested on Linux with Python 3.12.14 and the exact package versions in requirements.txt. The shell commands below run from the directory containing this file.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows use the virtual environment's Python executable. For a rebuild from the long archive, use Linux or WSL with curl. Run the scripts with assertions enabled. Set up the dependencies once. The default check and the refit then work offline.

| Command | Work performed |
|---|---|
| `python reproduce.py` | Check plan and input hashes, independently account for trades and daily balances, run 31 test cases and compare 10 archived tables. |
| `python reproduce.py --refit` | Also reconstruct trade outcomes from the frozen paths, train annual models, predict, simulate all main scenarios and redo inference, replay, attribution and the short extension. The separate factor experiment uses its saved results here. |
| `python reproduce.py --full` | Also build historical security and fund panels, select pairs, create event paths, run the separate factor experiment and check signal values directly against the repository estimator. Requires the exact 1.12 GB source archive, network access if absent and about 5 GB of free disk space. |
| `python src/paper.py --demo` | Print one retrospective signal recorded from data through its signal close. Follow FORWARD.md to score it with later data. |

The long rebuild streams a 5.26 GB CSV out of the ZIP. It checks the file name, size and SHA-256, and reuses cached annual binaries on later runs. For a local source, place the correct ZIP at `raw/history.zip`. A vendor update or blocked download may prevent the optional rebuild. A different archive is a separate study. The annual panels and factor signals are rebuilt from scratch during the full run. The 29 filings, recent provider series and prior positions use the supplied frozen extracts in every mode. The PDF is a fixed report and is not regenerated by the numerical runner.

To check every original file before a rerun on Linux, use `sha256sum -c MANIFEST.sha256`. The manifest is for the delivered copy. Regenerated outputs can differ in byte encoding even if the numerical checks pass. The hashes help detect changes and do not independently prove the creation dates or authenticate third-party data.

## Methods and interpretation

[PROTOCOL.md](PROTOCOL.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md) record the primary rules before the new results. [FACTOR.md](FACTOR.md) is a separate follow-up written after the main result. These are local records. The research was retrospective and prior studies were known. Matching exposures, inspecting influential trades and evaluating profit forecast errors are diagnostic follow-ups. No new threshold was fitted to the losing periods.

Every quarter, the size test ranks eligible US common shares by price times shares outstanding at the preceding close. It forms at most 80 pairs with no shared security in a quarter. It looks for stable prior co-movement across both halves of a year. A signal uses a trailing 252-session fit of the log spread, the first move from inside two standard deviations to between 2 and 3.5, and a fitted half-life of 2–60 sessions. A 22-session wait separates repeat signals. There are no new signals in the final 22 sessions of a window.

Up to 15 preceding years of fully matured size-panel observations train the models each January. A five-session gap separates training outcomes from testing. The last size histories end in 2024. The predictors include current deviation, recent changes, joint movement, relative risk and instability. Regularized logistic regression estimates the chance of touching half the signal-day gap by 5, 10 and 20 closes. The code enforces increasing cumulative probabilities. Ridge regression estimates the day-10 remaining gap and net returns at each deadline. The first horizon reaching a 40% chance determines the time limit, with a 20-day default. The return estimate must be positive.

Entry is at the next close. The original gap and reference level stay fixed. A move to half the original gap, a widening to 150% or the time limit triggers liquidation at the following close. Positions use equally sized long and short legs, fixed adjusted units, at most 20 pairs and at most 100% total gross when opening a position. Price moves can change exposure. A trade at the target can still lose money.

Standard costs are 0.10% of each leg on entry and exit plus 2% per year on the short, accrued over 252 trading sessions. Earlier rates were 0.05% and 0.5%. Double rates are 0.20% and 4%. A delayed scenario allows two sessions per fill. A missing entry is skipped. An unobserved open leg is closed with a 30% adverse shock, also checked at 0% and 100%. This affected no primary candidate exit. The early and fund samples each have one such exit. The simulation assumes fractional units and stock availability. It lacks contemporaneous bids, asks, recalls, market impact, financing, taxes and capacity estimates.

The study compares mean squared probability errors across the three deadlines, then separately assesses squared errors of the day-10 signed gap. A smaller error is better. OU and driftless controls use matching starting distances and daily innovation scales with 4,096 simulated paths. A separate 16,384-path run checks sensitivity. The profit test uses daily account returns including flat dates. It samples blocks of 63, 252 and 504 consecutive sessions with circular wraparound, 30,000 draws each, resampling signals by date. The estimates describe the realized forecast sequence and do not repeat the full research and selection process in each resample. Bonferroni intervals cover seven prespecified primary claims. All three lower bounds must be positive. Only the two forecasts compared with OU cleared that standard. The combined adjusted range for the annual arithmetic mean return ran from −0.722% to +0.256%. The loss is observed. The sign of the long-run expected return is uncertain.

## File guide

All paths in this table start in `output/`. Decimal returns use 0.01 for 1%. A suffix of `_pct` means percentage points. The three-letter field `eid` links an event to its outcome and forecast within a given experiment. Factor events have separate IDs. Numeric security IDs are strings, and early IDs must not be treated as current ticker labels.

| Files | Contents |
|---|---|
| `performance.csv`, `years.csv`, `subperiods.csv`, `daily.csv` | Account and calendar returns. Daily values are simple returns, excluding the exposure column. CAGR compounds at 252 sessions a year. Annual mean is 252 times the daily average. Drawdown measures the drop from a running high. |
| `candidate_trades.csv`, `all_trades.csv.gz`, `ledger_checks.csv` | Candidate positions, repeated control scenarios and the independent per-leg accounting check. A starting account equals 1. Multiply the dollar fields and notional by 10,000 for the report. Per-gross returns refer to both legs combined. |
| `predictions.csv`, `horizons.csv`, `forecast_quality.csv`, `calibration.csv`, `forecast_curve.csv`, `mc_check.csv` | Forecasts and observed outcomes, average risks, probability error, ranking quality, distance and simulation checks. The prediction table contains outcomes for scoring. Never pass the whole table as features. |
| `fits.csv`, `fitted_models.json`, `signals.csv.gz`, `labels.csv.gz` | Training cutoff dates, parameters, starting information and future outcomes kept separately. The model reads only the explicit feature list in src/signals.py. |
| `intervals.csv`, `decisions.csv`, `matched.csv`, `trade_estimates.csv`, `trade_estimate_ranges.csv` | Adjusted primary tests, ordinary 95% ranges, same-entry and exposure comparisons and exploratory profit-estimate checks. Only the seven primary tests are adjusted for multiple comparisons. |
| `attribution.csv`, `by_exit.csv`, `influence.csv`, `recent_funds.csv` | Gross profit and charges, closure types, removal checks and context from buy-and-hold funds with different risks. |
| `prior_*.csv` | Fixed-dollar replays of the same 160 known trades with and without new deadlines or selection, including same-direction contributions. No freed capital was reinvested. |
| `factor_*`, `lower_coverage.csv` | Separate exploratory comparison of signals with five principal components removed. Transactions use actual two-stock returns. |
| `archive_audit.csv`, `quarter_coverage.csv`, `security_map.csv`, `cross_source.csv`, `source_checks.csv`, `pairs.csv.gz` | Source quality, matches, historical coverage, pair selection and OU reconciliation. |
| `extension.csv`, `paper_demo.json`, `settled_demo.json` | Three November signals with follow-up through 23 December 2026, kept separate from all totals. The demo follows one of those signals. |
| `full_rebuild.log` | Successful full numerical run including the independent checks. |

The rule `candidate` is the primary strategy. `fixed` takes every qualifying signal with a 10-day deadline. `timing` takes all signals with estimated deadlines. `filter10` chooses using the 10-day net estimate and exits on that horizon. It can select different trades from the same-entry comparison in matched.csv. `gross`, `lower`, `double`, `late`, `zero_gap` and `full_gap` change charges, delays or terminal losses. `fixed_double` reprices the all-signal fixed-deadline control.

## Sources and remaining risks

- [Original GitHub project](https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading/tree/be416c16e11f60ab2f89ee6cb16947e71df4acbc). The numerical check uses model/ou.py. Frozen prior positions, prices and account returns came from the earlier mid-cap validation. The earlier 42-pair portfolio is replayed from those records.
- [Third-party historical daily stock archive](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24). The version in inputs/source_hash.txt holds 95,844,006 daily rows from 1968 to 2024. The study uses security ID, date, share and exchange codes, price, return and shares outstanding. Negative quotes are treated as midpoint marks. There is no separate delisting return, unique company identifier or guarantee of historical revision dates. Security ranks approximate mid caps. They cannot reconstruct official historical index eligibility. This public rehost has not been independently verified against a licensed database.
- [SEC N-PORT filings for MDY](https://data.sec.gov/submissions/CIK0000936958.json). The file inputs/holdings.csv includes 11,615 equity records from 29 quarterly reports covering September 2019 through September 2026, with the filing times and document links. Consecutive reports link securities by CUSIP where available. Two price matches identified 7,348 of 7,351 consecutive holdings rows among 7,608 rows used for fund formation through 2024, averaging 96.4% weight coverage. Prices alone cannot guarantee identity. Subsequent ticker checks covered 92.0% of weight on average, leaving a risk of biased results from missing listings.
- [Public daily market histories](https://query1.finance.yahoo.com/v8/finance/chart/MDY). Adjusted closes drive returns. A separate closing-price series reverses later stock splits for matching. The 2020–24 comparison found 24 daily discrepancies over one percentage point across 376,186 overlapping observations. Revisions and corporate actions can affect results. For the December supplement, a shorter query filled a missing ESNT close after overlapping observations were checked. Source scripts document intake. Raw vendor responses are not included.
- `inputs/` contains normalized research extracts. `cache/future.npz` contains subsequent paths used only for outcomes and `cache/recent-202610.npz` supports the final partial quarter. `reference/` contains comparison tables. The original multi-gigabyte stock archive is excluded. Keep third-party data private and confirm rights with each provider before redistribution or commercial use.

These are simulated results for research and education. Not financial advice.
