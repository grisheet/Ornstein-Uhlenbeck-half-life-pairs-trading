# Mid-cap trade selection and convergence forecasts

[Read the report (PDF)](../../reports/Midcap-Selection.pdf) · [All studies](../../README.md) · [Interactive results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/)

This public directory includes the research code and summary tables. Full historical replays use separate private data snapshots. The archive instructions below apply to those copies.

**Research only, 24 December 2026.** The new profit filter lost 3.97% after charges over 2005–2024. A different model for the speed of convergence improved the probability score slightly, with no clear statistical advantage. Read the [plain-language findings](OVERVIEW.md) first. The [main results](reference/performance.csv), [eight comparisons](reference/decisions.csv), [timing scores](reference/touch_forecasts.csv) and [combined cost and delay test](reference/stability.csv) come with the source.

The private Midcap-Selection.zip contains the seven-page report in `selection/results/Midcap-Selection.pdf`, normalized inputs, fitted parameters, individual trades and the earlier files needed for an offline rebuild. The results-only archive contains the PDF, ordinary CSV tables and study notes. The local project keeps private inputs and detailed results out of version control. A public checkout contains the fitted parameters and summary tables. Full simulations require the frozen inputs. Use the full archive separately to repeat the calculations.

## Reproduce the numbers

From the extracted Midcap-Selection folder, leave the sibling folders in place. The following commands were tested on Linux with Python 3.12.14. The setup needs access to the pinned packages. The subsequent numerical run works offline.

```sh
cd selection
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

- Run `python reproduce.py --check` for the faster audit of saved results. Both modes check input hashes, rebuild the daily balances independently for the main accounts, run 33 tests and compare 28 reference tables. Leave Python assertions enabled.
- The full run also rebuilds model fits, trade outcomes, portfolios, uncertainty estimates, opening-price checks, the earlier comparison, alternative timing scores and the retrospective recorder example. It rewrites generated tables under `results/`. The included PDF and delivery log are fixed. The study can take several minutes. Use a fresh extraction to retain the delivered copy.
- From the package root, `sha256sum -c MANIFEST.sha256` verifies the delivered files before a rerun. Changes in numeric libraries or floating-point order can change bytes. Reference comparisons allow a relative tolerance of 0.0000001 and absolute tolerance of 0.0000000001. Hashes cannot establish when a plan was written.
- The input boundary is the frozen event panel with separate subsequent paths, earlier records, opening-price ratios and the earlier fitted timing models. The 1985–2004 timing models are refitted within this package. Scripts for upstream extraction document how to form the event panels. They need the original stock archive, cached histories and earlier research environment. Raw vendor files and the historical downloads are outside the portable rebuild.

## Study design

[DESIGN.md](DESIGN.md) specifies the main profit forecast and the separate trend screen. The original OU study and prior historical results were known. These were local research plans. None was externally preregistered. Multiple follow-ups use the same history. Positive follow-ups cannot replace the planned decision window.

Each quarter, eligible US common stocks are ranked by size at the prior close. The main group consists of ranks 501–900. At most 80 pairs are selected without a common stock within a group. Formation uses the preceding 252 sessions. A qualifying spread first moves from inside two fitted standard deviations to between 2 and 3.5. Its fitted half-life must be 2–60 sessions. Repeated signals require 22 sessions of separation. The last 22 sessions are reserved for follow-up. The timing model sets the first of 5, 10 or 20 sessions where the cumulative chance of a halfway recovery reaches 40%, defaulting to 20.

The new filter uses a logistic regression for win probability and two regularized linear fits for positive and negative net payoff magnitudes. It approves a signal when expected net return is positive. Inputs include the original 17 features, the previous timing estimates, cost relative to risk and information on peers, trends, shocks and market conditions. The expanded historical training pool permits up to four pair appearances per stock. Extra training pairs do not enter the tested portfolios. Annual fits use up to 15 prior years of completed outcomes with an additional five-session gap. No observation from a later year sets a forecast for an earlier year.

A simulated trade buys one stock and shorts the other in equal dollar amounts at the next close. A halfway recovery, a widening to 150% of the initial gap or the deadline signals an exit at the following close. Each position uses at most 5% of account value in combined exposure, with 20 pairs and a 100% gross limit at entry. Price changes can move exposure above the initial limit. The account uses fractional units, with no interest on cash. Fees are 0.10% on each leg at entry and exit. Borrowing costs 2% a year on the short. Double costs are 0.20% and 4%. A missing entry is skipped. A missing open leg incurs a 30% adverse movement, also checked at 0% and 100%.

The main 2015–2024 tests resample 30,000 sets of consecutive dates at each of 63, 126 and 252 sessions, with circular wraparound. Trades sharing signal dates stay together. Intervals include idle days and are adjusted for eight comparisons. The displayed range takes the lowest and highest of the adjusted endpoints. The method describes the realized prediction sequence and does not repeat the whole research process or account for every prior attempt.

| Follow-up | What stays fixed |
|---|---|
| [Opening prices](OPEN_AUDIT.md) and [transfer](TRANSFER.md) | Same dollar orders, dates and directions. Compare next-close execution with the printed opening prices. Verify coverage and the influence of individual trades. |
| [Calendar](CALENDAR.md) | After the first mid-cap approval each quarter, take strictly later OU opportunities in each size group. Exclude all first-day signals. Apply the mid-cap trigger across groups. |
| [Earlier history](HISTORY.md) | Examine 1985–2004 as a separate account. Training starts earlier with 1970 data for timing and 1980 for profits. Refit year by year. Reconcile overlapping predictions and prices. |
| [Stability](STABILITY.md) | Keep the calendar signal. Remove the best year or trade and test slower fills with higher costs together. |
| [Halfway recovery](TOUCH.md) | Compare a random walk with changing volatility and Student t jumps against the existing forecasts. Use identical entry approvals for the separate deadline test. |

## Read the output

The [summary](OVERVIEW.md) lists key files. The following details identify each sample and unit.

- `group` values `first`, `decision` and `full` denote 2005–2014, 2015–2024 and 2005–2024 in the mid-cap group. `rank` denotes the same size group before a window is selected. `large`, `lower` and `small` are ranks 101–500, 901–1300 and 1301–1700. The two historical windows have separate event identifiers and training histories. `fund` and `recent` use lagged MDY reports from April 2020 through 2024 and January 2025 through December 11, 2026.
- `ou` identifies the original spread entry. `shock` identifies the separate five-day pullback test. `new` is the proposed filter for that entry type, `old` the previous return forecast and `all` every signal with the same deadline. `gross` removes explicit charges, `double` doubles both fees and borrowing and `late` delays each fill one more day. `joint` changes both at once in the calendar follow-up.
- `orders.csv.gz` contains overlapping scenarios and periods. Its 134,422 ledger rows are accounting checks, not unique trades. `reconciliation.csv` reports errors for 90 accounts. The eight calendar accounts also have a second session-by-session check. `trades_on_10000.csv` and `calendar_orders.csv` use $10,000 per account. Other new portfolio records use starting equity of 1. Net readings per gross trade value differ from returns on the whole account. Numeric security IDs are historical identifiers.
- `annual_avg` is the mean daily account return times 252. `cagr` is the compounded annual growth rate. `total` covers the whole period. Other than capital values and counts, returns and rates are decimals. The matched random comparison is a per-trade diagnostic. It does not replay capital limits or give an independent test of market timing.
- The timing files use `student` for the new simulation, `normal` for the 65,536-path random walk, `walk` for the older 4,096-path benchmark, `repeat` for the second seed and `learned` for the prior fitted probabilities. `touch_events.csv.gz` includes outcomes for evaluation. `history_scored.csv.gz` also includes later prices summarized as labels. Never use the entire output table as predictors.

## Record a paired forecast without orders

Run `python paper_compare.py --demo` to print an end-to-end historical example. To exercise the actual CSV interface, run the following commands inside `selection` once. The commands refuse to overwrite an example folder or saved record.

```sh
python paper_compare.py --example example
python paper_compare.py --input example --as-of 2026-11-20 --out journal
python paper_compare.py --snapshot journal/2026-11-20.json --quotes example/outcomes.csv --out scores
```

The ESNT/MTG example uses a retrospective signal. The old filter passed. The new model estimated a 43.05% win probability and a 58.87% break-even probability. It declined. The hypothetical pair lost 1.74% of gross trade value after charges. This observation is outside all portfolio totals.

For a new quarter, use stable symbols, dates in YYYY-MM-DD format and a frozen universe. Keep the original data independently timestamped. The historical example ends its schedule at the last observation needed for that signal. A new trial needs the complete scheduled quarter.

| Input | Contents |
|---|---|
| `members.csv` | One row per security with columns `symbol,known_date`. Use at least 100 symbols with the same date, known by the close before the quarter. Record missing constituents and coverage separately. |
| `sessions.csv` | One column `date` with the published trading calendar of the full quarter, including scheduled future sessions. |
| `adjusted.csv` | First column `date`, then a column per member of total-return adjusted prices, with at least 253 sessions before the quarter and every session through the signal close. |
| `last.csv` | Same grid with as-traded closing prices. Leave missing and zero-volume marks blank. |
| `outcomes.csv` | Later review only. Columns `date,symbol,adj,last,volume` for each signaled leg on the signal day and the next 22 sessions. Supply an explicit row with blank values for unavailable marks. Use consistent adjustments. |

Run `python paper_compare.py --input quarter --as-of YYYY-MM-DD --out journal` after final prices for each eligible close. Keep empty dates and declines. The final 22 sessions are for follow-up only. Use the file's actual date in place of the placeholder. Register each file with an independent timestamp before the next trading session. The recorder freezes the 2026 models trained with size histories ending in 2024. It records the earlier decision in `passes_filter`, the new decision in `comparison.passes` and two additional forecasts under `timing_check`. They do not change the original deadline.

After 22 sessions, run `python paper_compare.py --snapshot journal/YYYY-MM-DD.json --quotes outcomes.csv --out scores`. Each record includes hypothetical results for accepted and declined signals. Do not add them to estimate a portfolio return. A real assessment also needs a daily position ledger, stock availability, borrow quotes, transaction prices and capacity checks. File hashes and local timestamps support auditing but cannot authenticate the source or prove when a decision was made. The tool trusts the supplied calendar, security mapping and price adjustments. It cannot place orders and does not schedule future runs.

## Review the smaller-company rule over a full quarter

This separate tool tests whether a prior approval in ranks 501–900 helps identify a favorable time for ranks 901–1300. Its only role is to measure the original exploratory rule on new observations. The main portfolio and its eight tests do not use this rule.

```sh
python quarter_review.py --demo
```

The example replays the already counted second quarter of 2020 from frozen historical signals and paths. There were 63 sessions, 28 smaller-company opportunities and 27 later trades. The first eligible day was after the April 1 trigger. The simulated $10,000 account gained 1.50% at standard costs. Taking all 28 signals gained 1.66%. Delaying fills and doubling charges together reduced the calendar result to 0.28%. The example tests the accounting and has no additional evidentiary weight.

For new observations create two separate input directories, `paired/rank` and `paired/lower`. In each provide the four signal files in the format above. Each stock list must contain 400 stable IDs, with no ID in both lists. Rank eligible US common stocks by market value as of the last close before the quarter. Use ranks 501–900 in `rank` and 901–1300 in `lower`. In the historical data, the screen uses share codes 10 and 11, exchange codes 1–3, positive shares outstanding and nonzero absolute closing prices. Equal capitalizations are ordered by increasing numeric ID. Supply consistent identifiers and verify corporate actions, ranks, data rights and calendars independently. The program validates list size and overlap but does not obtain or audit market capitalizations. Use the same published schedule in both directories.

Every eligible evening after final prices, supply price grids ending on that date and run the recording command with the actual date. Begin at the first session of the quarter. Keep all quiet days. Record both lists until 22 sessions remain. The final 22 scheduled days allow follow-up only. Never reuse a journal directory across quarters. Keep the journal outside version control and independently timestamp each new record before the next session.

```sh
python quarter_review.py --record paired --as-of YYYY-MM-DD --journal journal/paired
```

The first approval in the mid-cap list activates the rule starting with the next session. Whether that hypothetical trade filled or won makes no difference. Thereafter every qualifying lower-group signal is eligible until the quarter ends. The file records both groups, the trigger, current eligibility, input and model hashes, and a link to the preceding file. Membership, engine and calendar changes or skipped sessions invalidate a single continuous journal. File hashes help detect edits within a chain. No local file proves a decision was recorded on time. Keep the final hash in a separate trusted record.

After the last scheduled close, provide one `outcomes.csv` for all smaller-group signals, including declines and opportunities on the trigger day. Use one unique row per date and symbol across the entire file. The file needs the signal close plus the next 22 sessions for each security. Raw signal-day closes must agree with the record. Explicitly mark an unavailable quote with empty numeric fields. Include the header even in a quarter with no opportunities. Keep the outcome file and report outside the journal directory.

```sh
python quarter_review.py --review --journal journal/paired --quotes outcomes.csv --out scores/quarter.json
```

The report values each quarter from a fresh $10,000. It gives daily returns, combined exposure, standard-cost trades, unfilled or capacity-limited orders and results under higher costs, delayed fills, both stresses, and a comparison taking every opportunity. All holdings close within a quarter. To combine complete quarters compound the returns in chronological order. Do not add per-trade percentages. A missing exchange date, corporate action or actual trading restriction needs an independent audit. The recorder does not monitor real market prices, verify available borrow, authenticate timestamps or send orders.

## Data and limits

The study uses a [third-party daily stock archive](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24), [public SEC reports for MDY](https://data.sec.gov/submissions/CIK0000936958.json), [daily quote histories](https://query1.finance.yahoo.com/v8/finance/chart/MDY) and the [original project](https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading/tree/be416c16e11f60ab2f89ee6cb16947e71df4acbc). The source ZIP for the stock archive had SHA-256 `0aaf4f22aca6525ddf8500314b019dda65f4a21649a0b57b602dc244d2985ecc`. The independent history is a public rehost and has no separate delisting-return field. Historical ranks approximate size. Official index membership uses additional criteria. MDY reports rely on security matches and incomplete recent coverage. Opening-price coverage is biased toward surviving symbols. Actual spreads, failed locates, recalls, taxes, financing, market impact and stale or revised prices could materially change the results. Provider rights must be checked before any redistribution or commercial use. Keep private extracts out of public repositories.

Historical simulation for education and research. Not financial advice.
