# Pairs trading with decisions at five and ten sessions

[Read the report (PDF)](../../reports/Payoff-Study.pdf) · [All studies](../../README.md) · [Interactive results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/)

This public directory includes the research code and summary tables. Full historical replays use separate private data snapshots. The archive instructions below apply to those copies. The [daily recorder](PAPER.md) can run with your own quotes and the [published model coefficients](output/models.json). The [monthly account balances](visual/balances.json) support the explorer without stock-level data.

[Plain-language findings](OVERVIEW.md) · [Main results](reference/summary.csv) · [Four-session follow-up](reference/short_summary.csv) · [Whole shares](reference/sizing.csv) · [Daily recorder](PAPER.md)

**Research only, December 25, 2026.** Over 2005–2024 the review model lost 2.12% after costs on 157 mid-cap trades. A separate four-session experiment gained 1.59% across two additional groups and lost 1.95% with delayed fills and higher costs. Both failed their evidence requirements. The calculations are historical simulations. There is no connection to a brokerage account.

## Open or reproduce the results

The private Payoff-Results archive includes the report, offline HTML viewer, methodology and output tables. The larger Payoff-Research archive adds the code, tests, frozen inputs, fitted models, example journal and detailed histories. Open `output/Pairs-Explorer.html` locally with JavaScript enabled or read `output/pdf/Payoff-Study.pdf`. The historical simulations run separately from the original replication.

Source control excludes private price extracts, journals and detailed results. For the offline numerical rebuild use the full Payoff-Research archive. From the extracted folder run the following with Python 3.12 and the pinned packages. The tested environment used Python 3.12.14 on Linux.

```sh
sha256sum -c MANIFEST.sha256
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python viewer.py
```

Installing packages requires a local cache or network access. The numerical commands run offline. Keep Python assertions enabled. The numerical script uses one thread per math library, verifies the input, plan and reference hashes, refits annual models, regenerates the accounts and sensitivity tests, and runs 49 checks. It compares 23 reference tables using relative tolerance 1e-7 and absolute tolerance 1e-10. It rebuilds 32 numerical files in `output/`. The report, example journal and verification logs are fixed artifacts. Run the manifest check before making changes or rerunning.

`python reproduce.py --check` reuses the delivered forecasts and main account runs, checks both sets of balances, repeats the four-session and sizing calculations, tests the recorder, and runs the same reference checks. It requires the delivered outputs. Both commands overwrite generated files. `python viewer.py` rebuilds the HTML from the results. For the included historical journal follow [the replay instructions](PAPER.md).

## What was decided and when

1. [Main plan](DESIGN.md) tests whether fitting net payoffs at entry and at two reviews improves timing in two portfolios. Earlier findings were already known. New decisions do not alter the original project.
2. [Diagnostics](CHECKS.md) describe attribution, opening prints and the gross move between the signal and the first fill. Only 14 of 28 approved mid-cap trades from 2015–2024 had matched opening prints on both sides. The matched subset gained $70.24 at the printed opens versus $29.86 at the closes with the same orders. Unmatched orders lost $20.50 at the closes. Missing prices and fill uncertainty prevent extrapolation.
3. [Short holding test](SHORT.md) freezes one four-session rule after inspecting the initial paths. The entry model remains unchanged. The two additional groups were formed for this test. The daily combination assumes no extra rebalancing costs.
4. [Stability tests](ROBUSTNESS.md) separate removing a training year from deleting returns during trading. They never select training omissions or test years for use in the model.
5. [Execution test](IMPLEMENTATION.md) adds a separate check on order sizes known at the signal close, share rounding, unequal exposures and an illustrative additional $1 per stock order. The two extra groups start with half of the capital each and keep separate balances.

These are local study records. File hashes detect modifications relative to the supplied copies. They do not independently timestamp the studies. Repeated use of market history and adaptive follow-ups limit how widely the findings can be applied.

## Forecasting and accounting

The ranking proxy uses previous quarter-end market values of eligible US common shares. The model forms up to 80 disjoint pairs using 252 sessions. It looks for the first move from inside two fitted standard deviations to between two and 3.5, with an estimated OU half-life of 2–60 sessions. At least 22 sessions separate signals on a pair. The final 22 sessions in each quarter are reserved for follow-up. The rank and fund lists approximate investable universes. They do not reconstruct an official index.

Three regularized regressions are fit each January over up to 15 earlier calendar years. Training uses primary and additional mid-cap examples. Each training label uses the policy that would have applied when that signal occurred. Only fully matured records before the fifth last session of the prior year are used. The last rank outcomes used by the models for 2025 and 2026 were December 23, 2024. No fund trades enter training. The other size groups share dates and in some cases securities with the historical training universe.

The entry score is estimated net return per combined dollar, including both legs. The day-five and day-ten scores are the estimated additional return from continuing compared with initiating an exit at that review. The normal account makes a decision at the close and fills at the next close. The halfway target and 50% widening stop take precedence over reviews. The 20-session limit also requires an additional close to fill. A day's movement up to the first fill can affect the target or stop, but earns no profit for a new position.

Standard portfolios use fractional positions with 5% of marked equity per pair at entry, split evenly between long and short. They permit at most 20 pairs and 100% gross exposure at entry. Costs and later movements can change exposure. Cash earns zero. Trades pay 10 basis points per stock each way and 2% annual borrowing on the short based on 252 sessions. Missing entries are skipped. A missing held leg gets a 30% adverse shock. Negative historical quotes represent midpoints. Delayed fills add one session on both entry and exit. Joint stress combines those delays with doubled rates.

Annual averages are 252 times the arithmetic daily mean including idle dates. Total returns compound every day. The statistical tests resample aligned circular blocks of four and eight calendar quarters in 30,000 draws each. Bonferroni-adjusted intervals cover ten main comparisons and a separate four follow-up comparisons. The summaries report the widest endpoints across block lengths. The scaled all-signal control matches exposure on average with hindsight. It cannot be deployed at that scale in advance.

## Reading the files

Paths are relative to `output/` unless stated otherwise. Rates and returns are decimals. CSV files ending in `.gz` are gzip compressed. Cumulative returns, annualized daily averages and per-trade rates are different quantities.

| Files | Meaning |
|---|---|
| `summary.csv`, `accounts.csv`, `years.csv` | Separate accounts for mid-cap ranks (`rank`), pairs spanning the next size boundary (`cross`), earlier ranks (`prior`), and two lagged MDY windows (`fund` and `recent`). The previous rule uses earlier approvals and time limits. Entry only means new approvals and earlier limits. Exit only means earlier approvals and new reviews. |
| `models.json`, `windows.csv`, `forecasts.csv.gz`, `predictions.csv` | Fitted models, training cutoffs and forecast calibration. The forecast file joins realized paths and outcomes for evaluation. Only `score0` is available at the signal. The review scores require later marks. A review deadline summarizes that path retrospectively. Never feed it to the entry model. |
| `trades.csv`, `ledger.csv.gz`, `daily.csv.gz`, `audit.csv`, `missing.csv` | Standard trades on $10,000, repeated order scenarios, daily rates and exposures, independent position reconciliation, and alternative missing-price shocks. The 44 main scenarios contain 8,063 repeated positions. |
| `intervals.csv`, `decisions.csv` | Positive values for `forecast_gain` indicate lower squared prediction error than predicting zero. The remaining measures are annualized averages or annualized differences. All ten adjusted ranges include zero. |
| `price_path.csv`, `exit_breakdown.csv`, `influence.csv`, `omit_period.csv`, `open_trades.csv`, `open_summary.csv` | Gross moves on complete histories, exit contributions, influential observations and indicative opening-price checks. Attribution holds the order dollars fixed. The separate account controls resize as balances change. |
| `short_summary.csv`, `short_accounts.csv`, `short_trades.csv`, `short_daily.csv.gz`, `short_intervals.csv` | Four sessions from fill to sale. A deadline of four schedules the normal sale for session five after the signal. The 28 repeated cases include 7,866 positions. Each separate trade file uses a $10,000 account per group. The combined portfolio averages the two daily returns. |
| `short_influence.csv`, `short_periods.csv`, `training_stability.csv`, `training_years.csv` | Best trade, date and year removal, trading cost ceilings, full and omitted periods, and 55 refits. Break-even charges are basis points per side with short borrow fixed at 2%. |
| `sizing.csv`, `sizing_orders.csv.gz` | The fixed starting split, two capital levels and five order cases. For a component, `capital` is the combined capital and `start` is its allocation. `original` uses fractional sizes at the fill with the same initial split. `tilt` is gross dollars due to unequal leg amounts. It adds to `paired` before fees, borrow and fixed commissions. `price_flags` counts discrepancies above 10% between the raw entry price and the signal close grown by total returns. |
| `paper_check.csv`, `audit/quarter_check.csv` at the package root for the second file | Six self-contained daily replays and a separate 320-quarter reconciliation from the full historical panels. Each quarter restarts with $10,000. The audit verifies 20,132 balances, 4,207 signals, 610 entries and exits, and the decisions at truncated mid-quarter cutoffs. Overlapping scenarios and dates do not add independent observations. |

## Data and verification boundaries

- The [original project](https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading/tree/be416c16e11f60ab2f89ee6cb16947e71df4acbc) and its earlier mid-cap research supply the original opportunities and comparison models. The [third-party historical archive](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24) supplies prices, returns and size ranks through 2024. Its source hash is `0aaf4f22aca6525ddf8500314b019dda65f4a21649a0b57b602dc244d2985ecc`. There is no separate delisting return. This rehost has not been verified against a licensed source.
- The MDY sample uses [SEC filings](https://www.sec.gov/edgar/search/) and [public historical data](https://finance.yahoo.com/quote/MDY/history/) through December 11, 2026. Stale disclosures, ticker changes, missing histories, surviving listings and corporate actions can bias tests. Daily prices cannot verify borrow, recalls, execution quality, intraday barriers, market impact, taxes, financing or capacity.
- The offline run begins with frozen signals, following paths, earlier model decisions, selected quotes and six sample panels. It checks the supplied archive audit against each quarter's daily account and trade count. A new extraction of every original price history requires earlier caches. Optional `src/prepare.py`, `src/extra.py`, `src/quotes.py` and `src/signal_prices.py` document the upstream inputs. `src/archive_check.py` uses those caches to recreate `output/quarter_check.csv` for comparison with the supplied audit. They are outside the standalone rebuild. Keep the extracts private and respect each provider's terms.

The recorder and viewer are aids to research. Successful software checks cannot establish future profits. This is not financial advice.
