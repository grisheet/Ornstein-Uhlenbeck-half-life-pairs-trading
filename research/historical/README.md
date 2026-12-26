# OU Research · Historical validation and revision

[Read the report (PDF)](../reports/OU-Research-Validation.pdf) · [All studies](../README.md) · [Interactive results](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/)

This public directory includes the research code and summary tables. Full historical replays use separate private data snapshots. The archive instructions below apply to those copies.

**Decision — keep the model in research.** The original universe produced 56 trades across 38 years, earning 2.45% in total after costs. Enlarging the list of stocks produced a positive simulation. The half-life formula consistently overestimated how quickly price gaps would shrink. Changing the trading rules did not fix the losses on the original pairs.

Start with [the illustrated report](../reports/OU-Research-Validation.pdf), then [the three same-date comparisons](improvement/final_comparison.csv). For the development rules and ranking, see [the follow-up plan](improvement/PLAN.md), [all five candidates](improvement/development.csv) and [the recorded choice](improvement/choice.json).

## Final comparison

These are separate accounts for 1 March 2022 through 11 December 2026. All returns in the table are cumulative after the stated costs. There is no interest on trading cash.

| Test group | Original | Revised | Original with only the extra size reduction removed |
|---|---:|---:|---:|
| Original pairs | −3.82% on 4 trades | −0.15% on 9 | −4.69% on 4 |
| US large caps | +0.98% on 300 | −3.09% on 359 | +1.02% on 300 |
| US mid caps | +15.46% on 160 | +1.62% on 271 | +17.36% on 160 |

The mid-cap test used a separate set of company names. The original rules earned 13.23% there with doubled costs and 12.93% when separately omitting the most profitable pair. The 95% interval for the annualized mean at standard costs extends from −0.19% to +6.38%. Results depend on the period. The same rules in the preceding cycle gained 1.46% at standard costs and lost 0.86% at double costs.

The last column keeps the same signal rules, stops, volatility targeting and exposure limits. All entry and exit dates matched. The difference in annualized average returns between the first and last columns has a 95% interval spanning zero in each group. At the original model's predicted half-life, an average 92.8% of the gap remained in 158 usable mid-cap trades. Across the longer large-cap history, 92.2% remained in 1,173 usable forecasts. About 50% was expected.

A buy-and-hold account in the short-term US Treasury bill ETF BIL earned 20.53% for the same full period after one purchase and sale. Cash collateral, short-sale rebates and financing depend on the broker. Interest on eligible trading cash could change this comparison. BIL and the S&P 500 ETF SPY are alternatives with different risks. They are included for context. None of the benchmarking results informed selection.

## What was tested

1. [The original model](https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading/tree/be416c16e11f60ab2f89ee6cb16947e71df4acbc) was replayed from its published data. The four trades and both original account histories matched. The original fixed benchmark changes the time limit and stop as well as size.
2. [The validation plan](PROTOCOL.md) was specified after those four trades were known. For each cycle, the strategy selected pairs using the preceding 1,802 trading sessions and traded the following 1,202 sessions. Test dates do not repeat within a schedule. Training periods can overlap earlier trading periods. Seven additional original cycles ended before the published test. Some dates had also been part of the published training data. The separate annual schedule and shifted start dates repeat parts of that history.
3. The main screen keeps Engle–Granger p-values below 0.05 and fitted half-lives from 2 to 60 sessions. Each hedge stays fixed until the next selection. Trailing 252-day signals fill at the next close. Entry and exit charges are 0.05% per leg per side. Annual short borrowing is 0.50% of short value, accrued over 252 trading days. Open positions close with costs at the window boundary. Proceeds are reinvested. The main study stays in cash if no pair qualifies. Using the repository's exploratory fallback separately raised the original return to 3.70% total over 57 trades.
4. [The forecast test](FORECAST-CHECK.md) was specified after inspecting the three smaller groups and before running the large-cap panel. It freezes the signal-day mean and hedge and measures the signed fraction of the original gap remaining after the rounded half-life. Crossing the original mean produces a negative fraction. We follow the spread after exits when the forecast date is still in the period. Eighteen large-cap trades lacked a complete horizon within the window. Including the 16 with enough subsequent data across a boundary changed the average to 92.6%.
5. The follow-up ranked five variations on March 1992 through February 2015 using risk-adjusted returns at doubled costs and minimum trade counts. The winner, named `neutral`, required consistent return correlation, used equal dollar amounts on each side, limited each ticker to one pair and reconsidered pairs each March. Entries still use a rolling half-life. The March 2015 through February 2022 check and the final period were excluded from ranking. Performance on the original rules was already known. Mid-cap companies were separate from the development lists. All groups share some market history. The dates are historical and no independent prospective trial has taken place.

## Reading the files

CSV return fields use decimals, so 0.1546 means 15.46%. Fields ending in `_pct` express whole percentage points. `total_return` compounds daily changes. `cagr` is compounded annual growth with 252 sessions per year. `annual_mean` is the daily arithmetic mean multiplied by 252. `max_drawdown` is the largest decline from a prior account peak. A pair return uses that trade's gross notional. Trade returns cannot be summed to obtain the portfolio return. In the detailed ledgers, each cycle starts at equity 1 for accounting, then daily account returns are linked by compounding.

| Location | Contents |
|---|---|
| `output/original_extension.csv` | All 56 original trades summarized, including the familiar four. The fallback is a separate row. |
| `output/performance.csv`, `windows.csv`, `annual_returns.csv` | Returns by panel, rule and schedule. The main rows use schedule `frozen` and variant `model`. The `original` panel here ends before the published four. |
| `output/trades.csv`, `all_baseline_trades.csv` | The first has 1,701 baseline records across four distinct panels. The second also includes the four labeled `published`. They share dates and market shocks. They are not one portfolio or 1,705 independent trials. |
| `output/diagnostics.csv`, `forecast_paths.csv`, `audit.csv` | Forecast coverage, errors, common-horizon paths, pair counts and input checks. |
| `output/intervals.csv`, `stock_precision.csv` | Block estimates and extra simulations for the borderline large-cap result. |
| `output/stock_checks.csv`, `*_offsets.csv`, `*_subperiods.csv` | Costs, removing influential pairs, excluding overlapping tickers, changing the selection calendar and splitting the history. |
| `output/factors.csv` | Exploratory daily three-factor regression with 63-lag robust errors. The zero-yield account is treated as a trading overlay. The factor file ends 29 trading sessions before the listed price cutoff. |
| `improvement/final_comparison.csv`, `final_daily.csv`, `final_sizing_ranges.csv` | Final comparisons, daily portfolio and benchmark returns and paired sizing intervals. The same 1,202 dates appear once per group. |
| `improvement/final_benchmarks.csv` | A separate check versus the French risk-free series and gross SPY over the 1,173 shared dates to 30 October. The full-period after-charge BIL and SPY returns are in `final_comparison.csv`. |
| `improvement/*_evaluation.csv`, `*_ranges.csv`, `*_execution.csv` | Later tests of the chosen revision, a yearly version of the original screen, paired intervals and break-even estimates with borrowing fixed. |
| `improvement/revised_trades.csv` | 1,415 records from the chosen revision across three groups over the check and final dates. These overlap the earlier experiments. |
| `improvement/midcaps_final/frozen_control.csv`, `frozen_selection.csv`, `frozen_forecasts.csv` | The separate 160-trade original-rules mid-cap control, selected pairs and forecast checks. |
| `improvement/midcaps_frozen_sensitivity.csv`, `midcaps_influence.csv`, `missing_check.csv` | Earlier period, doubled charges, exclusions and handling one missing quote. |

We resampled blocks of consecutive dates 50,000 times, keeping simultaneous trades and comparison accounts together. The main block length is 252 sessions with 63 and 1,202 as sensitivity checks. The `lo95` and `hi95` fields give ordinary 95% percentile intervals. The `family8` bounds adjust for two primary questions across four groups. The `family2` bounds cover two secondary stock forecast diagnostics. One million additional draws per block length checked the large-cap profit bounds. The adjusted lower bound crossed zero with the shorter blocks. The stated stability criterion therefore failed. Resampling cannot resolve changes in market conditions, missing delisted names or hindsight in the lists.

## Inputs and limitations

The frozen inputs were assembled on 23 December 2026 US Eastern time. They are supplied for private replication. Source rights and terms remain with the providers.

- The published simulation uses the repository's original adjusted closes. The extended panels use [Yahoo Finance](https://finance.yahoo.com/) daily adjusted USD closes from the chart endpoint. `src/download.py`, `src/ingest.py` and `src/midcap.py` document retrieval and cleaning. The main calendar uses ^GSPC from 2 January 1980 through 11 December 2026. The mid-cap file starts in January 2007. `inputs/BIL.csv` contains the 1,202 shared closes for [BIL](https://finance.yahoo.com/quote/BIL/history/). Fund costs use a 0.05% fee on each side. The first close buys units with the fee included in the initial capital, and the last close sells them.
- The [S&P 500 snapshot](https://github.com/datasets/s-and-p-500-companies/blob/main/data/constituents.csv) is saved as `constituents.csv`, source blob `9abd6ad4761b28bc53ddb74fa8963546f17f0ee1`. One ticker per issuer, within sub-industry pairs and the formation-date addition check leave different eligible lists over time. The 463 stock price columns include later listings. The main schedule actually screened 372 different symbols and traded 242 unique pairs. Extension panels exclude the 18 original pairs in either orientation. Some individual stocks recur.
- The [S&P MidCap 400 table](https://en.wikipedia.org/wiki/List_of_S%26P_400_companies) supplied the 357 remaining symbols in `improvement/midcaps.csv` after excluding overlapping names and groups lacking a peer. Historical membership was unavailable. Both stock panels favor current survivors and use today's classifications. Delisted companies are missing. Adjusted prices can be revised. These limitations may materially bias results.
- The main active windows have no missing quotes. A CBSH close on 30 November 2026 was missing in the revision. One prior close was carried forward. No position in that ticker was open on that date. Blocking a later entry with an incomplete lookback reduced the revised mid-cap gain to 1.20%. The original mid-cap control used complete prices.
- The [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) supplied [49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip) and [daily factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip). We compounded value-weighted daily returns of 48 named industries from 1956 through 30 October 2026, excluding Other. These research baskets change constituents and cannot be traded directly. The ETF and industry group lists are in `src/universe.py`.
- Borrowing availability, execution at the next closing price, fractional quantities and constant charges are assumptions. Taxes, market impact beyond the assumed charges, collateral terms and real-world liquidity constraints remain unmeasured. The published baseline can select negative hedge ratios, which may give two positions in the same direction. Positive-only hedge checks are included.

## Run the full archive

The smaller results archive contains the report, plans and readable tables. The reproducible archive also includes source, tests, frozen inputs, selection history, daily series and detailed ledgers. Use a fresh extracted copy for a rebuild. Python 3.12 was used. The analysis needs no network after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default verifies input hashes, replays the published baseline, runs the 30 tests and reconciles the included numerical results. Running without Python optimization keeps the checks enabled. Optional commands rebuild files in place.

```sh
python reproduce.py --revision
python reproduce.py --full
python reproduce.py --full --reference
```

The first command repeats the development ranking and later tests, verifying the choice against its recorded scores. The second regenerates the main numerical tables and the revision. The last also recomputes the direct statsmodels checks of all 5,293 frozen-window screen decisions, which takes additional time. There were zero decision mismatches in the saved run. The PDF is a prepared report. The scripts regenerate the numbers and leave that PDF unchanged. `model/` contains the original engine and saved examples. Source-download utilities are separate from reproduction. No raw response cache or fresh web requests are needed.

Historical simulation for education. Not financial advice.
