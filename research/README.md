# OU pairs trading research

**Version 1.0** · [Final technical paper](reports/Research-Release.pdf) · [Release audit](release/README.md) · [2027 observation rules](fieldwork/FORWARD.md)

The historical screen failed. No capital is authorized. The existing scanner and the new forecasts are frozen for observation.

[20-year comparison](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#validation) · [Interactive explorer](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/) · [Latest findings](fieldwork/README.md) · [Original project](../README.md)

**No test established reliable profitability.** The five- and ten-session review model turned a simulated $10,000 into $9,788.28 from 2005 through 2024. A four-session follow-up on two additional groups ended at $10,158.70. Without 2008 its gain fell to 0.07%. When both orders took one more session and trading and borrowing costs doubled, that account ended at $9,804.94.

The follow-up [hedging and timing study](lab/README.md) kept the order dates fixed. The rolling hedge lost 0.96% on the original mid-cap pairs and earned 0.28% on pairs spanning two size groups. Both accounts lost money with slower fills and higher costs.

The [entry timing study](entry/README.md) found that waiting one session missed much of the earlier gain. The early forecast gained 0.82% over 20 years but lost 1.14% with slower trades and higher costs. Its four-session comparison lost 0.31% when 2008 was omitted.

The [40-year test across stock groups](transfer/README.md) found that the one-session rule lost money in both new groups in both periods. A four-session comparison earned 2.58% over 2005–2024. Removing 2008 from both training and trading changed the gain to a 1.32% loss. Excluding 2020 instead produced a 0.45% loss.

The [execution study](execution/README.md) found that the best three entry dates accounted for more than the entire 2005–2024 gain. Missing those dates and recalculating subsequent positions left a 0.76% loss. At fixed trade sizes, only two of 187,460 possible three-date omissions erased the gain. All 16 uncertainty intervals included zero.

The [four-session forecast study](horizon/README.md) trained the model for the actual holding period. The rank 2,100 and combined accounts gained 3.52% and 2.31% over 2005–2024, then lost 1.40% and 1.68% with delayed fills and doubled costs. The raw half-life formula predicted larger moves than occurred. Adjusting it using older data reduced error, with no clear advantage over predicting no change.

The [market conditions study](fieldwork/README.md) raised the rank 2,100 result to 6.52% over 20 years. The combined result slipped to 2.20%. Under stress the accounts returned +1.54% and −0.69%. Removing both 2008 and 2020 from fitting and trading left stress losses in both. A separate [cash comparison](fieldwork/reference/cash.csv) showed how little margin remained after interest costs.

## Research archive

Read the studies in order to see how each question arose. Returns are cumulative over the dates shown. The mid-cap tests revisit the same years and share market conditions. Their trades cannot be added together as independent evidence.

| Study and source | Main observation | Report |
|---|---|---|
| [1. Longer history](historical/README.md) | The original universe produced 56 trades over 38 years. Price gaps generally closed more slowly than the half-life predicted. | [PDF · 8 pages](reports/OU-Research-Validation.pdf) |
| [2. Mid-cap timing](midcap/README.md) | The 2005–2024 mid-cap account lost 4.72% on 292 trades. | [PDF · 8 pages](reports/Midcap-Validation.pdf) |
| [3. Trade selection](midcap/selection/OVERVIEW.md) | A profit filter lost 3.97% on 149 trades over those 20 years. | [PDF · 7 pages](reports/Midcap-Selection.pdf) |
| [4. Execution risk](midcap/selection/validation/OVERVIEW.md) | Forecasting whether the target would come before the stop lost 1.90% on 294 trades. | [PDF · 7 pages](reports/Pairs-Validation.pdf) |
| [5. Reviews and order sizes](midcap/payoff/OVERVIEW.md) | The five- and ten-session review model lost 2.12% on 157 trades. The four-session experiment gained 1.59% on 290 trades and lost 1.95% under stress. | [PDF · 6 pages](reports/Payoff-Study.pdf) |
| [6. Hedging and timing](lab/README.md) | The timing model beat historical frequencies. Its improvement over the earlier predictor was inconclusive. | [Account results](lab/reference/accounts.csv) |
| [7. Entry timing and exposure](entry/README.md) | Allowing for expiring positions improved exposure control. Neither timing model showed reliable profits. | [Local forecast journal](entry/JOURNAL.md) |
| [8. Stock groups and crisis years](transfer/README.md) | Four-session gains weakened on later signals and reversed under stress. | [Year-by-year exclusions](transfer/reference/influence.csv) |
| [9. Missed trades and execution costs](execution/README.md) | Trades involving a stock below $10 earned more than the whole account. The outcome depended on execution timing. | [Missed-entry scenarios](execution/reference/scenarios.csv) |
| [10. Forecast horizon and recovery](horizon/README.md) | The four-session forecast had higher base gains, more exposure and losses under stress. The new IJR sample produced only two original-window trades. | [Account results](horizon/reference/accounts.csv) |
| [11. Point-in-time data checks](fieldwork/README.md#11--did-we-have-the-right-stocks-and-prices) | Both legs matched on 14,380 signals. Some payouts, quotes and short availability remain unknown. | [Mark coverage](fieldwork/reference/marks.csv) |
| [12. Market conditions](fieldwork/README.md#12--did-the-model-predict-convergence-better) | All 28 adjusted ranges included zero. | [Uncertainty](fieldwork/reference/intervals.csv) |
| [13. Execution and capacity](fieldwork/README.md#13--what-happens-at-real-world-trading-costs) | Estimated spreads and impact turned an 11-trade IJR gain into a loss. | [Account results](fieldwork/reference/execution.csv) |

## Forward paper journal

The [integrated paper workflow](fieldwork/OPERATIONS.md) for phases 14–16 records the original scanner, observer and new model together. It checks independent lot arithmetic, detects missing sessions and saves daily receipts. The [forward review conditions](fieldwork/FORWARD.md) do not permit capital deployment. A full prospective trial, verified data sources and independent review are still outstanding.

The [2027 scanner](forward/README.md) checks all 800 stocks around rank 2,100 from supplied point-in-time data. It separates historical replays from new observations, records rejections and missing stock-loan or quote data, and tracks hypothetical outcomes. In a replay of all 252 sessions of 2024 it recovered 55 signals, including three positive forecasts. It now checks quotes at entry and exit, displayed quantities and daily borrowing evidence for a separate whole-share simulation. No forward record or broker connection exists.

The [forecast observer](horizon/MONITOR.md) separately tracks price changes and four-session profit forecasts for every approved and rejected signal. A day-by-day replay matched all 55 observations from 2024.

## Check the results

The public checkout contains analysis code, protocols, tests, fitted coefficients, aggregate tables and the monthly account balances used by the explorer. The reports and charts work without private inputs. See the [main comparisons](midcap/payoff/reference/summary.csv), [four-session results](midcap/payoff/reference/short_summary.csv), [sizing tests](midcap/payoff/reference/sizing.csv) and [quarterly reconciliation](midcap/payoff/audit/quarter_check.csv).

The website tests use Node 24. From the repository root, run the following to check the data and build the site.

```sh
cd site
npm ci
npm test
npm run check
npm run build
```

The [paper recorder](midcap/payoff/PAPER.md) uses [published coefficients](midcap/payoff/output/models.json) and supplied closing prices. It has no order interface. To build a standalone HTML explorer with Python 3.12, run these commands from the repository root.

```sh
cd research/midcap/payoff
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python viewer.py
```

Open `output/Pairs-Explorer.html`. In a source-only checkout this reads the [published balance snapshot](midcap/payoff/visual/balances.json). In a research environment with the detailed output files it recalculates balances from daily returns.

## Data boundary

The original [replication](../README.md#quick-start) still runs on the project's cached data. The additional studies used separate historical price panels, membership snapshots and audit inputs. The full research archives referenced in the study notes include private data for reproduction. Those archives, raw provider extracts, stock-level quote histories, detailed order logs and personal paper journals are outside this public checkout. The individual research folders describe the original data sources, expected input schemas and limitations. A public chart check verifies consistency with the saved tables. It cannot independently validate vendor data or the execution assumptions.

These are historical simulations. No live trades were placed. This is not financial advice.
