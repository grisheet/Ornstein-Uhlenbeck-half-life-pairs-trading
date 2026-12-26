# Study 08 · Do the gains travel?

**Keep the strategy in research.** The one-session trading rule lost money in both new stock groups in both periods. A four-session alternative made money in one group, but two different years could each reverse the result when excluded from training and trading. The follow-up on later signals lost money with slower fills and higher costs.

All percentages below are **total returns over 20 years**, after simulated charges. Each account starts at $100,000 with no interest on idle cash. These historical accounts share dates, data and market shocks. Do not add their returns or count them as independent trials.

## What changed

The [initial plan](PLAN.md) held the previous study's signal-close forecast and stricter order limits fixed. The model uses the history of a pair of stocks to predict whether buying the laggard and shorting the leader will pay for its costs over the next holding session. It only approves positive forecasts. The model makes a separate decision for each signal, then checks whether the account can take the trade.

We rebuilt 800 quarterly panels from the historical stock cache. Each quarter starts with 3,300 US common stocks ranked by market value at the preceding quarter end. Membership can change. The first two rows below introduce new size groups. The third crosses a boundary between two previously studied groups. The last combines pairs crossing ranks 500 and 1,300 within separate pools of 800 stocks.

| One-session account | 1985–2004 | Trades | 2005–2024 | Trades | 2005–2024 under stress |
|---|---:|---:|---:|---:|---:|
| Largest 100 | −0.24% | 148 | −0.12% | 18 | −0.01% |
| 2,501–2,900 vs 2,901–3,300 | −0.11% | 10 | −0.44% | 35 | +0.22% |
| 1,701–2,100 vs 2,101–2,500 | +0.59% | 44 | −1.45% | 124 | −1.07% |
| Prior combined account with stricter limits | +0.20% | 347 | +0.17% | 91 | −2.07% |

The combined account reproduced the earlier guarded result, including the trade count. The previous headline gain of 0.82% used looser controls. In this simulation, removing 2008 orders left the combined account within a dollar of break-even. Removing 2008 training examples as well changed 24 other approvals or rejections and took the result to −0.28%.

[One-session results](reference/accounts.csv) · [Forecast quality](reference/quality.csv) · [2008 and 2007–2009 exclusions](reference/crisis.csv) · [Annual returns](reference/years.csv)

## How much came from crisis years?

The strongest four-session comparison crossed rank 2,100. It used the same one-session forecast for selection. This holding period was a secondary comparison. The 2005–2024 base account finished at **$102,575.49** with 112 trades. Trading a session later at twice the cost gave +1.52%. Higher fees and borrowing at normal timing gave −0.08%. One missing held price required an assumed loss. Changing the penalty from zero to 100% moved the total from +3.25% to +0.70%.

The [annual sensitivity check](reference/influence.csv) came after those results. It excludes each year from 1990 to 2024 in turn and reruns the 2005–2024 account. Only 2008 and 2020 turned it negative when removed from both training and trading. Each changed result is a diagnostic, with no change to the trading rule.

| Year omitted | Exclude training examples only | Skip trades only | Do both |
|---|---:|---:|---:|
| 2008 | +0.05% | +1.08% | −1.32% |
| 2020 | +1.07% | +1.04% | −0.45% |

Removing 2008 from training changed 34 decisions, dropped 15 filled trades and added 13. Simply deleting the original 2008 returns leaves +0.88%. Skipping those orders and recalculating later whole-share positions gives +1.08%. The difference shows how account size affects future trades. A wider 2007–2009 exclusion gave +0.53%. All exclusions refer to signals in those years. Later price histories, rankings and past returns can still reflect the crisis.

## Signals closer to quarter end

The [follow-up plan](LATE.md) checked whether the four-session result transferred to opportunities excluded by the earlier calendar rule. Extending the signal detector reproduced all 6,140 original signals and identified 1,864 additional ones across the four groups. These later signals had 6–21 sessions left in the quarter. Earlier signals still imposed a 22-session cooldown. Each window runs as a separate account. The dates of positions can overlap.

| Across rank 2,100, four sessions | Base | Later fills and double costs | Trades |
|---|---:|---:|---:|
| 1985–2004, original window | +1.56% | +0.08% | 43 |
| 1985–2004, later signals | −0.42% | −0.05% | 13 |
| 2005–2024, original window | +2.58% | +1.52% | 112 |
| 2005–2024, later signals | +1.08% | −0.55% | 41 |

The 41 later trades came from 389 signals. Dropping the best day's return, March 19, 2020, left −0.27%. Removing all five positions touching that date, including their gains and losses on other days, left +0.69% at the original trade sizes. These answer different questions. Neither establishes a durable profit.

[Four-session accounts](reference/calendar_accounts.csv) · [Annual returns](reference/calendar_years.csv) · [Concentration and missing prices](reference/calendar_dependence.csv) · [Complete trades and share counts](reference/robustness.csv)

## How the tests work

- **Calendar and data.** The 6,376 archived training observations come from the earlier rank 501–900 study. Each annual fit uses at most the prior 15 years of that group, with 22 sessions for outcomes to mature and a five-session embargo. The first account waited until 1989 for 250 observations. From 2005 the program checks the fitted parameters against the saved Study 07B models and uses those saved parameters for the baseline. The 2,173 modern combined events and their six subsequent marks also match the earlier archive. [Coverage](reference/coverage.csv) · [Training dates](reference/folds.csv)
- **Positions.** At the signal close the engine uses 252 trailing sessions, selects whole shares and reserves exposure for pending orders. It allows up to 10 intact pairs, 5% gross per pair and 50% overall. A volatility estimate limits daily risk per pair to 0.1% of equity. Each possible subset must fit the pre-trade net dollar and beta limits of 0.5% and 1%. Beta uses the eligible group as a market proxy. Actual prices can move after sizing. For example, under stress the modern four-session rank 2,100 account exceeded the 1% net monitoring limit on two dates. The tables report net, beta and gross drift.
- **Fills.** Enter at the following close and exit one or four sessions after entry. Base charges are 10 basis points per dollar bought or sold and 2% annual borrowing. Joint stress delays entry and exit one more session and doubles both charges. The higher-fee case uses 25 basis points, 10% borrowing and $1 per leg per order. A missing entry cancels both legs. A missing held leg assumes a 30% adverse move and closes the pair. Actual borrow availability, auction fills, corporate actions and liquidity remain unverified. No cash yield or taxes are included.
- **Other diagnostics.** Drawing 5,000 random availability scenarios removes each fill date with 20% probability, holding the other trades fixed. The all-signal comparison matches average gross exposure using hindsight. Checking equal-dollar ties changed only one of 2,145 accepted order instances across the repeated simulations. The largest difference was $0.62. [Initial sensitivity](reference/sensitivity.csv) · [Calendar sensitivity](reference/calendar_sensitivity.csv)
- **Uncertainty.** Paired circular blocks of four and eight quarters preserve some clustering. Each length uses 30,000 draws. The first family adjusts for 32 comparisons across new groups, periods, metrics and lengths. The later family adjusts for 12 comparisons for rank 2,100. Both use 95% family coverage by Bonferroni within each plan. The tests use summed daily simple returns divided by 20, distinct from the compounded account totals. Forecast error is measured per signal. Thin samples below 30 trades are descriptive. Undefined comparisons invalidate their interval. No test met the positive lower-bound and sample-size rules. The plans were hashed locally. These are retrospective results with overlapping historical data, selection across studies and no external preregistration. [First intervals](reference/intervals.csv) · [Follow-up intervals](reference/calendar_intervals.csv)

## Reproduce the analysis

Use Python 3.12 in this directory. Keep the sibling folders in place. The tests and dashboard require only the aggregate results and code.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python dashboard.py
```

Open `runs/Transfer-Study.html` in a browser. It works offline. Choose the 2005–2024 four-session rank 2,100 comparison or its later signals to explore the annual exclusions.

The private replay bundle includes anonymized event extracts and detailed simulated orders. From its `transfer` directory, with the dependencies installed, run the following.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
```

The replay checks plan and input hashes, reconstructs annual forecasts, runs chronological accounts and compares all 15 aggregate tables with the saved results. It writes to `runs/`. The initial and calendar comparisons also use the earlier accounting engine, except for the higher-fee scenario, which checks fees and borrowing from the individual trades. The private data contain `events.csv.gz` and `late.csv.gz` with dates, anonymized IDs, predictors and risk estimates. Row-aligned `marks.npz` and `late.npz` hold long and short returns followed by long and short prices from the signal through six further sessions. IDs are local to each extract. Keep private inputs and logs out of version control.

Optional upstream assembly uses `python assemble.py /path/to/midcap` followed by `python calendar_source.py /path/to/midcap`. It also requires the prior annual cache, quarterly rank panels and Study 05 private inputs under `midcap/payoff/inputs`. Those upstream files are separate. Replaying the event extracts cannot independently confirm the vendor's raw data.

**Next decision.** Preserve these results. Compare prospectively recorded opportunities with timestamped bid and ask quotes, actual short availability and borrowing terms, including missed orders, before any consideration of capital. Further tuning on these same years would weaken the evidence.

Historical research only. No live orders. This is not financial advice.
