# Pairs research · Data quality, market conditions and trading costs

**Decision — keep the original paper rules and commit no capital.** The new model estimated profits more accurately in one of two primary groups. The better account earned about 0.32% a year at base costs. Trading a day later, paying higher fees, missing crisis years or earning less interest can consume the gain. No new, independent trading record exists.

## What the account actually earned

These are **cumulative simulated returns** on separate $100,000 accounts from January 2005 through December 2024. Idle cash earns zero in this table. The groups share market conditions. Combining their returns would double-count the same period.

| Four-day trade | Across rank 2,100 | Combined groups |
|---|---:|---:|
| Earlier [Study 10](../horizon/README.md) forecast | +3.52% | +2.31% |
| New model at base costs | +6.52% | +2.20% |
| Completed base trades | 296 | 179 |
| Annualized compound return | +0.32% | +0.11% |
| Average gross exposure | 0.93% | 0.59% |
| Largest daily peak-to-trough decline | −1.55% | −1.21% |
| Double costs only | +3.24% | +1.71% |
| One session later only | +3.91% | +0.56% |
| Delay and double costs | +1.54% | −0.69% |
| Higher fees, tickets and borrowing | +0.56% | +0.13% |
| Refit without 2008 and 2020, skip both years | +2.44% | +0.65% |
| Same exclusion with delay and double costs | −1.86% | −1.60% |

The first account pairs companies ranked 1,701–2,100 against 2,101–2,500 by market value. The second pools two earlier groups crossing ranks 500 and 1,300. Each holds for four sessions. The standard window requires at least 22 trading sessions left in the quarter. See the separate late-window results in [regime accounts](reference/regime_accounts.csv).

## 11 · Did we have the right stocks and prices?

We checked both legs on the signal date and six following sessions for 6,376 training signals and 8,004 evaluation signals. Exact agreement with the stored history verifies the mapping. It cannot establish that the vendor recorded every payout.

- The 800 evaluation panels contain 528,000 stock-quarter memberships before filters. Of 405,499 usable records, 5,775 lost visible price coverage before the quarter ended. The training totals in [coverage](reference/coverage.csv) include only quarters producing signals.
- Of 96,048 post-signal evaluation leg-days, 95,999 had regular marks, 24 were indicated midpoints, 24 followed the last archived price on six legs and one was a temporary gap. Separately, 259 discrepancies above 1% between prices and total returns flag possible distributions or other corporate actions. Loss of coverage alone does not identify a failure or establish a terminal payoff.
- [Missing-mark scenarios](reference/missing.csv) reprice the earlier four-day model. Its rank 2,100 stress account returned −1.40% with a 30% adverse assumption, −1.64% with a flat mark and −1.82% with a 100% shock. Whole-share resizing changes later trades. A short can lose more than 100%.
- No primary fills for the new model had a gap. The [training check](reference/training_gaps.csv) found one missing entry and five interrupted paths. Replacing the five adverse shocks with flat marks changed 41 screen decisions and moved the combined stressed result from −0.69% to −2.08%. Dropping all six moved it to −2.03%. The severe training assumption left signs unchanged after clipping extreme responses. This check was added after the initial results.
- [Eight public SEC reports](reference/filings.csv) covered 4,032 matched holdings out of 4,836 reported records in the IJR exercise. Across those repeated matches, 1,707 had some shares on loan. The fund reported lending on 30 of 151 eventual short selections. Each report was public before its test quarter. A fund's past lending cannot confirm availability or a borrow fee on a later order.

## 12 · Did the model predict convergence better?

The new model adds sudden market volatility and breakdowns in the relationship between stocks. It predicts net profit and spread movement separately. Each annual fit uses up to 15 earlier years of eligible rank 501–900 data, excludes immature outcomes with a five-session cutoff, and requires 250 training signals. Weights are proportional to the inverse square root of the number of observations on the same date. Inputs are standardized, clipped at five standard deviations and fitted with a fixed ridge penalty. The 2025 fit remains frozen through 2027. The earliest scored historical year is 1989.

For 2005–2024 the new model lowered mean squared payoff error by 0.00000828 on 1,319 rank 2,100 signals and increased it by 0.00000075 on 2,173 combined signals. Its movement estimates beat the three simple comparisons on average in those two groups. They lost to all three on the 118 recent standard-window IJR signals.

**All 28 adjusted intervals included zero.** The [protocol](PLAN.md) specifies seven endpoints, two groups and two block lengths. Each uses 50,000 paired draws of consecutive calendar quarters, retaining idle periods. All 80 quarters were included and no draw was undefined. The [intervals](reference/intervals.csv) are simultaneous within this family. They do not cover earlier trials, dataset selection or later diagnostics. The annual endpoints sum daily returns over 20 years and divide by 20. The table above compounds daily returns.

## 13 · What happens at real-world trading costs?

The [70 execution simulations](reference/execution.csv) share capital within each account and reconcile fills, fees, borrowing and daily equity. Base trades open at the next close with a 0.10% charge on each dollar traded and 2% annual short borrowing. Stress adds one session to entry and exit and doubles both charges. The high-fee case uses 0.25%, 10% annual borrowing and $1 per leg per order with original timing. Exposure limits apply when sizing. Prices can drift afterward.

The [year exclusions](reference/influence.csv) separately remove trades, training examples, or both, once for each year and once for both crises. These are exploratory robustness checks. Omitting only 2008's return, with later decisions unchanged, leaves −0.47% under stress at rank 2,100. Omitting 2008's signals in both training and trading yields −1.13%. Remaining price histories and feature windows are unchanged. The stress account also loses 0.28% if the three best entry dates are removed at fixed dollar sizes.

**IJR, January 2025 to December 23, 2026.** Only 11 standard-window trades passed sizing. Base charges left $221 on $100,000. The [capacity overlay](reference/capacity.csv) starts with $334 before charges. Estimated crossing costs of $589, impact of $18 and borrowing of $8 leave a $281 loss. At $10 million about 59% of requested dollars fit. At $100 million about 14% fit. This separate small-cap sample has incomplete coverage.

The overlay uses up to 20 preceding sessions, a high-low spread estimate, 1% of trailing daily dollar volume per leg at signal prices and a square-root impact approximation. Pairs scale together in whole shares. Unused capacity stays idle. Actual depth, slippage, auction timing, company actions and loan rates can differ. These estimates cannot certify a capacity limit.

## Additional cash and risk check

Cash earned **36.61%** over the same 5,033 days using the archived [Kenneth French daily risk-free series](reference/factors_sources.csv). Crediting that rate to the portion outside the previous close's gross holdings gives +45.19% at rank 2,100 and +39.43% combined, before any rate shortfall. Under stress the figures become +38.40% and +35.50%. A shortfall of just 6.56 basis points a year erases the first stressed account's advantage over cash. The second already trails cash.

This [supplemental diagnostic](CASH.md) holds trading weights fixed. The [cash comparison](reference/cash.csv) uses a hypothetical credit. Actual collateral and deposit terms are unknown. We also adjusted for market, size, value, profitability, investment, momentum and short-term reversal. All eight [adjusted ranges](reference/attribution.csv) included zero. A separate statsmodels HAC calculation reproduced all coefficients and intercept standard errors within 1e−12. The extra checks are outside the primary 28.

## 14–16 · Paper capture, validation and operations

See [the operating guide](OPERATIONS.md) and [forward rules](FORWARD.md). The scanner still decides approvals. The new forecasts are recorded alongside them.

An alternate least-squares implementation [reproduced both forecasts](reference/refits.csv) on 7,484 eligible historical and 151 IJR signals, with no sign differences. The [2024 rehearsal](reference/replay.csv) recovered all 55 signals across all 252 closes and matched predictions and outcomes to within 1e−10. It had **zero observed round trips** and 275 missing quote observations. A six-session synthetic example checks the cash arithmetic with complete evidence. Neither supplies independent prospective validation.

**Outstanding work depends on external evidence.** Resolve terminal payouts and issuer changes against a licensed source, verify sector and corporate-action histories, obtain dated two-sided prices, displayed size and daily stock-loan records, run the entire forward period, then obtain an independent model and operational review. The public inputs cannot demonstrate real fills, quantify recall losses, or establish investable returns. No broker, credentials or scheduled collection are active.

## Run and verify

Use Python 3.12 in this directory with the adjacent research modules in place. The public checkout and results package support the following commands without any stock files.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c RELEASE.sha256
python -W error -m pytest -q
python brief.py --verify
python desk.py demo
```

Open `runs/Fieldwork-Study.html` locally. The report uses only aggregate data. The release checksum list detects local changes. An independently retained copy is needed to detect simultaneous changes to the files and their hashes.

The separate private replay copy adds coded inputs. Keep these files private. Run the following to reproduce the analysis and compare each table against `reference/`.

```sh
python quality.py --verify
python regimes.py --verify
python capacity.py --verify
python crises.py --verify
python training_gaps.py --verify
python refit.py --verify
python cash.py --verify
```

The optional upstream steps require the original data caches. In a separate working copy, `python lineage.py /path/to/midcap` requires the annual history archive, quarterly cache and earlier Study 05 inputs. `python disclosures.py /path/to/fund-cache` needs the [Study 10](../horizon/README.md) SEC and daily price cache. `python rehearsal.py /path/to/midcap --verify` also requires the original annual stock data for 2022–2024. The packages exclude those raw files and the private identifier crosswalk. Never use the crosswalk or final-coverage flags as decision inputs.

Research only. This is not financial advice.
