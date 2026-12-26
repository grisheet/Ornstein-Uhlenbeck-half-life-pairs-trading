# Study 09 · What if a trade falls through?

**The strategy remains unproven.** The most promising four-session comparison in Study 08 gained 2.58% over 20 years, equivalent to about 0.13% compounded a year. The three best entry dates earned more than the entire gain. The result also relied on trades involving low-priced stocks. Missing three ordinary dates was usually much less consequential.

The [design](PLAN.md) covers a retrospective sensitivity test of the pair group spanning market-value ranks 1,701–2,100 and 2,101–2,500. The earlier results and biggest trades were already known. All accounts below start with $100,000, earn zero interest on cash and use the existing one-session approval forecast with the four-session holding period. Each window runs separately. Their returns overlap and cannot be combined.

## What missed trades cost

The 2005–2024 original window had 112 completed trades across 105 entry dates. Profit is allocated to the date each trade opened, including its entire holding period. These dates differ from the best single calendar days for the account. All percentages below are cumulative.

| Omitted entries | Keep other trade dollars fixed | Recalculate later positions |
|---|---:|---:|
| None | +2.58% | +2.58% |
| Best entry date | +1.49% | +0.82% |
| Best three dates | −0.12% | −0.76% |
| Best five dates | −1.42% | −1.63% |
| Short stock below $10 | +1.41% | +0.58% |
| Either stock below $10 | −0.46% | −0.06% |
| September 19 through October 8, 2008 | +2.17% | +1.92% |

The three dates were October 2, 2008, November 4, 2024 and November 7, 2022, ranked by profit. They earned $1,089.34, $835.64 and $772.28 after modeled costs. Missing any one date left the account positive. Only **two of 187,460** combinations of three missed dates left no profit when other positions stayed fixed. That enumeration counts possibilities equally. Real failures can cluster around price shocks and scarce stock loans. It cannot estimate the probability of a loss.

The replay cancels both legs at the scheduled entry. It keeps earlier signals and capital reservations intact. Later share counts, risk-limit decisions and trades can change. The dates were selected in hindsight for sensitivity analysis. The low-price tests use nominal entry prices as hypothetical constraints. The broad 2008 test does not identify securities subject to short-sale restrictions.

## What actually paid

Of the $2,575.49 simulated profit, **$3,039.69** came from 53 trades with at least one stock below $10. The other 59 lost $464.20 in total. This dependence changed with execution timing. Under delayed fills and double costs, canceling entries with either price below $10 still returned +1.38% after resizing. A $10 cutoff is a stress test and provides no direct evidence of liquidity.

- The long side earned $2,877.91 and the short side earned $585.19 before trading and borrowing charges. The first holding session lost $658.60 before charges. The next three earned $1,292.65, $1,146.12 and $1,682.93 respectively.
- Trading charges were $823.20 and short borrowing cost $64.41. Adding one cent per share bought or sold reduced the total return to 1.88%. About 3.70 additional cents per share per transaction would erase the gain at the same share counts. This calculation assumes unchanged shares on both sides.
- One missing held price triggered the prior 30% adverse assumption on the affected leg. The summary separately counts trades where a nominal held price diverged more than 1% from the price implied by cumulative total returns. Such a difference can arise from a corporate action.

## How much evidence is there?

| Period and signal window | Normal | Delayed, double cost | Normal trades |
|---|---:|---:|---:|
| 1985–2004, original | +1.56% | +0.08% | 43 |
| 1985–2004, near quarter end | −0.42% | −0.05% | 13 |
| 2005–2024, original | +2.58% | +1.52% | 112 |
| 2005–2024, near quarter end | +1.08% | −0.55% | 41 |

The original window requires at least 22 remaining sessions in a quarter. The later one has 6–21. Normal positions enter one close after the signal and pay 0.10% per dollar traded and 2% annual stock loan. Stress pushes entry and exit out by one more session and doubles both charges.

**All 16 adjusted intervals included zero.** For the 2005–2024 original window at normal costs, the estimated average annual simple return was +0.129%. Its interval spanned −0.224% to +0.568% with four-quarter blocks and −0.175% to +0.484% with eight-quarter blocks. These estimates sum daily returns and divide by 20. Account totals compound. Each interval uses 50,000 circular block resamples of 80 calendar quarters, including idle quarters, and a Bonferroni adjustment for 95% family coverage across these 16 intervals. This does not correct for prior strategy searches. Samples below 30 trades are descriptive only.

[Summary](reference/summary.csv) · [Stress tests](reference/scenarios.csv) · [Single-date replays](reference/omissions.csv) · [Intervals](reference/intervals.csv)

## Reproduce

Use Python 3.12 from this folder. The source and results copy supports the following commands with the sibling folders present.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python execution_report.py
```

Open `runs/Execution-Study.html`. It reads the four aggregate reference tables during the build and works offline.

In the private replay copy, run the following to verify the source extract hashes, reconstruct forecasts and compare every experiment with the reference results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python fragility.py --verify
```

Two accounting implementations check the eight base accounts, 385 single-date replays across accounts and 60 other scenarios. Separate calculations check long and short profit, fees and borrowing on each original trade. The replay relies on the same Study 08 historical extracts and price assumptions. Keep stock-level extracts and journals private.

The forward journal can now collect synchronized quotes, displayed sizes and stock-loan evidence. This historical study contains none of those observations. No live fills or prospective profits are claimed. This is not financial advice.
