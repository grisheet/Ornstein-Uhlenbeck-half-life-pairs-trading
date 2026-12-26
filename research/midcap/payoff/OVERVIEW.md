# Can we predict when waiting will pay off?

**Decision as of 25 December 2026**
Keep this strategy in research. The new rule lost money after costs. The one follow-up that made money depended heavily on 2008, high execution quality and low charges. A real-world advantage remains unproven.

## How the trades work

The model finds stocks that usually move together. When their prices move unusually far apart, it estimates whether buying the weaker stock and selling the stronger one short will make money after fees. It checks again five and ten trading days after the signal. If waiting looks unprofitable, it requests an exit. The original halfway recovery target, 50% widening stop and 20-session limit remain in place. An order normally fills at the following close.

## Main results

All returns in the tables below cover **the full period**. A standard account starts with $10,000, earns no interest on unused cash and pays 0.10% each time it trades a stock plus 2% annual short borrowing. Stress delays both fills by one additional session and doubles the charges. The earlier model picked a deadline at the signal using the estimated likelihood of recovery before the stop.

| Test | Signals | Trades | Standard | Stressed |
|---|---:|---:|---:|---:|
| Mid-cap ranks 501–900, 2005–2024 | 1,023 | 157 | −2.12% | −3.43% |
| Ranks 501–900 against 901–1,300, 2005–2024 | 1,011 | 163 | −0.66% | −1.91% |
| Mid-cap ranks 501–900, 1985–2004 | 556 | 363 | +10.56% | +8.15% |
| Earlier MDY holdings, April 2020–December 2024 | 233 | 17 | −0.51% | −0.24% |
| Later MDY holdings, January 2025–December 11, 2026 | 105 | 1 | −0.16% | −0.31% |

For 2005–2024 the main account ended at **$9,788.28**, compared with $9,809.87 on 294 trades under the earlier model. With all explicit charges waived the new rule lost 0.30%. Gross exposure averaged 1.34% of the account, so most capital remained unused. The earlier historical gain fell to +2.11% when 2000–2002 were removed. The MDY sample uses previously disclosed holdings. Price coverage averaged 96.4% and 92.0% of disclosed stock value in the two periods. The later account had only one trade.

**Where the forecasts failed.** The 157 approved trades had a forecast gain of 0.38% per committed dollar and an actual loss of 0.27% on average. Of 101 trades still open at day five, the model recommended waiting on 84. It expected another 0.48% on those decisions and realized −0.70% compared with exiting. At day ten, 44 of 51 decisions favored waiting. The forecast was +0.56% and the realized difference was +0.19%. These are averages on trades, distinct from portfolio returns.

Only 76 of 157 trades made money. The 62 target exits made $937, the 49 stop exits lost $1,109 and the 46 exits at a review or the limit lost $39. Using the new entries with the earlier exit limits lost 0.75%. Keeping a ten-session limit with the original barriers lost 2.26%. Taking all signals and matching average exposure after the fact lost 3.13%. No comparison met the evidence standard in [the main plan](DESIGN.md).

## An exploratory exit after four sessions

On the 157 approved mid-cap trades the price move before the first fill averaged +0.27% per dollar of combined exposure. That move was unavailable to this account. Measured from entry and ignoring barriers and costs, the average was +0.40% by session five, −0.14% by session ten and +0.17% by session twenty. These fixed-date price changes use all 157 complete histories.

After inspecting those price moves, we tested a simpler exit on the same approvals, from the first close after the signal to the fifth. This removes both the early target and stop. That choice used hindsight. It gained 1.43% on the original ranks and lost 0.22% on the first cross-group sample. Two additional sets of pairs then tested the idea on the same dates. They had separate members each quarter but shared market conditions and some stocks with earlier tests.

| Additional pairings, 2005–2024 | Trades | Standard | Delayed | Stressed |
|---|---:|---:|---:|---:|
| Ranks 101–500 against 501–900 | 113 | +2.85% | +1.69% | +0.44% |
| Ranks 901–1,300 against 1,301–1,700 | 177 | +0.32% | −2.47% | −4.31% |
| Equal daily allocation | 290 | +1.59% | −0.40% | −1.95% |

The daily combination ended at $10,158.70. Under normal execution with doubled charges it ended at $10,000.51. The review rule made 1.63% on the same two additional groups. The four-session rule offered no clear advantage over it.

- **Dependence on a few dates.** The combination invested at 581 of 5,033 closes, with average gross exposure of 0.58%. There were only 218 signal dates with trades. The first five years accounted for 219 trades. Without 2008 the total was +0.07%. Without 2008, 2009 and 2020 it was −0.18%. Without its single best trade it gained 1.15%.
- **Training stability.** We excluded each year from 1970 through 2024 from training, one at a time. Each refit kept the full test period. The combination gained between 0.06% and 1.91% in these 55 tests. The primary review account gained in only one. These are repeated uses of the same history.
- **Uncertainty.** The annualized mean for the combination was +0.080%, including idle days. Its adjusted range ran from −0.094% to +0.302%. The original mid-cap review result was −0.105% annualized with an adjusted range of −0.459% to +0.134%. All ten main comparisons and all four follow-up comparisons included zero. The ranges account for the comparisons in each plan, with no adjustment across all previous experiments.
- **Execution.** With 2% annual borrowing, the four-session combination broke even at about 20.83 basis points each way at normal speed and 7.24 with delayed fills. Our standard charge was 10. Historical opening prices matched only 14 of 28 mid-cap trades in 2015–2024. Those printed prices cannot confirm that orders were executable.

## What changes with whole shares?

We set order sizes at the signal close, split the starting cash between the two additional groups once and let their balances evolve separately. Orders rounded down to whole shares. An unaffordable leg canceled the pair. These results use the same approvals with different implementation assumptions.

| Four-session combination | $10,000 start | $100,000 start |
|---|---:|---:|
| Fixed dollar orders at standard costs | +1.59% | +1.59% |
| Whole shares at standard costs | +2.08% | +1.97% |
| Whole shares with an extra $1 per stock order | −9.70% | +0.82% |
| Whole shares with delayed fills and double rates | −1.33% | −1.66% |

The extra fee is hypothetical. With $10,000 it cost $1,132 over 283 trades. Lower balances left seven pairs unaffordable. At standard costs four pairs were unaffordable. The difference in value between the two legs averaged 6.5% of the pair at entry. This introduced unintended market exposure. The whole-share results cannot establish that rounding helps. See the [sizing assumptions](IMPLEMENTATION.md).

## What comes next

Keep the rules fixed. Collect new decisions as they happen, including skipped trades, point-in-time membership, executable quotes and borrow availability. Establish a future evaluation period and decision criteria before looking at results. If participation remains sparse, the next sample may take years. The [daily recorder](PAPER.md) works with supplied data. It has no broker connection and no background schedule. No forward record was collected in this study.

The [methods and reproducibility notes](README.md) explain the source data and tests. Missing histories, corporate actions, execution limits and the reuse of historical data all matter. Educational research only. This is not financial advice.
