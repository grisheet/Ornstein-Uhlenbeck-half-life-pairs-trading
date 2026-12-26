# Can the model predict a recovery and make money?

**Decision on December 25, 2026. Keep this in research.** The new mid-cap forecast improved on historical frequencies. Trading that forecast still lost money over 20 years. The earlier smaller-company result also failed to carry over to two new groups.

All returns below cover the entire sample. Each account starts with $10,000 and earns zero interest on cash. Normal costs are 0.10% per stock on each purchase or sale plus 2% annual borrowing on the short. Orders fill at the following close. Stress adds one more session to both orders and doubles both costs. All results are simulations.

## New mid-cap model

The new model estimates whether the price gap between two stocks halves, widens by half or remains between those limits. For each of three possible time limits it estimates the gain after costs. It trades only if the best estimate is positive. Every annual fit uses earlier outcomes only. This is a separate experiment after seeing earlier results on these years.

| Stock sample | Dates | Trades | Normal | Stress |
|---|---|---:|---:|---:|
| Size ranks 501–900 | 2005–2024 | 294 | −1.90% | −6.10% |
| Stocks held by MDY | April 2020–2024 | 63 | −1.83% | −2.23% |
| Stocks held by MDY | January 2025–December 11, 2026 | 20 | +2.19% | +2.15% |

- The previous filter lost 3.97% on 149 mid-cap trades. Taking every opportunity with the new deadlines lost 5.72% when scaled to the new model’s average gross exposure after the fact. The new model's apparent advantage over that comparison is statistically uncertain.
- The projected mid-cap gain of $525 became a $190 loss. The mix of exits cost $402 relative to the forecast. Actual price moves fell another $349 short of the assumed amounts. Charges were $36 lower than projected. A separate correction using past trades made the forecast slightly less accurate. It changed no trades.
- The account gained $150.74 on its actual positions before $290.71 in trading charges and $50.15 in borrowing costs. Figures are rounded. A separate simulation with all charges waived gained 1.56% because the position sizes changed. At 2% annual borrow the break-even charge was 0.035% per side, compared with the 0.10% study assumption.
- Five scheduled comparisons for the new mid-cap model used 30,000 resamples at each of two block lengths. Only the forecast advantage over historical frequencies cleared both adjusted thresholds. The model did not establish better accuracy than the random walk with jumps or positive returns after costs.
- The recent fund sample had 12 wins on 18 signal dates. Excluding the largest win left +1.65%. Removing all trades involving the most influential stock left +1.34%. Average coverage of the reported stock value was 92.0%. Some unavailable stocks could have performed differently. These were reconstructed historical trades.

## Earlier timing rule in smaller companies

This rule waits for the first approval from the previous mid-cap filter in each quarter. It then takes later qualifying signals in smaller companies. The flag resets every quarter. It does not use the new model above.

| Stock sample | Dates | Trades | Normal | Stress |
|---|---|---:|---:|---:|
| Ranks 901–1,300, earlier account | 1985–2004 | 234 | +15.40% | +9.45% |
| Ranks 901–1,300, selected after earlier tests | 2005–2024 | 353 | +7.84% | −1.76% |
| Ranks 1,701–2,100 | 2005–2024 | 375 | −12.64% | −14.86% |
| Ranks 2,101–2,500 | 2005–2024 | 396 | +3.03% | −0.29% |
| Two new groups, equal daily weights | 2005–2024 | 771 | −5.03% | −7.77% |
| Stocks held by IJR | April 2020–2024 | 82 | +1.25% | −0.57% |
| Stocks held by IJR | January 2025–December 11, 2026 | 31 | +0.06% | −0.54% |

- The two new groups lost $503.49, including $459.18 in assumed costs. Taking all signals at matched average exposure lost $353.43. Even with all charges waived the combined return was −0.44%. Under stress, canceling 39 queued orders that had already reached a boundary reduced the loss to 7.56%. None of the four primary comparisons established an advantage.
- In the earlier 2005–2024 group, delaying entry alone reduced the gain to 4.45%, delaying exit alone to 6.76% and both to 2.62%. After both delays, the break-even fee fell to 0.048% per side during 2015–2024. The attractive earlier result depends on the years and execution assumptions.
- The two new groups supplied 1,942 signals and 1,935 complete price paths. At ten closes, 25.8% had recovered halfway. The earlier fitted timing forecast averaged 25.9% and OU averaged 53.4%. A random walk allowing larger jumps had the lowest average probability error, with no clear advantage over the fitted forecast or the simpler walk. None of five ways to set the time limit made a profit on the same 771 trades.
- The recent IJR account gained $6.22. Waiting another day to open each position turned that into a $26.58 loss. Removing the best trade left a $31 loss. Only 85.7% of reported stock value was identified on average. The older IJR sample gained just 0.01% after removing 2020.

## How to read the downloads

The seven-page PDF summarizes the findings. The smaller results archive includes the study notes and ordinary CSV tables. Start with `output/direct_summary.csv`, `output/payoff_bridge.csv`, `output/combined_totals.csv`, `output/direct_trades.csv` and `output/standard_trades.csv`. The larger archive includes code, frozen inputs, the fitted models, daily records and verification steps in README.md. The direct and smaller-company account identifiers are separate. Their histories can overlap. Never sum these accounts or count scenarios as additional trades.

The estimates cannot establish future profitability. Further evidence requires independently timestamped forecasts made before new market data arrive, actual borrow availability, bid and ask quotes and realistic fill records. No money was invested. This is educational research and is not financial advice.
