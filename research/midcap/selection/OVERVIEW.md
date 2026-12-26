# Which mid-cap trades were worth taking?

**Keep this model in research.** The new filter cut the 2005–2024 loss from 4.72% to 3.97%. It took 149 of 1,023 opportunities. A simulated $10,000 ended at $9,602.67. A smaller loss can come from trading less. On average, the model put 1.37% of the account into positions, compared with 3.09% previously.

The strategy buys one stock and sells another short when the two move unusually far apart. The forecast estimates how long it may take the gap to shrink by half. The new filter weighs the chance of winning against the size of a likely win and loss after costs. The study uses the same pairs, direction and exit deadlines as the preceding test. It changes which trades pass.

## The results a reader should check first

Each entry below is the total return for the whole period. The two decades have separate $10,000 starting balances in the trade file. The 20-year results compound the two decades. All accounts earn zero on idle cash.

| US size ranks 501–900 | Previous filter | New trades | New filter | No explicit charges | Double charges | One more day per fill |
|---|---:|---:|---:|---:|---:|---:|
| 2005–2014 | −3.98% | 112 | −4.29% | −3.00% | −5.56% | −4.95% |
| 2015–2024 | −0.77% | 37 | +0.33% | +0.76% | −0.11% | +0.37% |
| 2005–2024 | −4.72% | 149 | −3.97% | −2.26% | −5.66% | −4.60% |

In 2015–2024 the filter earned **$32.60 on $10,000 over ten years**. The 22 wins and 15 losses earned a combined $75.76 before $37.70 in trading costs and $5.46 in short borrowing. One trade earned $65.06. Rerunning without it left a $32.72 loss. The account was invested at just 181 of 2,516 closes. There were only 30 different signal dates, and 17 of the 37 trades came in one quarter.

The new model predicted a mean gain of 0.280% on the trade value of accepted pairs. They averaged 0.181%. Declined trades averaged −0.268%. Matching the number of trades per quarter and randomly choosing the pairs gave an exact expected average of +0.174%. In 10,000 random trials, about 49% matched or beat the model. The distribution of trades over quarters explained 98% of the difference between the selected trades and all signals. The quarterly counts were known in hindsight. That experiment tests how well the model chose pairs within a quarter.

The mean daily return multiplied by 252 was +0.034% in the later decade. The adjusted range was −0.290% to +0.366%. It includes losses. The separate rule for buying a five-day dip against a longer trend lost 15.64% on 1,733 trades. It lost less than taking all such signals, which lost 34.54%. This relative improvement was the only one of eight principal comparisons with clear support.

## Does the new timing forecast help?

The alternative allows volatility to change and includes occasional large jumps. Its mean squared probability error for a halfway recovery by 5, 10 and 20 closes was 0.17496. The other scores were 0.17620 for a higher-precision random walk, 0.17625 for the previous learned model and 0.25750 for the original OU simulation. Lower is better. The small advantage over the two closest comparisons was statistically uncertain.

Among 1,022 fully observed mid-cap signals, 25.2% shrank by half within ten closes. The new simulation predicted 22.7%, the learned model 23.9%, and the original OU model 50.9%. A price gap can shrink before the strategy has entered and can reopen before the exit fills. Changing only the deadline for the same 149 trades saved $18.33 on $10,000, leaving a 3.79% loss. A simple random walk left a 3.57% loss. Every deadline method lost money on these entries.

## The strongest follow-up and why it stays separate

We tested whether the first mid-cap approval in a quarter signaled better conditions for later trades. This check skipped the first day of approvals and took all signals strictly later in the quarter. We identified the most promising group after seeing the 2005–2024 results and then checked older data. The rule lost 6.78% in the main size group in 2005–2024.

| Smaller companies, ranks 901–1,300 | Trades | Standard | Without best year | Double costs | Extra day | Double costs plus extra day |
|---|---:|---:|---:|---:|---:|---:|
| 1985–2004 | 234 | +15.40% | +2.64% | +12.11% | +12.66% | +9.45% |
| 2005–2024 | 353 | +7.84% | +5.43% | +3.25% | +2.62% | −1.76% |

In 2001 alone the earlier account gained 12.43%. Taking every signal over that earlier period earned 15.15%, close to the calendar rule. In 2005–2024 the estimated annual mean for the calendar rule was +0.38% with an adjusted range of −0.16% to +0.91%. Its most recent decade gained 1.65%, or lost 0.53% with slower fills. Earlier market prices and the 1995–2004 mid-cap outcomes were already used elsewhere in the research. These periods reflect different trading conditions and training histories. Do not add them together or treat them as independent live evidence.

The same profit filter that lost 3.97% on the main group earned 7.63% there in the earlier 1985–2004 simulation. It gained 17.79% in the older 901–1,300 group, followed by just 0.39% during 2005–2024. This change over time is a reason to insist on new observations.

## The original result and the opening-price check

The earlier 160-trade portfolio gained 15.46% at its original charges. It used a different selection process, stock list, position sizes and hedge ratios. Fixed positions earned 12.43% at current study costs. Switching entry to opening prices added $544.14 per $10,000. One UMBF/WAL order accounted for $550.98 of the change. The other 159 together lost $6.84 relative to closing fills. For the current selection test only 18 of 37 orders had reliable opening-price matches. A historical opening price does not guarantee that both legs could trade there.

## Find the evidence

Open the PDF in the results folder for charts. All tables below are in that folder. In the source-only project, 28 compact comparison tables are in the reference folder. The private packages also include individual trade records. Returns in CSV files are decimals, so 0.01 means 1%.

| Question | Files |
|---|---|
| How did each account perform? | `performance.csv`, `years.csv`, `influence.csv` |
| Which trades did it take? | `trades_on_10000.csv` for the two main decades and `calendar_orders.csv` for the separate timing-of-entry check |
| Could random choices do as well? | `random.csv`, `selection.csv`, `counts_by_quarter.csv`, `selection_attribution.csv` |
| How good were the timing forecasts? | `touch_forecasts.csv`, `touch_intervals.csv`, `touch_accounts.csv` |
| What happens earlier or with both stresses? | `history_accounts.csv`, `calendar_test.csv`, `stability.csv`, `calendar_years.csv` |
| How uncertain is the evidence? | `decisions.csv`, `intervals.csv`, `history_intervals.csv`, `calendar_intervals.csv`, `stability_intervals.csv` |
| Did opening prices change the result? | `opening.csv`, `past_execution.csv`, `past_intervals.csv`, `opening_influence.csv` |

The main filter needs a fresh record of predictions recorded before outcomes, complete historical membership and delisting information, and actual evidence on trading prices and short borrowing. The full package can record paired forecasts and review complete quarters, including days with no trades. It does not place orders. No live monitoring or real trades were started. These are historical simulations for research. Not financial advice.
