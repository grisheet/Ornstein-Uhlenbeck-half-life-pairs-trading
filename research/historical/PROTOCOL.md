# OU Research | Historical validation plan

Defined on 23 December 2026 before computing expanded strategy returns. This is a retrospective design, not an independently registered trial. Baseline source is commit be416c16e11f60ab2f89ee6cb16947e71df4acbc. The four historical trades and their outcomes were already known.

## Questions

1. Did the published trading strategy earn a positive return after costs relative to idle cash at 0%?
2. Did applying the half-life multiplier to position size improve after-cost returns over leaving only volatility targeting and exposure limits, with all other rules held fixed?

Replay the exact repository data and rules first. Reconcile both the original strategy and fixed benchmark, including the order ledger and equity. Disclose that the original fixed benchmark also changes stops and can change which trades are entered. For the size-only comparison, keep the original stop, time limit and entry logic. Separate accounts apply the same caps, so differences in available capital may change fills.

## Historical tests

Use chronological, non-overlapping forward trading windows. The reference uses 1,802 trading dates to select pairs then 1,202 dates to trade. Step backward in 1,202-day increments from the original first test date for the earlier original-universe periods. Those are the primary original-universe check, excluding the familiar four trades. Use the same length blocks ending at the last available session through 11 December 2026 for extensions, from January 1980 for listed assets and from January 1956 for industry returns. A year-by-year refit using the preceding 1,802 dates is a separate sensitivity. The year-end reset and any partial last year are explicit. Count each date once per test. Do not add together trades from different schedules, benchmarks or universes.

- Original 18 economic pairs in original directions. ETFs and later listings enter when enough history exists.
- Stock extension from the frozen datasets/s-and-p-500-companies file, blob 9abd6ad4761b28bc53ddb74fa8963546f17f0ee1. Take one symbol per CIK and same GICS sub-industry combinations. Require both index addition dates on or before formation end. Current survivors and current classifications bias the panel. The date filter does not reconstruct historical membership.
- ETF extension from the original 17 country fund group, the Select Sector SPDR group and nine US style funds. Form pairs only within groups.
- A separate historical proxy using daily value-weighted returns from Kenneth French's 49 US industry portfolios. Group 48 named industries by economic family, omitting Other. Industry baskets change constituents over time and are not directly investable. The data are rounded and subject to revisions.

Extension directions are alphabetical, excluding either orientation of each original pair. Use USD adjusted prices, no substitutions. Require a complete formation window, never inspect subsequent returns to choose a pair. No exposure before a listing. Disclose coverage gaps or data anomalies. Use no future price for a missing historical close. The source lists, ticker order and families are in src/universe.py.

## Method and inference

Retain raw Engle–Granger p < 0.05 and 2–60 day formation half-life. No qualifying pairs means cash. Also run the repository's three-pair exploratory fallback separately. Freeze hedge ratios during each test. No z-score, signal, size or cost optimization. Keep the published trailing 252 sessions and next-close execution, order priority, 5 basis points per side per leg, 50 basis points annual borrow, no cash interest and charged liquidation on the last date. Reinvest each window's proceeds. Include inactive days and years after a universe first becomes testable. Stress tests include zero costs, doubled costs, positive hedge ratios and Benjamini–Hochberg at 5% over all candidate p-values within each formation period.

Use the portfolio on each date as the observation. Compare like dates and resample calendar blocks jointly, including flat periods. For annualized arithmetic means and paired daily differences, use 50,000 circular moving-block bootstrap draws with 252-day blocks, and 63-day and 1,202-day sensitivity checks. Report ordinary 95% percentile intervals and conservative simultaneous intervals (Bonferroni over the two main questions and four panels). Report realized compounding separately. Treat short series and few disjoint training cycles as weak evidence, even with many fills. A positive claim needs a lower simultaneous bound above zero and stability across block lengths. Apply the reverse for a negative claim. All other checks are diagnostic. No test can guarantee a live result.

Inspect the realized gap at the rounded predicted half-life, relative to the original signal gap and mean. Use frozen entry estimates and include dates after exits if observable. This secondary diagnostic concerns the average conditional forecast, not a promise about a first crossing or an achievable profit. Check strategy-level outcomes with and without the largest influences and inspect forced liquidations.
