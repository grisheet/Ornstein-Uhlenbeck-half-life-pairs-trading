# Second-stage research plan

The baseline results were already known, including the recent losses and the weak calibration. This follow-up is exploratory. It is separate from the original validation and keeps all prior outcomes intact. We have not run the revised rules or inspected performance in the separate mid-cap universe. These are historical splits. Even later dates on securities in the original analysis are not a pristine holdout.

## One choice before later dates

Use March 1992 through February 2015 for development. On both the original universe and the extended US stock panel, compute annualized mean daily return divided by annualized daily standard deviation after twice the original trading and borrow charges. Score the two panels equally. Choose the highest average across the five revisions with at least 40 original trades and 150 extended trades in development. Ties break in the order below. Keep the chosen rule fixed, even if later performance is disappointing. March 2015 to February 2022 is a chronological check. March 2022 through 11 December 2026 is the final comparison against the published dates. No retry based on later outcomes.

Every March, use the last 756 completed sessions and reselect only from pre-existing groups with eligible histories. Close all positions at each boundary with normal costs. Keep the original next-close fills, 2.0 and 0.5 z thresholds, position limits, 2 to 60 day rolling half-life guard, time limit, stop rule and volatility targeting with half-life sizing. Use no fallback. Ignore pairs where the sample standard deviation of daily log spread changes over the last 252 observations divided by gross hedge exposure is below 0.001, to avoid near duplicates with negligible price differences. Retain at most one pair per ticker at each refit, prioritizing low p for rule 1 and high minimum period correlation for 2 through 5. Break ties by pair name.

1. Recent cointegration. Use a 756-day Engle-Granger p < 0.05 and 2-60 day formation half-life with positive price-level hedge ratio, plus recent return correlation at least 0.40.
2. Return hedge. Replace the p-value screen with stable daily log return correlation of at least 0.55 in both the oldest 504 and latest 252 price rows. Set the hedge from the last 252 rows' daily log returns, retaining slopes from 0.5 to 2.0. Require a 2-60 day fitted spread half-life on the last 252 rows. The ongoing OU signal uses 252 days.
3. Shorter window. Rule 2 with a 126-day rolling OU signal.
4. Turn first. Rule 2 plus a one-day confirmation. The absolute distance to the current fitted mean must have narrowed since the previous close, using today's mean for both.
5. Dollar neutral. Rule 2 with equal dollar legs and the resulting spread used for the 252-day half-life and cost checks. Keep the fitted return slope eligibility guard.

The separate market challenge uses a frozen S&P MidCap 400 list, excluding original and current large-cap symbols. Test the winner on the later dates only, using all same-sub-industry combinations in alphabetical order and the same formation rules. Current membership and historical labels are subject to hindsight. This panel is independent in names, but shares the calendar, market shocks and survivor bias. No assumption of historical index membership. Explicitly report if some prices cannot be retrieved.

During evaluation, show the base and doubled cost results and keep zero-return days. Compare the exact published four-trade run and same-date broader baseline, along with a control using the old 1,802-day screen refreshed every March. Where enough dates are present, report paired 252-session block intervals for annualized mean returns and differences versus the incumbent. No revisions to the site or trading with real funds.
