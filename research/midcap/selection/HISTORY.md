# Does the calendar pattern appear in earlier decades?

The calendar diagnostic produced a positive result in size ranks 901–1300 over 2005–2024. This motivated a separate historical check, specified before building the new earlier comparison groups. These groups come from the same historical archive as the first study. Mid-cap prices and earlier convergence outcomes have been used before for training and evaluation. A retrospective check on older data cannot substitute for new prospective evidence.

Build the earlier 1985–2004 comparison groups by the same prior-close size ranks. Check ranks 901–1300 first. Include 101–500, 501–900 and 1301–1700. Report both decades and the 20 years separately, without splicing these results into the previous decision window. Compare three rules in every group.

- Use the first mid-cap approval as in CALENDAR.md. Take all qualifying pairs strictly later in the same quarter. Use the same dates in every group. The first date comes from an approval, regardless of the outcome.
- Apply the profit model separately to each opportunity.
- Take every opportunity at the existing timing deadlines.

Recreate trailing timing models from earlier disjoint primary mid-cap events starting in 1970. Use models from 1980 forward to set deadlines for each subsequent year. Reconcile 1995–2004 timing predictions against saved results. Use only prior mid-cap trades with known outcomes and the previous five-session gap. Refit the two-part profit model each year from 1985 using at most 15 preceding years and no observations before 1980, instead of the 1995 start of the main study. This leaves five warm-up years for the first test. Retain all thresholds and cost assumptions. Do not use any stock groups other than ranks 501–900 to fit the models.

Use the same costs, doubled costs, no costs and one extra day of delay. Fixed fees in this historical period may be optimistic. Test the earlier 20 years of ranks 901–1300 for two claims, positive annual mean for the calendar rule and positive mean difference from taking every opportunity. Use 30,000 circular resamples of four or eight consecutive quarters, preserving alignment and idle days. Give 95% ranges with Bonferroni adjustment over those two comparisons. Show the influence of the best quarter. Report other groups and periods descriptively. No optimization or new rule selection. Flag thin opportunity counts, midpoint use, unavailable observations and missing exits.

For the original convergence question also compare the mean squared probability error on fully observed 5-, 10- and 20-day targets with OU and a driftless random walk. Use the earlier 4,096-path simulator and the same historical timing fits. Summarize by size group and decade. Treat these as descriptive checks. This addition was made during extraction, before calculating the forecasts or returns.
