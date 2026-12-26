# Study 10 · Timing the recovery

**Keep this strategy in research.** Teaching the model to predict the four days it actually held a trade increased the headline gains. Both main accounts then lost money with a one-session delay and twice the costs. Almost all of the larger base gain came from 2008. The original half-life formula consistently exaggerated how much the price gap would close in the two primary groups.

[Design](PLAN.md) · [Accounts](reference/accounts.csv) · [Forecast scores](reference/scores.csv) · [Annual results](reference/years.csv) · [Statistical comparisons](reference/intervals.csv) · [Build the interactive report](#reproduce)

## What changed

The four-session test in [Study 09](../execution/README.md) used a one-session profit forecast. In this study only the target changes for the main comparison. The new model learns the equal-dollar net payoff from the first close after the signal to the fifth close. It keeps the same annual training schedule, predictors, regularization, position limits and requirement for positive predicted profit. All five trading rules hold for four sessions.

Both primary groups use the original signal window in 2005–2024. The first pairs stocks on opposite sides of market-value rank 2,100, within ranks 1,701–2,500. The combined account pools two earlier sets crossing ranks 500 and 1,300. Each simulation begins with $100,000 in cash. The accounts overlap in time and **must not be added together**. Figures below are cumulative after costs over the entire 20 years.

| Rule | Rank 2,100 | Stress | Combined | Stress |
|---|---:|---:|---:|---:|
| Earlier one-session forecast | +2.58% | +1.52% | +0.68% | −0.40% |
| Four-session forecast | **+3.52%** | **−1.40%** | **+2.31%** | **−1.68%** |
| Four-session forecast with fewer inputs | +1.83% | −2.43% | +3.04% | −1.23% |
| Every eligible OU signal | −4.29% | −12.65% | −9.68% | −24.17% |
| Rolling average signal | −9.08% | −22.95% | −24.45% | −33.30% |

The four-session model completed 289 trades in the rank 2,100 account. It earned $3,516.95 after $2,514.04 in modeled charges. The combined account took 165 trades and earned $2,312.76 after $1,463.41 in charges. Average gross exposure was only 0.91% and 0.53% respectively, measured over all 5,033 trading days. Leaving out 2008's return gave **+0.01% and +0.74%**. This diagnostic leaves subsequent training and trade sizes unchanged. It does not simulate a world without 2008.

The four-session model used more of the account. After matching average exposure in hindsight, its annual simple return relative to the earlier forecast was −0.185 percentage points at rank 2,100 and +0.043 points in the combined account. Both estimates were uncertain. Simply taking every signal lost money under both detectors. The smaller group spanning rank 2,900 lost 3.24% with the new model at base costs. No method met the [positive evidence requirements](PLAN.md).

## Did half-life predict the move?

The Ornstein–Uhlenbeck (OU) formula estimates how quickly a price gap shrinks. We checked its estimate on all eligible signals with complete marks, including trades the profit screen rejected. This calculation measures the long stock's log return minus the short stock's log return during the four sessions **after entry**, before costs. It measures the size of the move. It does not measure the chance of hitting a target or a return on invested money.

| Original window, 2005–2024 | Rank 2,100 | Combined |
|---|---:|---:|
| Complete observations | 1,316 of 1,319 | 2,172 of 2,173 |
| Predicted before entry | +0.85% | +0.56% |
| Observed before entry | +0.13% | +0.12% |
| Predicted during the trade | +2.90% | +1.95% |
| Observed during the trade | +0.49% | +0.23% |
| Change in mean squared error versus predicting zero | +12.88% | +17.98% |

All four adjusted intervals for the raw forecast showed **larger error than predicting no change**. Using the discrete autoregression also gave larger errors. This finding concerns the size forecast. The OU signal could still serve a different purpose such as screening for unusual price gaps. Neither the fewer-input comparison on the same signals nor the separate rolling-price detector established an advantage for the OU inputs.

### Can earlier observations correct the exaggeration?

After seeing these results we fixed a [separate diagnostic](CALIBRATION.md). Each year's multiplier uses only earlier eligible rank 501–900 training paths. Between 2005 and 2024 the factors ranged from 0.066 to 0.198. The adjusted formula predicted +0.41% and +0.27% in the two groups. That was much closer to the observed averages. All four comparisons favored the adjustment over the raw formula.

Against predicting no change, squared error fell by only **0.58% and 0.36%**. These improvements were too uncertain to establish an advantage over zero or the past average. Because this follow-up uses familiar data, it needs fresh evidence. It did not alter trading decisions, the frozen paper strategy or the estimated half-life.

[Yearly multipliers](reference/scale.csv) · [Forecast comparison](reference/calibration.csv) · [Follow-up intervals](reference/calibration_intervals.csv)

## The recent small-cap check

We used the latest public quarterly holdings of the iShares Core S&P Small-Cap ETF (IJR) before each quarter, with two consecutive identifiers and two nominal price checks. This is a new small-cap proxy chosen for public disclosure coverage. It differs from the rank portfolios. We did not impose a size split on IJR. The 2025 model stayed fixed through December 23, 2026. No fund histories entered training.

- Across eight quarters, **4,032 of 4,836** disclosed long USD common-equity records matched, with 470–514 stocks per quarter passing the history and price rules. These are repeated holding records. The source includes 682 valid daily series out of 789 candidate symbols.
- The four-session model took only **two** of 118 original-window signals. It lost $62.52 at base costs and $330.53 under stress. In a separate late-window account, four of 33 signals earned $204.16 at base costs and lost $90.09 under stress. These samples cannot establish performance.
- **Missing records were selective.** In a subsequent coverage check across seven transitions, 3,420 of 3,843 comparable identifiers appearing again in the following report passed the price checks (89.0%). Just 85 of 150 absent from the following filing passed (56.7%). Absence can reflect a change in identifiers, a sale or a corporate event. Future membership was used only for this audit. This selection risk and the short period make the entire IJR check descriptive.

[Quarterly coverage with SEC filing links](reference/coverage.csv) · [Retention check](reference/retention.csv) · [Collection script](collect.py)

## Controls and uncertainty

- **History.** Reconstruct quarterly panels from 1985–2024 using Study 08's ranked US stock cache and original pairing code. Verify 6,376 earlier training examples, 6,140 original signals and 1,864 later signals against archived features and mark paths. Fit only on rank 501–900 data from the previous 15 years after 22 sessions for outcomes and a five-session embargo. Wait for at least 250 training examples. All accounts held cash before 1989. Of 8,004 historical OU signals, 7,484 received scores and 7,467 had complete marks for the raw forecast check. Reconcile annual one-session coefficients from 2005 with Study 07B.
- **Comparators.** The reduced model drops fitted speed, gap over estimated noise and standardized deviation together because the latter two reveal the speed. It normalizes recent movements by ordinary relative volatility. The independent detector uses a 252-session rolling mean and population standard deviation, no OU fit and no payoff screen. It produced 23,654 historical signals before the training availability check. Both detectors impose a 22-session cooldown. The original window requires at least 22 sessions remaining in the quarter. The late window requires 6–21, including the delayed exit. Keep the two windows separate.
- **Execution.** The account decides whole shares at the signal close and reserves risk while orders wait. A pair is limited to 5% gross at submission, the account to 50% and ten simultaneous pairs. The portfolio checks pre-trade net and beta exposure under possible subsets of held and pending pairs. Base entry is T+1 and exit T+5. Base charges are 10 basis points each way on traded dollars and 2% annual borrowing on short value. Stress uses T+2 and T+6 and doubles both charges. A missing entry cancels both legs. A missing held price closes both legs with a 30% adverse move for each affected leg. This penalty also applies to net payoff labels. A separate check flags a nominal entry discrepancy greater than 10% from the return-implied price. Taxes, interest on idle cash, bid-ask quotes, auction fills and actual stock loans remain unverified.
- **Independent arithmetic.** Two ledgers reconcile daily equity, signed exposures, orders, fees and profit for all 180 simulations. The scenarios share trades and market conditions. The audit reproduces 48 earlier control accounts and checks 1,424,018 risk subsets across repeated simulations. It recomputes the log change by compounding each leg, obtains speed independently from normalized gap and deviation, and checks net labels against a second settlement calculation.
- **Inference.** Each length uses 50,000 paired draws of circular blocks of four or eight quarters from 80 quarters, retaining idle dates. Annual estimates sum daily simple returns divided by 20. Comparisons recalculate exposure matching within each draw. Intervals use two-sided Bonferroni adjustment for 95% family coverage across 32 main comparisons. A positive conclusion requires both groups and both lengths, with at least 30 trades per relevant portfolio. All 20 trading intervals included zero. With four-quarter blocks, annual base return ranged from −0.307% to +0.867% at rank 2,100 and −0.164% to +0.432% for the combined account. The 12 calibration intervals form a separate exploratory family. These retrospective checks cannot correct for earlier research choices, fit uncertainty or data omissions. The two protocol hashes are local integrity checks without external timestamps.

[Training dates](reference/folds.csv) · [Quarterly sums](reference/quarters.csv) · [Calibration sums](reference/calibration_blocks.csv) · [Input fingerprints](reference/sources.json)

The [paper forecast observer](MONITOR.md) can now record these comparisons alongside the 2027 scanner without changing approvals. A 252-session historical replay matched all 55 signals and outcomes from 2024. No prospective data have been collected.

## Reproduce

Use Python 3.12 in the `horizon` folder. Keep sibling directories together. These commands need only the code and reference tables.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -W error
python briefing.py
```

Open `runs/Horizon-Study.html` in a browser. The report works offline. Choose a period, stock group and rule to compare cumulative balances. The slider inspects year-end balances. The visible drawdown uses daily balances.

The private replay copy adds the coded event extracts under `horizon/inputs` and `transfer/inputs`. It needs no network after installation. To rebuild and verify all 12 tables, use the following commands in the same environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python study.py --verify
python calibration.py --verify
python retention.py --verify
```

Add `--save-orders` to the first command to export individual simulated orders under `runs/orders`. Outputs and local data are ignored by Git. The earlier extracts store the original OU opportunities, training rows and paths. The new extension stores aligned gap and movement features. The new rolling and fund files store coded events and seven marks from T to T+6, with long return, short return, long nominal price and short nominal price in that order. Codes are local to each extract. The separate retention file contains coded identifier relationships and match status only. Keep all these inputs private.

Optional upstream assembly uses `python panels.py /path/to/original/midcap/cache-parent` with the earlier annual archives, quarterly rank caches and Study 05 inputs. For IJR, `python collect.py /path/to/fund-cache` requests nine public SEC N-PORT filings for series S000004313 from June 2024 through June 2026 and daily public Yahoo Finance chart histories. `python fund.py /path/to/fund-cache` assembles the fund sample, including adjusted-close returns and nominal prices restored for splits. `python retention.py --source /path/to/fund-cache` codes the separate coverage check. Run assembly only in a separate working copy because current public histories can change. Neither package includes raw market archives or raw SEC files.

**Next decision.** Keep the [existing paper process](../forward/README.md) fixed. Collect new observations with dated quotes, borrow terms and complete delisting coverage before considering a change. The price-based analysis cannot establish that either leg was executable at the modeled price.

Research simulation only. This is not financial advice.
