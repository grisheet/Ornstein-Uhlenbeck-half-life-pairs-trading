# How to test a new forecast without trading

**Decision — no live deployment.** This is an offline research recorder and scorer. It cannot access a brokerage account or submit an order. It never requests live data. Predictions, hypothetical outcomes and actual execution evidence should be three separate records.

## A complete historical example

Use the setup in README.md. From a clean extraction run the following commands once.

```sh
python src/paper.py --example example
python src/paper.py --input example --as-of 2026-11-20 --out journal
python src/settle.py --snapshot journal/2026-11-20.json --quotes example/outcomes.csv --out scores
```

The example separates data known at the November 20 close from the subsequent observations. Its session list runs through December 23, the last date needed for the example. For a new quarter use its entire scheduled calendar. To print the historical prediction alone run `python src/paper.py --demo`.

For ESNT and MTG the estimated chance of a halfway recovery by 20 sessions was 47.98%. The filter passed. The simulated position reached its stop and closed December 8, losing 1.74% of the combined trade value after charges. This is a retrospective demonstration. It does not extend the portfolio record or establish a real fill.

Both scripts refuse to overwrite an existing record. Use another output folder when repeating an example. Record creation time and file hashes help check consistency. They are no substitute for a trusted timestamp or the original data.

## Feed a new day

Freeze the model and universe policy before observing new returns. Use one directory per quarter with the following files. Dates are New York trading dates in YYYY-MM-DD format. Use stable, unique symbol strings. Archive both raw input and validated normalized files with independent timestamps.

| File | Columns and meaning |
|---|---|
| `members.csv` | One row per symbol. Columns `symbol,known_date`. All names have the same known date on or before the last close before the quarter. Require at least 100 names. Maintain a separate record of covered and missing fund weights. |
| `sessions.csv` | One column `date` containing the exchange's published schedule for the full quarter, including later scheduled dates. Do not build the calendar from later observed prices. |
| `adjusted.csv` | First column `date`, then one column per member with daily total-return adjusted prices. Include at least 253 prior sessions and every session from the start of the quarter through the chosen date, in increasing order. |
| `last.csv` | Same dates and columns. Use as-traded closing prices. Supply blanks for missing or zero-volume marks. Do not use zero returns to replace a halt or a missing observation. |

For the fund extension method, freeze the latest two consecutive published MDY equity reports available before formation. Match holdings and verify both reference prices as in src/panels.py. A different source, universe or mapping policy is a new trial. The recorder checks the supplied date and frame structure. It trusts the data provider for historical identity, corporate actions, prior quotes and calendar completeness.

After final prices are available, run `python src/paper.py --input quarter --as-of YYYY-MM-DD --out journal` using the actual session date. Retain every eligible session, including zero signals and declined trades. There are no new signals during the final 22 scheduled sessions. Signals use only prices through the requested close. Keep running the outcome follow-up through that buffer. Backdated examples are flagged. Save a read-only copy to an independently timestamped archive before the next session opens. The code uses the frozen 2026 parameters trained on completed size events through 2024. Do not update the model during the trial.

## Follow through after 22 sessions

Use `python src/settle.py --snapshot journal/YYYY-MM-DD.json --quotes outcomes.csv --out scores`. Provide `date,symbol,adj,last,volume` for each signaled leg on the signal day and all 22 subsequent sessions. Provide a row with empty values for an unavailable quote. A missing row or a duplicate is rejected. The scorer uses changes in adjusted prices, so keep a consistent adjustment basis across all 23 rows. An unscheduled exchange closure needs a documented calendar reconciliation, not a fabricated bar.

The output scores 5-, 10- and 20-session probabilities. As in the study, only fully observed 20-session paths contribute to forecast errors. It separately records each hypothetical trade, including skipped choices for comparison, and outcomes at doubled costs and delayed fills. A missing entry remains unfilled. An open leg becoming unobservable receives the study's 30% adverse shock. Inspect the gap and replace assumptions with externally verified evidence in a separate execution ledger.

Do not add per-trade returns together. The scorer does not model a concurrent account. A portfolio review needs an independently maintained daily ledger using the 5% gross entry cap, opposing equal-dollar legs, 20-pair limit, cash, borrow, fees and marked equity. Keep live quote observations separate from next-close estimates. Record bid and ask, tradable quantities, locate availability, borrow fee, recalls, distributions, market impact, financing and failed fills on both sides. An unavailable locate means no executable short.

## Review standard

1. Freeze the primary hypothesis, trading universe, rules, cost model, data rights and evaluation dates in advance. Preserve signal times, source files and model versions outside the researcher's control. Report discrepancies and outages as they occur. Do not reset the clock after losses.
2. Audit coverage and operations monthly. Schedule the first formal research review after at least 24 months and 100 completed qualifying trades, whichever comes later. This is a minimum observation floor for planning. It does not grant statistical power or approve deployment. At the recent pace, reaching the trade count could take many years.
3. For any future performance claim, define a minimum worthwhile effect and power analysis before starting. Include every flat day. Use whole-date block uncertainty, a prespecified comparison with the random walk, an unchanged-gap control, a fixed-deadline portfolio and idle cash with comparable financing. Retain all model versions and adjust for repeated comparisons and any interim looks. If there are too few independent periods, report the limitation.
4. Keep the strategy in research unless it earns a positive return after observed costs, survives cost and delay stress, has positive adjusted lower bounds for after-cost performance and incremental value, and withstands removal of dominant trades. Require independently validated historical membership, delisting outcomes, borrow feasibility, live execution records from a separate paper environment and a separate risk review. The present model fails these gates. No automated approval path exists.

This is a proposed test plan. No ongoing service, paper account or future evidence was created by the example.
