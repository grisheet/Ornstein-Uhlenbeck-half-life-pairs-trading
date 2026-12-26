# Record a decision after each close

This is a local paper simulation. It has no broker access, price feed, real-time timestamp service or automatic schedule. The recorder uses the original fractional positions and standard costs. The whole-share study is a separate diagnostic. No real trades were requested or placed.

## Using the public checkout

The [fitted models](output/models.json) are included. With the Python dependencies installed, the replay, record and verify commands work with your own four input files as described below. The historical examples and packaged journal in the next section require the separate research archive. Use a different directory per group and quarter, keeping your quotes and journals private.

## Check a known quarter

Use the full Payoff-Research download with the dependencies in [the setup notes](README.md). From that directory run these commands in order. Use a fresh export directory.

```sh
python paper.py --demo --case recent
python paper.py --example sample-recent --case recent
python paper.py --replay sample-recent
python paper.py --verify sample-recent --journal output/example_journal
```

This is a deliberately historical demonstration. For April through June 2026 the recorder found 13 signals, one entry, two reviews and one exit over 62 sessions. Its final balance was $9,984.33. The supplied journal contains the records from replaying one additional close at a time. Its dates describe historical sessions. Anyone with the old data could recreate them later.

Other examples are `rank` and `upper` in the last quarter of 2008, `cross` in the first quarter of 2024, `quiet` in the second quarter of 2019 and `later` in the third quarter of 2026. Use a distinct folder per export. Only the `recent` example has a packaged journal. Each example uses the model for the historical year. For years after 2026 the recorder freezes the 2026 model, whose training outcomes end in December 2024. There is no automatic retraining.

## Supply a quarter

Set up a new folder per quarter and group. The example CSV files demonstrate the format. Use stable security identifiers, an exchange trading calendar and point-in-time membership. Require consistent handling of splits and distributions. The program checks structure, completed records and date alignment. It cannot verify economic data quality or independently confirm a market holiday, borrow availability or a membership assertion.

| File | Expected contents |
|---|---|
| `members.csv` | One row per security. Use fields `group,symbol,bucket,known_date` in that order. The final field is the prior quarter's last close, identical on every row. Preserve the same ordering throughout. |
| `sessions.csv` | One `date` column with the full schedule of trading sessions for the new calendar quarter, including known future session dates. Supply no future prices. Use ISO dates such as `2026-04-01`. |
| `returns.csv` | First column `date`. Remaining columns are the member identifiers in order. Include exactly 252 prior trading sessions followed by the new quarter through the current close. Each return is the one-day total return as a decimal, including distributions and split adjustments. A 1% return is `0.01`. |
| `prices.csv` | Same shape and dates as returns. Use unadjusted closing prices in dollars. Blank denotes missing, zero is unavailable and a negative value denotes a midpoint under the historical convention. A return of −100% is treated as unavailable. Do not forward-fill gaps. |

For the ranked groups, order US common stocks by prior quarter-end market value, descending, using the earlier study's exchange and common-share eligibility criteria. Use one security identifier per row and no duplicates. Rank groups have exactly 400 securities per bucket. The buckets below must appear in the listed order. The recorder rebuilds up to 80 disjoint pairs from the supplied formation returns. It never compares market caps or verifies the ranks.

| Group | Bucket values in order | Decision policy |
|---|---|---|
| `rank` | `501-900` | Price reviews |
| `cross` | `501-900` then `901-1300` | Price reviews, pairs across the two lists |
| `upper` | `101-500` then `501-900` | Four sessions, pairs across the two lists |
| `lower` | `901-1300` then `1301-1700` | Four sessions, pairs across the two lists |
| `recent` | `MDY` for every row, at least 100 securities | Price reviews on supplied earlier fund holdings |

For a comparable lagged MDY sample, use only holdings from public reports available before formation, require two consecutive reports and price checks, and document unverified names and weights. Do not substitute today's holdings for a historical list. Track the cost and availability of borrowing separately.

## Record one close

Start with the complete membership and schedule, 252 formation sessions and the first observed trading close in both price and return files. The commands below illustrate the interface. Replace the directory names and date with the actual inputs. The exported full-quarter example contains later prices and intentionally fails the first-day check.

```sh
python paper.py --record observed --journal journal --as-of 2026-04-01
python paper.py --verify observed --journal journal
```

Add one matching row to both quote files after each close, then run the same two commands with the new date. The recorder recomputes every earlier decision and writes a new dated JSON file. Unknown, skipped, duplicated, changed or out-of-order records cause the append to fail. Keep earlier files intact. For corrections preserve the original history and document a separate replay in a new folder.

- Each quarter starts at $10,000. No new signals are allowed in the last 22 sessions. An eligible signal enters at the next close only if both legs are available and capital permits. A missing held leg receives a 30% adverse price shock and triggers liquidation. This proxy cannot recover actual delisting returns.
- The record shows signals, approvals, entry and exit fills, reviews, the next-close exit instruction, open positions, gross dollars and balance. It includes fingerprints for the model, code and calendar, cumulative quote history and previous record. Prices are normalized to single precision before hashing to match the study inputs. Input byte changes that round to the same values may leave a record unchanged.
- To combine two groups, keep each journal separate. For the historical equal-weight comparison, compute the mean of their daily percentage returns on each date, then compound those means. To connect quarters, compound their percentage returns. The quarterly starting balances are independent.
- A valid journal checks internal consistency only. Before a future evaluation, lock the rules, code, calendar, membership sources, data checks, sample length, benchmarks and decision criteria. Preserve each day's independent time-stamped record and current quotes before observing subsequent returns. Record actual bid and ask, liquidity, borrow and rejected orders alongside the journal. A retrospective replay cannot supply this evidence.
