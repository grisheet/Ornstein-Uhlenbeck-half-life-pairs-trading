# 2027 paper operations

**Current state — inactive.** This workflow reads files and writes local research records. It has no routing or broker interface. The 2027 calendar contains 251 scheduled sessions. Confirm calendar changes with the exchange before any collection. A release change requires a documented break in the experiment.

## Roles and dates

- The existing [scanner](../forward/README.md) selects pairs and records its one-day decision. The [earlier observer](../horizon/MONITOR.md) scores its other predictions. The new model observes the same signals. None of the new scores can change the original approval.
- Each close ought to have a separate record even if it has zero opportunities. A signal on T is observed for entry on T+1, then for one- and four-session exits on T+2 and T+5. Collect both sides and loan evidence on all five following sessions for approved and rejected pairs.
- Standard signals have at least 22 sessions left in the quarter. Late signals have 6–21. Keep both windows, with only the first used for the decision. The calendar and model version are fixed. Never backfill missing forecasts or edit a committed record.
- Data procurement, source approval, secure retention and operator oversight are external. The synthetic demo does not prove execution or provider access. Run `python desk.py demo` for an in-memory six-session replay. It should return one quoted opportunity, zero positive challenger predictions, a hold decision and no authorization.

## Prepare a dated input folder

Each folder is named `YYYY-MM-DD` in the exchange's local calendar. Deliver the data files first and the manifest last. Keep the inbox, receipts and logs in private directories outside any public checkout. Run under a dedicated user with restricted file permissions. All prices and cash amounts are USD, and all returns and rates are decimal fractions.

| File | Contents |
|---|---|
| `stocks.csv` | `date,id,market_cap` for the eligible common-stock universe at the prior quarter close, at least 2,500 distinct identifiers. The scanner sorts by market value descending and breaks ties by ID. |
| `bars.csv` | `date,id,total_return,price` for every selected ID and session, including the 252 formation sessions and the current quarter through this close. Use one explicit row with blank fields for a missing observation. Use as-traded prices and total returns. Keep IDs stable across company actions. |
| `tape.json` | Array of actual closing observations for previously flagged pairs. Use `[]` when none are available. A missing record is a failed check. |
| `manifest.json` | The session, provider name, offset-aware feed timestamp and SHA-256 digests of the exact three files. The timestamp must be at or after the scheduled close and no later than ingestion. |

The following illustrates the manifest format. Replace each placeholder with the actual value. Never present generated or reconstructed prices as live quotes.

```json
{
  "session": "2027-01-04",
  "source": "<provider and feed version>",
  "as_of": "2027-01-04T21:05:00+00:00",
  "hashes": {
    "stocks.csv": "<64 hex digits>",
    "bars.csv": "<64 hex digits>",
    "tape.json": "<64 hex digits>"
  }
}
```

For each long/short pair, supply the exact fields defined in [roundtrip.py](../forward/roundtrip.py). They include `long`, `short`, `time`, `source`, `long_bid`, `long_ask`, `short_bid`, `short_ask`, all four corresponding `_size` fields in shares, and `loan`. Require both markets in the final scheduled minute, ordered quotes and nonnegative integer depths. The loan is null for missing information or an object with `time`, `source`, `status`, `shares` and `annual_rate`. Allowed statuses are `confirmed`, `denied` and `unknown`. Confirmations require an annual rate and sufficient size. Loan observations must occur within that session and no later than the quote.

The manifest detects file changes. Provider labels and local timestamps cannot authenticate a feed or certify when it became available. Validate them separately. Price discrepancies, dividends and splits require review. Archive corporate actions and terminal payouts at the source. The system does not infer them from a disappearing price.

## Scheduled use

Set up a trusted scheduler only after arranging data and retention. From this directory, the following command handles a single scheduled close.

```sh
umask 077
python watch.py /private/inbox /private/receipts
```

Create the two directories beforehand. A daily invocation at 17:15 America/New_York covers regular and early closes if the files have arrived. Use an accurate system clock. Non-session dates exit without adding a row. No scheduler is installed by these commands. Watch the process exit code and protect the JSON output, which contains the next observation checklist.

- `0` means the input was processed without a detected incident, or it was outside the calendar. The decision can still be `hold`.
- `1` indicates invalid input, a stop, a missed deadline, a mismatch, or another processing error. Investigate the error before retrying. A commit may have succeeded before a receipt write failed.
- `2` flags an operational incident such as a missed session, missing quote or unusable loan. Preserve the evidence. The day's recorded observation cannot be replaced.

The scanner and observer stage their records separately in memory. One SQLite transaction commits both along with the new forecasts, file metadata and a chained digest in `journal/paper.sqlite`. A repeated worker run verifies the same close and cannot append a duplicate. One committed but unconfirmed current close can have its receipt recovered by a retry. It will reuse the original saved record. A changed or missing earlier receipt requires an investigation. Use a separately administered append-only or versioned store for the dated receipts. Local checksums cannot prevent a privileged rewrite of both stores.

For a manual status check use the last trusted receipt value. The command opens the journal read-only and checks that receipt is in its history.

```sh
python desk.py status --mode paper --anchor "$LAST_RECEIPT"
```

For a fully manual collection, `python desk.py ingest /private/inbox/YYYY-MM-DD --mode paper --anchor genesis` initializes the first close. Supply the exact prior digest instead of `genesis` afterward. This path returns a receipt to store independently. Use a single collection method per journal. For historical work, `--mode replay` keeps a separate `journal/replay.sqlite`, and also accepts `panel.npz` in place of the stock and bar files. Replay panels follow [the scanner schema](../forward/scanner.py). Use one calendar year per journal.

## Stop and reconcile

1. Pause the scheduler and create `journal/STOP`. The stop blocks new closes. Status remains readable. Preserve the database, input files, logs and receipts before investigating.
2. Check session dates, structural file checksums and the most recent externally retained receipt. Check for an incomplete upload, a restated historical value, quote timestamps, crossed prices, thin displayed size, unavailable borrow and company actions. A daily quote check uses displayed prices, 10 bp per traded dollar and actual calendar days divided by 360 for loan carry.
3. If no close was committed and the valid time window remains, review the corrected source, document the incident and resume after lifting the stop. A missed period stays missed. A known bad committed observation invalidates claims based on that run. Keep the original evidence and perform any corrected research as a separate replay.
4. At year end, apply [all review conditions](FORWARD.md). The test requires complete primary quote coverage, even for rejected signals. A priced lot uses one isolated $100,000 sizing calculation. The mean of those lots is not a portfolio return. Even a clean full year only qualifies for additional independent review. `capital_authorized` is always false.

## Release 1.0 controls

The recorder checks all 51 entries in `RUNTIME.sha256` before the first close and on later invocations. Each previous external receipt must match the journal digest, software version and source manifest fingerprint. The release supersedes development builds. Never mix old rehearsal files with prospective observations. Hold the tagged release and receipt copies under separate administration. The model and threshold values are unchanged.
