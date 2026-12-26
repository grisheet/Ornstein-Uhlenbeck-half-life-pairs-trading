# Forward paper journal · 2027

The scanner records a daily decision for every detected pair in one stock group. It includes rejected opportunities, days without signals and missing quote data. It has no connection to a broker or data provider. **No prospective performance has been collected.** This is local research software. It cannot place orders.

## What is locked

The experiment follows the group crossing rank 2,100 from Study 08. That group was selected after reviewing past results. It is exploratory. The earlier one-session forecast and zero approval threshold stay fixed. The 2025 and 2026 parameter sets are identical. Paper mode extends that model through 2027 with no refitting. The comparison holds for four sessions using the same selection rule. The first window requires 22 sessions left in the quarter. The separate later window has 6–21. A 22-session cooldown spans both windows within each quarter.

Each day, the scanner reconstructs up to 80 disjoint pairs from the quarter's original 800 stocks. It uses 252 prior sessions at formation and replays the detector through the supplied close. Both stocks need usable histories. Their relative price must cross the original two-standard-deviation threshold and stay below 3.5, with an estimated half-life of 2 to 60 sessions. The forecast uses information available through that day's close. Every signal gets a one-session and a four-session hypothetical outcome after the relevant marks arrive.

The journal measures forecast quality at equal dollars per leg. The hypothetical calculation buys the laggard and shorts the leader at the next close, charges 0.10% on each dollar traded plus 2% annual borrowing and uses daily total returns. A missing entry cancels the pair. A missing held price assumes a 30% loss on the affected leg and ends the position. A positive forecast does not establish that a short was available, a risk budget permitted a position or either leg filled. The averages exclude pending results and include cancellations at zero. They are per-signal averages. They cannot be added together to calculate portfolio performance.

The journal now also records a **whole-share quote check** for every sized opportunity, including exclusions. This leaves the forecast, selection rule and equal-dollar series unchanged. The new check uses an isolated $100,000 account per signal to set quantities before seeing any later quote. It applies the earlier 5% gross limit per pair, 0.1% estimated daily risk budget, 1% pair imbalance limit and reserved net and beta limits. It does not combine concurrent trades. The sizing field indicates whether a lot fits. The separate approved flag indicates whether the profit forecast is positive.

An optional [forecast observer](../horizon/MONITOR.md) reads the scanner journal after the close to compare the original and adjusted OU move estimates. It records all signals in its own database. The scanner and approval threshold stay unchanged.

## Try a synthetic example

Use Python 3.12 and keep the sibling directories in place. Run from the `forward` folder in a fresh copy.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
python journal.py --replay private/demo/1.npz
python journal.py --replay private/demo/2.npz --tape private/demo/tape-2.json
python journal.py --replay private/demo/3.npz --tape private/demo/tape-3.json
python journal.py --replay private/demo/4.npz --tape private/demo/tape-4.json
python journal.py --replay private/demo/5.npz --tape private/demo/tape-5.json
python journal.py --replay private/demo/6.npz --tape private/demo/tape-6.json
python journal.py --replay
```

This generates six artificial closing snapshots. Expect one rejected signal on the first day, an entry observation on day two and simulated results for the rejected opportunity on days three and six. The example includes weekend borrowing. Both horizons should have one priced result in the rejected group. The separate quotes.json file illustrates the older basic format with zero loan availability. Repeats refuse to overwrite demo files or previously recorded days. A separate replay can use `--database private/another.sqlite` on each journal command.

## Supply an actual day

1. Supply a point-in-time CSV of eligible US common stocks on the last session of the previous quarter. The header is `date,id,market_cap`. Provide one row per security with its stable identifier and positive market value in consistent units. Use fixed-width numeric IDs if a numeric tie-break is needed. The importer sorts descending by value then ascending by text ID and takes ranks 1,701–2,500. Use original membership including later delistings. The code checks dates and counts. It cannot verify a vendor's coverage or eligibility.
2. Supply a CSV with header `date,id,total_return,price`. For each selected security include every session from the 252 days before quarter start through the decision close. Use YYYY-MM-DD for dates, simple daily total returns as decimals and unadjusted closing prices for quotes. Leave an unavailable value blank while retaining its row. Do not forward-fill. The importer ignores securities outside the selected group and rejects missing, extra or duplicate rows within it.
3. Create a fresh snapshot each day and submit it after the market closes and before the following open. Use the actual date and filenames. For example, for the first expected session of 2027 the prior quarter snapshot is dated 2026-12-31.

```sh
python prepare.py 2027-01-04 private/stocks.csv private/bars.csv private/20270104.npz
python journal.py private/20270104.npz
python journal.py
```

## Record both sides of a trade

Read the `next_observations` list after each submission. It provides the next scheduled date, security IDs, side, share counts and whether the observation is needed for entry, ongoing borrowing or exit. Capture rejected candidates too. On each of the next five sessions, attach `--tape private/today.json` to that day's journal command. Supply a list of synchronized observations for the pairs due. The following record is invented for illustration.

```json
[{
  "long": "STOCK-A", "short": "STOCK-B",
  "time": "2027-01-05T20:59:40Z", "source": "synthetic",
  "long_bid": 32.01, "long_ask": 32.03, "long_bid_size": 300, "long_ask_size": 400,
  "short_bid": 46.03, "short_ask": 46.07, "short_bid_size": 250, "short_ask_size": 200,
  "loan": {
    "time": "2027-01-05T20:15:00Z", "source": "synthetic",
    "status": "confirmed", "shares": 100, "annual_rate": 0.045
  }
}]
```

- Use one time zone aware timestamp in the final minute of the session. Sizes are shares. The loan observation must be from the same session by the quote time. Use confirmed only for documented availability at entry or continuing borrowing during the hold. Other statuses are denied and unknown. Use JSON null for an absent loan or an unknown rate on an unconfirmed loan. Keep underlying records. A daily loan entry is unnecessary on the final exit.
- The entry check buys the laggard at its ask and shorts the leader at its bid. The exit sells the long at its bid and buys back the short at its ask. Both require enough displayed shares for the whole lot. The one-session exit also supplies a carry observation for the four-session test. Price checks cannot establish actual fills.
- The simulation adds a conservative 10 basis points per dollar traded on top of the observed spread. Borrowing uses the quoted short midpoint, confirmed annual rate and actual calendar days divided by 360. The full spread cost is already embedded in the quoted transactions. Each result includes the hypothetical midpoint gain, spread cost, gross result at the quoted sides, fees, borrowing, net dollars and net return on opening gross value.
- Missing records, inadequate size and failed borrowing checks leave the result unpriced. A discrepancy above one basis point between the nominal price change and total return or a quote midpoint over 5% from the close requires review. Corporate actions or stale prices may cause these differences. The journal records the first blocking reason. It never infers a fill from a later data point.
- Read `quote_status` and `priced` alongside `mean_priced_fraction`. That mean covers fully priced opportunities only. The subset can be biased, especially if adverse exits are missing. A loan interruption after entry can cause losses that remain unknown. Never treat missing outcomes as zero or rely on this mean as portfolio performance.

## Basic entry records

Use one format per submission. The older entry-only format does not supply enough information to price either holding period. On a day immediately following a signal, add `--quotes private/quotes.json` to the submission command if observations are available. Include approved and rejected opportunities. A missing quote stays missing. The application accepts a JSON list with at most one item per pair, using the prior record's long and short identifiers. This illustrates the fields with invented numbers.

```json
[{
  "long": "STOCK-A", "short": "STOCK-B",
  "time": "2027-01-05T20:59:40Z", "loan_time": "2027-01-05T19:50:00Z",
  "long_bid": 32.01, "long_ask": 32.03,
  "short_bid": 46.03, "short_ask": 46.07,
  "available_shares": 0, "annual_rate": 0.07, "source": "synthetic"
}]
```

Use one synchronized observation from the final minute through the scheduled close. The stock loan observation must be from the same session at or before that quote. Include time zone offsets. Rates are annual decimals and availability is an integer share count. Use the actual source name. The paper command rejects the demo identifiers and synthetic source. Observations are saved for audit. The figures do not change the hypothetical pricing assumptions. Use the full format for depth and borrowing checks. A verified execution record would still need independent timestamps, actual fills and charges.

## Audit and limits

- `python journal.py` summarizes the local paper database through the last stored snapshot. `--replay` uses a different database and allows historical sessions from 2024 through 2027. Paper mode uses the host clock and accepts 2027 only. The final session closes for submissions 12 hours later. No background collection is scheduled.
- Start a fresh journal with this version. Summary mode can read older records and labels their settled quote checks as legacy records. The version check prevents appending new observations to an older journal.
- Records are stored in `private/`. Each daily insert checks the prior quarter-to-date history, rank list and model, calendar and code fingerprints. Within a quarter, revised past prices and returns are rejected. A failed submission rolls back. The application prevents mixed modes, duplicate days and out-of-order submissions. The files are editable outside the program. Keep the original vendor packets, timestamps and local database private.
- A missed day is never inserted retroactively as a paper forecast. Later observations can still settle a previously recorded forecast. Missing days count through the last snapshot. Missed signal counts cover only windows reconstructed from received data. An unobserved quarter or a missing tail can contain unknown signals. Pending outcomes remain pending if a quarter ends without enough data.
- `sessions.csv` is the XNYS schedule from `exchange_calendars` 4.13.4 for 2022–2027, with UTC opens and closes. Session dates agree with the earlier archive over the common interval through December 11, 2026. Check for unscheduled closures or changed hours before relying on planned dates. The schedule is static.
- The optional `python historical.py /path/to/midcap` check requires the earlier private annual cache and the Study 08 private replay results. Running it for 2024 processed all 252 sessions and reproduced 46 original and nine later signals. Three passed the profit screen. Forecasts and equal-dollar one-session outcomes matched the saved calculations within 0.0000000001. All 55 entry quote checks lacked data. This verifies implementation consistency on previously studied prices. It provides no new profitability evidence.

This is not financial advice.
