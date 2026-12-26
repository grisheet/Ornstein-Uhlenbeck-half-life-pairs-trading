# Paper forecast observer

This optional companion measures how accurately the formulas predict price movements in the [existing scanner](../forward/README.md). It reads the scanner's SQLite journal in read-only mode. It cannot approve a trade, submit an order, modify the scanner or obtain market data. **No prospective results have been recorded here.**

## What is fixed for 2027

The observer accepts the same 800 ranked stocks and calendar as the scanner. The original window spans signals with at least 22 sessions remaining in the quarter. The late window has 6–21. The observer includes all signals, whether approved or rejected. It examines them separately in the two windows.

- At the close it records four predictions of the long-minus-short log move between T+1 and T+5. These are the raw OU change, that change multiplied by 0.1079832, a historical mean of 0.00142167, and zero. Full precision is in [frozen.json](reference/frozen.json). The 2025 parameters stay fixed through 2027. The separate 2024 coefficients are for historical checks only.
- It also records three estimates of net payoff. The old one-day estimate is retained as a comparison to the four-day estimate and its reduced version. The target for all three is the same equal-dollar, four-session hypothetical net after the existing normal charges.
- The primary question is whether the adjusted move beats **both** zero and the earlier average on complete original-window signals. Mean squared error measures this in decimal return units squared, where lower is better. Other comparisons and later signals are descriptive. Do not select trades or revise these formulas in response to interim results.
- No missing price contributes a zero prediction error by default. For a canceled order the net payoff is zero, and a held price gap uses the scanner's adverse convention. Neither contributes a log change. Unsettled records are excluded from the errors. An overdue count flags records still pending at or after T+5. A later snapshot in the same quarter can resolve a pending record when the scanner has observed its result. Gaps at the quarter boundary may remain pending indefinitely.
- Report missed dates, missed signals, cancellations, complete observations and errors together. A year of clustered signals can be very small. The summary makes no significance or trading claim. Improving an error score does not establish portfolio profit or execution quality.

## Run a local demonstration

Use a fresh copy and install the dependencies in [the study instructions](README.md#reproduce). From the `horizon` folder run the following shell commands. The example creates six artificial sessions in a replay database. Keep the generated files private.

```sh
python ../forward/demo.py
for i in 1 2 3 4 5 6
do
  panel="../forward/private/demo/$i.npz"
  python ../forward/journal.py --replay "$panel" || exit 1
  python monitor.py --replay "$panel" || exit 1
done
python monitor.py --replay
```

There should be one original-window signal, zero approvals and one complete observation. An empty group shows null for its errors. Keep replay and paper databases separate.

## Record a real paper session

First follow the existing scanner instructions, including its quote and borrow observations. Immediately after the scanner records the close, use its same dated snapshot with `python monitor.py /path/to/snapshot.npz`. Use `python monitor.py` alone for the summary. A paper observation must be recorded after the scanner, after the close and before the next open in 2027. On the last scheduled day the scanner uses its own 12-hour closing window. There is no clock override in the command line.

The default scanner journal is `../forward/private/paper.sqlite`. The observer records in `journal/paper.sqlite`. For replay, both filenames become `replay.sqlite`. The `--scanner` and `--database` options select a different source and destination. Use separate files. The local application checks the source record prefix, scanner version, observer code, frozen parameters, supplied snapshot and date ordering on append. It will not backfill a missed decision or recalculate an earlier prediction. These checks can detect accidental changes. They do not independently certify the system clock, data vendor or receipt times.

## Verification

The private replay can run `python monitor_check.py` to refit and compare both sets of static coefficients. With the separate annual research cache, `python monitor_check.py /path/to/midcap` builds the scanner and observer day by day in memory. The 252 sessions of 2024 produced 46 original and nine later signals. The scanner approved one and two respectively. All 55 forecast records, four-session payoffs and price changes agreed with the earlier batch calculation within 1e−10. This is an integration check on already studied data.

This is not financial advice.
