# Local forecast journal

This is a historical decision recorder for a preselected pair. It has no broker connection and does not place trades. It uses the research calendar through December 11, 2026 and frozen models. It cannot validate a source's timestamps or establish a forward track record from historical packets.

## Synthetic example

Run these commands inside the study directory after installing the dependencies. The first command generates an artificial pair. The second saves its forecast. The last two commands supply new observations separately and score the forecast.

```sh
mkdir -p runs
python example.py review > runs/decision.json
python paper.py runs/decision.json --record --database runs/demo.sqlite
python example.py review --outcome > runs/outcome.json
python settle.py runs/outcome.json --database runs/demo.sqlite
python settle.py --database runs/demo.sqlite
```

To try the early model, use `signal` in both example commands. If the same pair, signal date and phase have already been recorded, a second insertion fails. Use a fresh demo file to repeat the example. Without `--record` the forecast command only prints its result. The default database is `journal/shadow.sqlite`. Keep it private.

## Decision packet

- Supply a stable `pair` identifier, `signal` date, `as_of` date and `phase` of `signal` or `review`.
- Supply `dates` as consecutive exchange sessions in YYYY-MM-DD format, oldest first. The signal must be the 252nd record. A review has exactly one additional record.
- `long` and `short` are daily simple total returns as decimals in laggard and leader order. `market` is the eligible-universe average daily log return, following the formation rules of the selected group. Each series must have the same length as the dates.
- `prices` contains two positive nominal prices at the decision close in long, short order. Do not provide future prices in this packet.

The program verifies date alignment, orientation, finite data, half-life and deviation. It does not perform quarterly stock ranking, pair admission, signal crossing or cooldown checks. A candidate has passed the return screen. The portfolio's separate position-sizing, concurrency, stock loan and execution checks still matter.

The record includes a UTC recording time, model and input fingerprints, expected equal-dollar return, flags and screen decision. The application refuses duplicate keys. SQLite files are editable outside the application. The timestamp and fingerprints are local audit aids.

## Outcome packet

Use the same `pair`, `signal`, `phase` and `input_hash` as the saved forecast. Supply the exact next two sessions for `signal` or five sessions for `review` in `dates`. Each row of `marks` contains long return, short return, long closing price and short closing price. Use JSON `null` for unavailable values. Keep every date in the sequence.

The first mark is the entry close. Only later returns count toward profit. A missing entry cancels the paper fill. Missing held marks use the study's adverse exit assumption. The journal reports the hypothetical equal-dollar result including ordinary costs, even for exclusions, to assess forecast error without selecting only winners. It does not represent a whole-share portfolio trade. Results are grouped by phase and screen, with counts of pending and resolved outcomes available from records and resolved columns. Settlement cannot overwrite a forecast or prior outcome. Store original packets yourself alongside the journal if an external audit is required.
