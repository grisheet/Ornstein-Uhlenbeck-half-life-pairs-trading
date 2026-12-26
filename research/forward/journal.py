"""Local append-only application for daily paper observations. Never places orders."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from math import isfinite

import pandas as pd

from scanner import (
    ROOT,
    ENTRY,
    CALENDAR,
    MODEL,
    CLOCK,
    DATES,
    Panel,
    require,
    sessions,
    scan,
    outcome,
)


from core import digest
import roundtrip


def version():
    files = [
        CALENDAR,
        MODEL,
        ROOT / "scanner.py",
        ROOT / "journal.py",
        ROOT / "roundtrip.py",
        ROOT / "prepare.py",
        ENTRY / "portfolio.py",
        *(ENTRY / k for k in ("early.py", "forecast.py", "settle.py")),
        ROOT.parent / "transfer/assemble.py",
        ROOT.parent / "midcap/payoff/src/formation.py",
    ]
    return json.dumps({p.name: digest(p) for p in files}, sort_keys=True)


def timestamp(value):
    t = pd.Timestamp(value)
    require(t.tzinfo is not None, "Timestamp requires UTC offset")
    return t.tz_convert("UTC")


def check_clock(day, received):
    require(day.year == 2027, "Prospective observations start in 2027")
    ix = DATES.get_loc(day)
    closing_time = CLOCK.at[day, "close"]
    end = (
        CLOCK.open.iloc[ix + 1]
        if ix + 1 < len(DATES)
        else closing_time + pd.Timedelta(hours=12)
    )
    require(
        closing_time <= received < end,
        "Only the latest completed session before next open qualifies",
    )


def check_quotes(day, due, quotes):
    """Optional observations of spreads and borrow terms. No modeled fills."""
    require(type(quotes) is list, "Expected list of observations")
    awaiting = {(r["long"], r["short"]) for r in due}
    result = []
    for q in quotes:
        require(
            set(q)
            == {
                "long",
                "short",
                "time",
                "loan_time",
                "long_bid",
                "long_ask",
                "short_bid",
                "short_ask",
                "available_shares",
                "annual_rate",
                "source",
            },
            "Unexpected quote fields",
        )
        key = (q["long"], q["short"])
        require(key in awaiting, "Unknown or duplicate pair")
        awaiting.remove(key)
        at = timestamp(q["time"])
        end = CLOCK.at[day, "close"]
        require(
            end - pd.Timedelta(minutes=1) <= at <= end
            and CLOCK.at[day, "open"] <= timestamp(q["loan_time"]) <= at,
            "Stale or future observation",
        )
        require(
            type(q["source"]) is str and q["source"].strip(), "Missing quote source"
        )
        require(
            type(q["available_shares"]) is int
            and q["available_shares"] >= 0
            and type(q["annual_rate"]) in [int, float]
            and isfinite(q["annual_rate"])
            and q["annual_rate"] >= 0,
            "Bad stock loan",
        )
        for prefix in ["long", "short"]:
            bid, ask = q[prefix + "_bid"], q[prefix + "_ask"]
            require(
                all(type(x) in [int, float] and isfinite(x) for x in (bid, ask))
                and 0 < bid <= ask,
                "Crossed or invalid quote",
            )
        result.append(q)
    return result


def append(conn, panel, quotes, mode, received, tape=None):
    require(not quotes or tape is None, "Use either basic quotes or full tape")
    day = panel.dates[-1]
    date = str(day.date())
    quarter = str(day.to_period("Q"))
    require(mode in ("replay", "paper"), "Bad mode")
    _, calendar = sessions(day)
    require(
        type(quotes) is list and all(type(q) is dict for q in quotes),
        "Invalid quote list",
    )
    if mode == "paper":
        check_clock(day, received)
        require(
            not any(s.startswith("SIM") and s[3:].isdigit() for s in panel.names),
            "Demo identifiers in paper mode",
        )
        require(
            all(q.get("source") != "synthetic" for q in quotes),
            "Demo observations in paper mode",
        )
    new = scan(panel)
    stamp = version()
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""CREATE TABLE IF NOT EXISTS snapshots(
            day TEXT PRIMARY KEY, quarter TEXT, mode TEXT, received TEXT, version TEXT,
            n INTEGER, prefix TEXT, record TEXT)""")
        prev = conn.execute(
            "SELECT day,quarter,mode,version,n,prefix FROM snapshots ORDER BY day DESC LIMIT 1"
        ).fetchone()
        if prev:
            last, q, kind, v, n, h = prev
            require(kind == mode, "Keep replay and paper records separate")
            require(v == stamp, "Code, calendar or model changed")
            require(last < date, "Duplicate or out-of-order snapshot")
            if q == quarter:
                require(
                    panel.prefix(n) == h,
                    "Previously supplied prices, ranks or returns changed",
                )
        prior = {
            r[0]: json.loads(r[1])
            for r in conn.execute(
                "SELECT day,record FROM snapshots WHERE quarter=?", (quarter,)
            )
        }
        # Past opportunities that were never captured are visible, but cannot enter the forecast record.
        missed = [
            e for e in new["events"] if e["signal"] != date and e["signal"] not in prior
        ]
        today = [e for e in new["events"] if e["signal"] == date]
        earlier = [e for e in new["events"] if e["signal"] in prior]
        require(
            earlier == [e for d in sorted(prior) for e in prior[d]["signals"]],
            "Earlier decisions changed",
        )
        previous = str(panel.dates[-2].date())
        due = prior.get(previous, {}).get("signals", [])
        checked = check_quotes(day, due, quotes)
        observations = roundtrip.validate(
            day, earlier, [] if tape is None else tape, mode
        )
        book = {
            (d, q["long"], q["short"]): q
            for d, stored in prior.items()
            for q in stored["tape"]
        }
        book.update({(date, q["long"], q["short"]): q for q in observations})
        tomorrow = (
            roundtrip.checklist(earlier + today, DATES[DATES.get_loc(day) + 1])
            if day < DATES[-1]
            else []
        )
        done = {
            (v["signal"], v["rank"], v["holding"])
            for d in prior.values()
            for v in d["settled"]
        }
        completed = []
        for e in earlier:
            for holding in (1, 4):
                if (e["signal"], e["rank"], holding) in done:
                    continue
                result = outcome(panel, e, holding)
                if result:
                    completed.append(
                        dict(
                            signal=e["signal"],
                            rank=e["rank"],
                            quote_test=roundtrip.price(panel, e, holding, book),
                            **result,
                        )
                    )
        record = dict(
            day=date,
            mode=mode,
            received=received.isoformat(),
            usable=new["usable"],
            pairs=new["pairs"],
            signals=today,
            missing_days_in_quarter=[
                str(d.date())
                for d in calendar
                if d < day and str(d.date()) not in prior
            ],
            missed_signals_in_quarter=len(missed),
            entry_checks_due=len(due),
            quotes=checked,
            tape=observations,
            next_observations=tomorrow,
            settled=completed,
        )
        conn.execute(
            "INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?)",
            (
                date,
                quarter,
                mode,
                record["received"],
                stamp,
                len(panel.dates),
                panel.prefix(len(panel.dates)),
                json.dumps(record, allow_nan=False),
            ),
        )
    return record


def summary(conn):
    records = [
        json.loads(row[0])
        for row in conn.execute("SELECT record FROM snapshots ORDER BY day")
    ]
    require(records, "No observations")
    last = {pd.Timestamp(r["day"]).to_period("Q"): r for r in records}
    signals = {(s["signal"], s["rank"]): s for r in records for s in r["signals"]}
    settled = [v for r in records for v in r["settled"]]
    quotes = [q for r in records for q in r["quotes"]]
    observed = {
        (q["long"], q["short"], str(timestamp(q["time"]).date())) for q in quotes
    }
    tape = [q for r in records for q in r.get("tape", [])]
    observed.update(
        (q["long"], q["short"], str(timestamp(q["time"]).date())) for q in tape
    )
    due = [s for s in signals.values() if s["signal"] < records[-1]["day"]]
    missing = sum(
        (s["long"], s["short"], str(DATES[DATES.get_loc(s["signal"]) + 1].date()))
        not in observed
        for s in due
    )
    due_keys = {
        (s["long"], s["short"], str(DATES[DATES.get_loc(s["signal"]) + 1].date()))
        for s in due
    }
    new_entries = [
        q
        for q in tape
        if (q["long"], q["short"], str(timestamp(q["time"]).date())) in due_keys
    ]
    groups = []
    for window in ["standard", "late"]:
        for approved in [True, False]:
            matches = {
                k
                for k, s in signals.items()
                if s["window"] == window and s["approved"] == approved
            }
            for holding in [1, 4]:
                outcomes = [
                    v
                    for v in settled
                    if (v["signal"], v["rank"]) in matches and v["holding"] == holding
                ]
                groups.append(
                    dict(
                        window=window,
                        approved=approved,
                        holding=holding,
                        signals=len(matches),
                        settled=len(outcomes),
                        **roundtrip.summarize(outcomes),
                        pending=len(matches) - len(outcomes),
                        canceled=sum(v["status"] == "canceled" for v in outcomes),
                        gaps=sum(v["status"] == "gap" for v in outcomes),
                        mean_hypothetical_net=sum(v["net"] for v in outcomes)
                        / len(outcomes)
                        if outcomes
                        else None,
                    )
                )
    first = pd.Timestamp(records[0]["day"])
    start = (
        sessions(first)[1][0]
        if records[0]["mode"] == "replay"
        else pd.Timestamp("2027-01-01")
    )
    expected = DATES[(DATES >= start) & (DATES <= pd.Timestamp(records[-1]["day"]))]
    return dict(
        mode=records[0]["mode"],
        through=records[-1]["day"],
        snapshots=len(records),
        missing_sessions=len(expected) - len(records),
        known_missed_signals=sum(r["missed_signals_in_quarter"] for r in last.values()),
        signals=len(signals),
        entry_quotes_due=len(due),
        missing_quotes=missing,
        zero_stock_loan=sum(q["available_shares"] == 0 for q in quotes)
        + sum(
            q["loan"] is not None
            and q["loan"]["status"] != "unknown"
            and q["loan"]["shares"] == 0
            for q in new_entries
        ),
        full_entry_quotes=len(new_entries),
        next_observations=records[-1].get("next_observations", []),
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", nargs="?", type=Path, help="Omit for summary")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--quotes", type=Path)
    data.add_argument(
        "--tape", type=Path, help="Same-day bid, ask, sizes and loan observations"
    )
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    mode = "replay" if args.replay else "paper"
    db = args.database or ROOT / "private" / (mode + ".sqlite")
    if args.snapshot is None:
        require(
            db.is_file() and not args.quotes and not args.tape,
            "Provide an existing journal to summarize",
        )
        with closing(sqlite3.connect(db)) as conn:
            result = summary(conn)
            require(result["mode"] == mode, "Wrong journal mode")
    else:
        panel = Panel.read(args.snapshot)
        quotes = json.loads(args.quotes.read_text()) if args.quotes else []
        tape = json.loads(args.tape.read_text()) if args.tape else None
        if args.tape:
            require(isinstance(tape, list), "Expect a list of observations")
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db)) as conn:
            result = append(
                conn, panel, quotes, mode, pd.Timestamp.now(tz="UTC"), tape=tape
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
