"""Observe forecasts independently, after the existing scanner records a close."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
import pandas as pd
from foundation import ROOT, REF, require, digest, features, benchmark, score
from measurement import expected
from calibration import check_calibration

FORWARD = ROOT.parent / "forward"
sys.path.insert(0, str(FORWARD))
from scanner import Panel, DATES, scan, outcome  # noqa:E402
from journal import version, check_clock, timestamp  # noqa:E402

FROZEN = REF / "frozen.json"


def configuration():
    check_calibration()
    require(
        digest(FROZEN) == (ROOT / "FROZEN.sha256").read_text().split()[0],
        "Frozen fits changed",
    )
    extras = [
        FROZEN,
        ROOT / "monitor.py",
        ROOT / "foundation.py",
        ROOT / "measurement.py",
    ]
    return json.dumps(
        {p.name: digest(p) for p in extras} | {"scanner": version()}, sort_keys=True
    )


def forecast_today(panel, today):
    """Only given the panel ending at the signal close. Include every approval and rejection."""
    if not today:
        return []
    day = panel.dates[-1]
    year = str(min(day.year, 2025))
    params = json.loads(FROZEN.read_text())[year]
    market, _ = benchmark(panel.returns, panel.prices)
    rows = []
    for e in today:
        require(e["signal"] == str(day.date()), "Cannot backfill a missing decision")
        cols = pd.Index(panel.names).get_indexer([e["long"], e["short"]])
        require(cols.min() >= 0 and cols[0] != cols[1], "Missing pair")
        x = features(
            panel.returns[-252:, cols][None],
            market[None, -252:],
            panel.prices[-1, cols][None],
        )
        net = {
            name: float(score(model, x)[0]) for name, model in params["models"].items()
        }
        require(
            abs(net["one"] - e["expected"]) < 1e-12
            and e["approved"] == (e["expected"] > 0),
            "Prior forecast changed",
        )
        raw = float(expected(x.gap.iat[0], np.exp(x.speed.iat[0]))[1])
        movement = dict(
            raw=raw, scaled=raw * params["factor"], prior=params["prior"], zero=0.0
        )
        keys = {
            k: e[k] for k in ("signal", "rank", "window", "long", "short", "approved")
        }
        rows.append(dict(**keys, fit=year, net=net, movement=movement))
    return rows


def key(event):
    return event["signal"], event["rank"]


def resolve(panel, record, out):
    """Keep net labels on gaps and cancellations. Only complete marks can score log moves."""
    actual = outcome(panel, record, 4)
    require(
        actual is not None and all(v == out.get(k) for k, v in actual.items()),
        "Changed settlement",
    )
    change = None
    if actual["status"] == "filled":
        i = panel.dates.get_loc(pd.Timestamp(record["signal"]))
        j = pd.Index(panel.names).get_indexer([record["long"], record["short"]])
        log = np.log1p(panel.returns[i + 2 : i + 6, j].astype(float))
        require(
            log.shape == (4, 2) and np.isfinite(log).all(), "Invalid held observations"
        )
        change = float((log[:, 0] - log[:, 1]).sum())
    return dict(signal=record["signal"], rank=record["rank"], change=change, **actual)


def history(source, mode):
    """A prefix of the scanner log binds observations to a single, unchanged source."""
    rows = source.execute(
        "SELECT day,quarter,mode,received,version,n,prefix,record FROM snapshots ORDER BY day"
    ).fetchall()
    require(rows, "Empty scanner journal")
    stamp = version()
    trail = sha256()
    records = {}
    for day, q, kind, at, v, n, h, raw in rows:
        require(kind == mode and v == stamp, "Scanner mode or version changed")
        d = json.loads(raw)
        require(
            (d["day"], d["mode"], d["received"]) == (day, kind, at)
            and str(pd.Timestamp(day).to_period("Q")) == q,
            "Invalid source record",
        )
        if mode == "paper":
            check_clock(pd.Timestamp(day), timestamp(at))
        trail.update(json.dumps([day, q, kind, at, n, h, raw]).encode())
        records[day] = (trail.hexdigest(), d)
    return records, rows[-1][5:7]


def prior(dest, mode, stamp):
    if not dest.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'"
    ).fetchone():
        return []
    out = []
    for day, kind, version_id, record in dest.execute(
        "SELECT day,mode,version,record FROM observations ORDER BY day"
    ):
        require(
            kind == mode and version_id == stamp, "Observer mode or version changed"
        )
        row = json.loads(record)
        require((day, kind) == (row["day"], row["mode"]), "Invalid observer record")
        out.append(row)
    return out


def append(source, dest, panel, mode, received):
    require(mode in {"replay", "paper"}, "Specify paper or replay")
    require(source is not dest, "Use a separate observer database")
    panel.validate()
    now = panel.dates[-1]
    day = str(now.date())
    if mode == "paper":
        check_clock(now, received)
    records, (n, h) = history(source, mode)
    require(day == next(reversed(records)), "Use the latest scanner close")
    require(n == len(panel.dates) and h == panel.prefix(n), "Different input snapshot")
    chain, current = records[day]
    if mode == "paper":
        require(timestamp(current["received"]) <= received, "Observer precedes scanner")
    detected = scan(panel)["events"]
    today = [r for r in detected if r["signal"] == day]
    require(today == current["signals"], "Scanner decision mismatch")
    forecasts = forecast_today(panel, today)
    stamp = configuration()
    with dest:
        dest.execute("BEGIN IMMEDIATE")
        dest.execute(
            "CREATE TABLE IF NOT EXISTS observations(day TEXT PRIMARY KEY,mode TEXT,version TEXT,record TEXT)"
        )
        past = prior(dest, mode, stamp)
        if past:
            last = past[-1]
            require(last["day"] < day, "Duplicate or earlier observation")
            require(
                last["day"] in records and last["chain"] == records[last["day"]][0],
                "Scanner history changed",
            )
        tracked = {item["day"] for item in past} | {day}
        known = {key(e): e for item in past for e in item["forecasts"]}
        done = {key(x) for item in past for x in item["outcomes"]}
        quarter = now.to_period("Q")
        settled = []
        # A missed observation may settle later from the same quarter, never create a past forecast.
        complete = {
            key(o): o
            for date, (_, d) in records.items()
            if pd.Timestamp(date).to_period("Q") == quarter
            for o in d["settled"]
            if o["holding"] == 4
        }
        for k, item in known.items():
            if k not in done and k in complete:
                settled.append(resolve(panel, item, complete[k]))
        missed = sum(
            len(d["signals"]) for date, (_, d) in records.items() if date not in tracked
        )
        last_by_q = {
            str(pd.Timestamp(date).to_period("Q")): d
            for date, (_, d) in records.items()
        }
        result = dict(
            day=day,
            mode=mode,
            received=received.isoformat(),
            chain=chain,
            forecasts=forecasts,
            outcomes=settled,
            scanner_days=len(records),
            first_scanner_day=next(iter(records)),
            missed_observer_signals=missed,
            missed_scanner_signals=sum(
                v["missed_signals_in_quarter"] for v in last_by_q.values()
            ),
        )
        dest.execute(
            "INSERT INTO observations VALUES(?,?,?,?)",
            (day, mode, stamp, json.dumps(result, allow_nan=False)),
        )
    return result


def report(dest, mode):
    rows = prior(dest, mode, configuration())
    require(rows, "Empty observation history")
    first = pd.Timestamp(rows[0]["first_scanner_day"])
    start = (
        pd.Timestamp("2027-01-01")
        if mode == "paper"
        else first.to_period("Q").start_time
    )
    last = rows[-1]
    days = DATES[(DATES >= start) & (DATES <= pd.Timestamp(last["day"]))]
    forecasts = {key(e): e for row in rows for e in row["forecasts"]}
    finished = {key(o): o for row in rows for o in row["outcomes"]}
    require(
        len(forecasts) == sum(len(r["forecasts"]) for r in rows)
        and len(finished) == sum(len(r["outcomes"]) for r in rows)
        and finished.keys() <= forecasts.keys(),
        "Duplicate or unpaired events",
    )
    groups = []
    for window in ["standard", "late"]:
        ids = [k for k, e in forecasts.items() if e["window"] == window]
        ready = [k for k in ids if k in finished]
        valid = [k for k in ready if finished[k]["change"] is not None]

        def mse(indices, kind, field, methods):
            return {
                m: float(
                    np.mean(
                        [
                            (forecasts[k][kind][m] - finished[k][field]) ** 2
                            for k in indices
                        ]
                    )
                )
                if indices
                else None
                for m in methods
            }

        groups.append(
            dict(
                window=window,
                signals=len(ids),
                approved=sum(forecasts[k]["approved"] for k in ids),
                pending=len(ids) - len(ready),
                overdue=sum(
                    DATES.get_loc(pd.Timestamp(k[0])) + 5
                    <= DATES.get_loc(pd.Timestamp(last["day"]))
                    for k in ids
                    if k not in finished
                ),
                settled=len(ready),
                complete=len(valid),
                gaps=sum(finished[k]["status"] == "gap" for k in ready),
                canceled=sum(finished[k]["status"] == "canceled" for k in ready),
                movement_mse=mse(
                    valid, "movement", "change", ["raw", "scaled", "prior", "zero"]
                ),
                payoff_mse=mse(ready, "net", "net", ["one", "four", "reduced"]),
            )
        )
    return dict(
        mode=mode,
        through=last["day"],
        scanner_days=last["scanner_days"],
        observer_days=len(rows),
        missing_scanner_days=len(days) - last["scanner_days"],
        missing_observer_days=len(days) - len(rows),
        missed_observer_signals=last["missed_observer_signals"],
        known_missed_scanner_signals=last["missed_scanner_signals"],
        groups=groups,
    )


def readonly(path):
    require(path.is_file(), "No existing journal at " + str(path))
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", nargs="?", type=Path)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--scanner", type=Path)
    cli.add_argument("--database", type=Path)
    args = cli.parse_args()
    mode = "replay" if args.replay else "paper"
    database = args.database or ROOT / "journal" / (mode + ".sqlite")
    source = args.scanner or FORWARD / "private" / (mode + ".sqlite")
    if args.snapshot:
        require(
            source.resolve() != database.resolve()
            and (
                not database.exists()
                or not source.exists()
                or not database.samefile(source)
            ),
            "Use a separate observer database",
        )
        database.parent.mkdir(exist_ok=True, parents=True)
        with closing(readonly(source)) as src, closing(sqlite3.connect(database)) as db:
            output = append(
                src, db, Panel.read(args.snapshot), mode, pd.Timestamp.now(tz="UTC")
            )
    else:
        with closing(readonly(database)) as db:
            output = report(db, mode)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
