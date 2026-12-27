"""One atomic research record per close. All scanner and observer writes are staged in memory."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3
import pandas as pd

from base import ROOT, REF, guard, digest, require
import monitor
import journal
from scanner import CLOCK
from foundation import features, benchmark, score
from regimes import design

FILE = REF / "challenger.json"
GENESIS = "0" * 64
SQL = """CREATE TABLE IF NOT EXISTS closes(
    day TEXT PRIMARY KEY, mode TEXT NOT NULL, version TEXT NOT NULL,
    packet TEXT NOT NULL, receipt TEXT NOT NULL)"""
SNAPSHOTS = """CREATE TABLE snapshots(
    day TEXT PRIMARY KEY,quarter TEXT,mode TEXT,received TEXT,version TEXT,
    n INTEGER,prefix TEXT,record TEXT)"""
OBSERVATIONS = (
    "CREATE TABLE observations(day TEXT PRIMARY KEY,mode TEXT,version TEXT,record TEXT)"
)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(data):
    return sha256(encode(data).encode()).hexdigest()


def version():
    guard()
    pins = (ROOT / "FORWARD.sha256").read_text().splitlines()
    require(
        [x.split()[-1] for x in pins] == ["FORWARD.md", "reference/challenger.json"],
        "Invalid protocol pins",
    )
    for line in pins:
        expected, name = line.split()
        require(digest(ROOT / name) == expected, "Changed forward protocol or model")
    lock = ROOT / "RUNTIME.sha256"
    rows = lock.read_text().splitlines()
    required = {
        "reference/challenger.json",
        "../forward/sessions.csv",
        "../entry/reference/early_models.json",
        "../horizon/reference/frozen.json",
        "ledger.py",
        "desk.py",
        "review.py",
        "watch.py",
    }
    for line in rows:
        expected, relative = line.split()
        path = (ROOT / relative).resolve()
        require(
            path.is_relative_to(ROOT.parent) and digest(path) == expected,
            "Frozen runtime changed " + relative,
        )
        required.discard(relative)
    require(not required, "Incomplete runtime manifest")
    return fingerprint([monitor.configuration(), digest(lock)])


def shadow(panel, today):
    if not today:
        return []
    day = panel.dates[-1]
    year = str(min(day.year, 2025))
    ref = json.loads(FILE.read_text())[year]
    market, _ = benchmark(panel.returns, panel.prices)
    out = []
    for e in today:
        require(e["signal"] == str(day.date()), "Forecast would be backdated")
        cols = pd.Index(panel.names).get_indexer([e["long"], e["short"]])
        require(min(cols) >= 0 and cols[0] != cols[1], "Unmatched legs")
        x = design(
            features(
                panel.returns[-252:, cols][None],
                market[None, -252:],
                panel.prices[-1, cols][None],
            )
        )
        out.append(
            dict(
                signal=e["signal"],
                rank=e["rank"],
                fit=year,
                candidate=float(score(ref["net"], x)[0]),
                movement=2 * float(score(ref["change"], x)[0]),
            )
        )
    return out


def history(db, mode, stamp, anchor=None):
    require(mode in {"paper", "replay"}, "Specify paper or replay")
    head = GENESIS
    rows = []
    anchored = anchor is None
    for day, kind, v, raw, receipt in db.execute(
        "SELECT day, mode, version, packet, receipt FROM closes ORDER BY day"
    ):
        require((mode, stamp) == (kind, v), "Wrong mode or changed release")
        require(fingerprint([head, day, kind, v, raw]) == receipt, "Receipt mismatch")
        head = receipt
        anchored |= head == anchor
        data = json.loads(raw)
        s, o = data["scanner"], data["observer"]
        require(
            (s[0], s[2], o[0], o[1]) == (day, kind, day, kind), "Mixed dates or modes"
        )
        if mode == "paper":
            journal.check_clock(pd.Timestamp(day), journal.timestamp(s[3]))
            require(
                data["metadata"]["session"] == day
                and CLOCK.at[pd.Timestamp(day), "close"]
                <= journal.timestamp(data["metadata"]["as_of"])
                <= journal.timestamp(s[3]),
                "Inconsistent feed time",
            )
        rows.append(data)
    require(
        anchored or (not rows and anchor == GENESIS),
        "External receipt missing from journal",
    )
    return head, rows


def restore(rows, scanner, observer):
    with scanner, observer:
        scanner.execute(SNAPSHOTS)
        observer.execute(OBSERVATIONS)
        scanner.executemany(
            "INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?)",
            (r["scanner"] for r in rows),
        )
        observer.executemany(
            "INSERT INTO observations VALUES(?,?,?,?)", (r["observer"] for r in rows)
        )


def append(db, panel, tape, mode, metadata, *, anchor=None, stop=None):
    # Wall-clock time comes from this process. Only replay can use the historical close.
    day = panel.dates[-1]
    date = str(day.date())
    stamp = version()
    with (
        db,
        closing(sqlite3.connect(":memory:")) as scanner,
        closing(sqlite3.connect(":memory:")) as observer,
    ):
        db.execute("BEGIN IMMEDIATE")
        db.execute(SQL)
        head, rows = history(db, mode, stamp, anchor)
        require(
            not rows or rows[-1]["scanner"][0] < date,
            "Duplicate or out-of-order session",
        )
        require(not rows or rows[-1]["scanner"][0][:4] == date[:4], "Separate years")
        require(not stop or not stop.exists(), "Manual stop")
        if mode == "paper":
            require(
                stop is not None and metadata.get("source") and metadata.get("hashes"),
                "Missing paper provenance",
            )
            require(
                anchor == head,
                "Supply the previous receipt, or genesis for the first close",
            )
        restore(rows, scanner, observer)
        when = pd.Timestamp.now(tz="UTC") if mode == "paper" else CLOCK.at[day, "close"]
        if mode == "paper":
            require(
                metadata["session"] == date
                and CLOCK.at[day, "close"]
                <= journal.timestamp(metadata["as_of"])
                <= when,
                "Inconsistent feed time",
            )
        record = journal.append(scanner, panel, [], mode, when, tape=tape)
        original = monitor.append(scanner, observer, panel, mode, when)
        extra = shadow(panel, record["signals"])
        require(
            [monitor.key(e) for e in extra]
            == [monitor.key(e) for e in original["forecasts"]],
            "Different forecasts",
        )
        raw = encode(
            dict(
                scanner=scanner.execute(
                    "SELECT * FROM snapshots WHERE day=?", (date,)
                ).fetchone(),
                observer=observer.execute(
                    "SELECT * FROM observations WHERE day=?", (date,)
                ).fetchone(),
                challenger=extra,
                metadata=metadata,
            )
        )
        receipt = fingerprint([head, date, mode, stamp, raw])
        if mode == "paper":
            journal.check_clock(day, pd.Timestamp.now(tz="UTC"))
        require(not stop or not stop.exists(), "Manual stop")
        db.execute(
            "INSERT INTO closes VALUES(?,?,?,?,?)", (date, mode, stamp, raw, receipt)
        )
    return dict(
        mode=mode,
        day=date,
        signals=len(extra),
        outcomes=len(original["outcomes"]),
        next_observations=record["next_observations"],
        receipt=receipt,
    )
