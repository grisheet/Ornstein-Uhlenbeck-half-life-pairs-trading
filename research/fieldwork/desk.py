"""Close-time file intake for local research. No broker connection or trading commands."""

import argparse
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
import pandas as pd

from base import ROOT, require
import ledger
import review
from scanner import CLOCK, Panel
from roundtrip import source
from prepare import prepare
import demo

HOME = ROOT / "journal"


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def load(folder, mode, now):
    raw = (folder / "manifest.json").read_bytes()
    meta = parse(raw)
    require(
        set(meta) == {"session", "source", "as_of", "hashes"},
        "Unexpected manifest fields",
    )
    source(meta["source"], mode)
    day = pd.Timestamp(meta["session"])
    require(
        day in CLOCK.index and meta["session"] == str(day.date()), "Unexpected session"
    )
    when = ledger.journal.timestamp(meta["as_of"])
    require(
        CLOCK.at[day, "close"] <= when <= now,
        "Feed dated before close or after receipt",
    )
    if mode == "paper":
        ledger.journal.check_clock(day, now)
    files = meta["hashes"]
    ranked = set(files) == {"stocks.csv", "bars.csv", "tape.json"}
    require(
        ranked or (mode == "replay" and set(files) == {"panel.npz", "tape.json"}),
        "Unexpected feed files",
    )
    contents = {}
    for name, expected in files.items():
        contents[name] = (folder / name).read_bytes()
        require(
            sha256(contents[name]).hexdigest() == expected,
            "Digest mismatch for " + name,
        )
    if ranked:
        stocks, bars = [
            pd.read_csv(BytesIO(contents[name]), dtype=str, keep_default_na=False)
            for name in ("stocks.csv", "bars.csv")
        ]
        panel = prepare(stocks, bars, day)
    else:
        panel = Panel.read(BytesIO(contents["panel.npz"]))
    require(day == panel.dates[-1], "Panel date mismatch")
    tape = parse(contents["tape.json"])
    require(type(tape) is list, "Tape must be an array")
    meta["manifest_hash"] = sha256(raw).hexdigest()
    return panel, tape, meta


def exercise():
    p = demo.sample()
    with closing(sqlite3.connect(":memory:")) as db:
        for i in range(252, len(p.dates)):
            tape = [demo.observation(p, i)] if i > 252 else []
            record = ledger.append(
                db, demo.partial(p, i + 1), tape, "replay", {"source": "synthetic"}
            )
        result = review.report(db, "replay", record["receipt"])
        require(
            result["sessions"] == 6
            and result["standard"]["quote_status"] == {"priced": 1}
            and result["decision"] == "hold",
            "Unexpected simulation",
        )
        return result


def latest(now):
    closed = CLOCK.index[(CLOCK.index.year == 2027) & (CLOCK.close <= now)]
    require(len(closed) > 0, "No 2027 close yet")
    day = closed[-1]
    ledger.journal.check_clock(day, now)
    return str(day.date())


def process(command, mode, folder, anchor, home):
    require(mode in ("paper", "replay"), "Choose a mode")
    stop = home / "STOP"
    target = home / (mode + ".sqlite")
    now = pd.Timestamp.now(tz="UTC")
    if command == "status":
        require(target.is_file(), "Journal has no saved observations")
        with closing(
            sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            return review.report(db, mode, anchor, stop.exists())
    require(
        command in ("collect", "ingest") and folder is not None, "Missing input folder"
    )
    require(not stop.exists(), "Manual stop")
    if command == "collect":
        require(mode == "paper", "Collect requires paper mode")
        folder = folder / latest(now)
    panel, tape, meta = load(folder, mode, now)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(target, timeout=15)) as db:
        return ledger.append(db, panel, tape, mode, meta, anchor=anchor, stop=stop)


def incident(result):
    return bool(
        result["missing_closed_sessions"]
        or "manual_stop" in result["blockers"]
        or result["missed_signals"]
        or result["missing_tape_on_recorded_days"]
        or any(
            k != "priced"
            for name in ("standard", "late")
            for k in result[name]["quote_status"]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "ingest", "collect", "status"])
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--mode", choices=["paper", "replay"])
    parser.add_argument(
        "--anchor", help="External receipt or 'genesis' for the first session"
    )
    args = parser.parse_args()
    if args.command == "demo":
        require(
            args.mode is None and not args.anchor and not args.folder,
            "Demo uses memory only",
        )
        result = exercise()
    else:
        anchor = ledger.GENESIS if args.anchor == "genesis" else args.anchor
        require(
            args.command != "status" or args.folder is None,
            "Status uses the local journal",
        )
        require(args.mode != "paper" or anchor, "Paper mode requires a saved receipt")
        result = process(args.command, args.mode, args.folder, anchor, HOME)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "status" and incident(result):
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        KeyError,
        TypeError,
        OverflowError,
    ) as exc:
        print(
            json.dumps({"error": str(exc), "capital_authorized": False}),
            file=sys.stderr,
        )
        sys.exit(1)
