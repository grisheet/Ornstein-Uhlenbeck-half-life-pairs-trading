"""One scheduled paper collection. Store daily receipts in a separate, operator-controlled folder."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import pandas as pd
from base import require
from desk import HOME, latest, process, parse
from ledger import GENESIS, history, version
from review import report
from scanner import CLOCK


def checkpoints(vault, stamp):
    require(vault.is_dir(), "Missing receipt folder")
    result = {}
    for file in sorted(vault.glob("close-*.json")):
        v = parse(file.read_bytes())
        require(
            set(v) == {"day", "mode", "receipt", "manifest", "version"}
            and file.name == "close-" + v["day"] + ".json"
            and v["mode"] == "paper"
            and v["version"] == stamp,
            "Unexpected receipt",
        )
        result[v["day"]] = v
    return result


def check_chain(pins, stored):
    items = list(pins.items())
    require(items == stored[: len(items)], "Journal and external receipts disagree")
    require(len(stored) - len(items) <= 1, "More than one unconfirmed close")
    return stored[-1][1] if stored else GENESIS


def collect(inbox, vault, home=HOME):
    require(not (home / "STOP").exists(), "Manual stop")
    require(
        not vault.resolve().is_relative_to(home.resolve()),
        "Keep receipts outside the journal",
    )
    now = pd.Timestamp.now(tz="UTC")
    day = latest(now)
    db = home / "paper.sqlite"
    stamp = version()
    receipts = checkpoints(vault, stamp)
    pins = {day: v["receipt"] for day, v in receipts.items()}
    stored = []
    if db.is_file():
        with closing(
            sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='closes'"
            ).fetchone():
                _, history_rows = history(conn, "paper", stamp)
                for item in history_rows:
                    prior_day = item["scanner"][0]
                    if prior_day in receipts:
                        require(
                            receipts[prior_day]["manifest"]
                            == item["metadata"]["manifest_hash"],
                            "External manifest mismatch",
                        )
                stored = conn.execute(
                    "SELECT day,receipt FROM closes ORDER BY day"
                ).fetchall()
    anchor = check_chain(pins, stored)
    if len(stored) > len(pins):
        require(
            stored[-1][0] == day,
            "Unconfirmed previous session. Reconcile before continuing",
        )
    if not stored or stored[-1][0] != day:
        packet = process("ingest", "paper", inbox / day, anchor, home)
        anchor = packet["receipt"]
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        view = report(conn, "paper", anchor, (home / "STOP").exists())
        require(
            view["last_session"] == day and view["receipt"] == anchor,
            "Concurrent close",
        )
        payload = parse(
            conn.execute("SELECT packet FROM closes WHERE day=?", (day,)).fetchone()[0]
        )
    manifest = payload["metadata"]["manifest_hash"]
    if day not in pins:
        receipt = dict(
            day=day, mode="paper", receipt=anchor, version=stamp, manifest=manifest
        )
        with (vault / f"close-{day}.json").open("x") as f:
            json.dump(receipt, f, sort_keys=True)
            f.write("\n")
    view["next_observations"] = parse(payload["scanner"][-1])["next_observations"]
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inbox", type=Path)
    parser.add_argument("vault", type=Path)
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    day = now.tz_convert("America/New_York").tz_localize(None).normalize()
    if day.year != 2027 or day not in CLOCK.index:
        print(
            json.dumps(
                dict(action="outside_scheduled_sessions", capital_authorized=False)
            )
        )
        return 0
    result = collect(args.inbox, args.vault)
    print(json.dumps(result, allow_nan=False))
    from desk import incident

    return 2 if incident(result) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
    ) as exc:
        print(
            json.dumps(dict(error=str(exc), capital_authorized=False)), file=sys.stderr
        )
        sys.exit(1)
