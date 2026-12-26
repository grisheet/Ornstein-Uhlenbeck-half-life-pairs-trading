"""Resolve a historical shadow forecast without revising the original journal."""

import argparse
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from source import ROOT, require
from paper import fingerprint, exchange_calendar

DB = ROOT / "journal/shadow.sqlite"
SQL = """CREATE TABLE IF NOT EXISTS outcomes
(pair TEXT, signal TEXT, phase TEXT, recorded TEXT, result TEXT,
 PRIMARY KEY(pair,signal,phase),
 FOREIGN KEY(pair,signal,phase) REFERENCES journal(pair,signal,phase))"""


def unit_return(marks):
    """Independent equal-dollar arithmetic. Each row is after the decision."""
    a = np.asarray(marks, dtype=float)
    require(
        a.ndim == 2 and a.shape in ((2, 4), (5, 4)) and not np.isinf(a).any(),
        "Bad mark array",
    )
    good = (
        np.isfinite(a[:, :2]) & np.isfinite(a[:, 2:]) & (a[:, :2] > -1) & (a[:, 2:] > 0)
    )
    if not good[0].all():
        return dict(status="canceled", net=0.0, held=0)
    bad = np.flatnonzero(~good.all(1))
    end = bad[0] if len(bad) else len(a) - 1
    held = np.where(good[1 : end + 1], a[1 : end + 1, :2], [-0.30, 0.30])
    value = 0.5 * np.vstack([np.ones(2), np.cumprod(1 + held, axis=0)])
    gross = value[-1, 0] - value[-1, 1]
    charges = 0.001 * (1 + value[-1].sum()) + value[:-1, 1].sum() * 0.02 / 252
    return dict(
        status="gap" if len(bad) else "filled",
        net=float(gross - charges),
        held=int(end),
    )


def resolve(original, event):
    require(
        set(event) == {"pair", "signal", "phase", "input_hash", "dates", "marks"},
        "Unexpected settlement fields",
    )
    require(
        all(event[k] == original[k] for k in ("pair", "signal", "phase", "input_hash")),
        "Outcome belongs to a different input",
    )
    cal = exchange_calendar()
    start = cal.get_loc(original["as_of"]) + 1
    n = original["horizon_sessions"] + 1
    dates = cal[start : start + n].strftime("%Y-%m-%d").tolist()
    require(
        len(dates) == n and dates == event["dates"] and len(event["marks"]) == n,
        "Missing or out-of-order settlement sessions",
    )
    result = unit_return(event["marks"])
    return dict(
        **result,
        observation_end=dates[-1],
        expected=original["expected_net"],
        error=result["net"] - original["expected_net"],
        input_hash=event["input_hash"],
        outcome_hash=fingerprint(event),
    )


def settle(event, database=DB):
    require(database.is_file(), "No journal at this path")
    keys = tuple(event[k] for k in ("pair", "signal", "phase"))
    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(SQL)
        row = conn.execute(
            "SELECT result FROM journal WHERE pair=? AND signal=? AND phase=?", keys
        ).fetchone()
        require(row is not None, "Original forecast not recorded")
        result = resolve(json.loads(row[0]), event)
        try:
            conn.execute(
                "INSERT INTO outcomes VALUES (?,?,?,?,?)",
                (
                    *keys,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(result, sort_keys=True, allow_nan=False),
                ),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError("Outcome already recorded. Original retained.") from e
    return result


def summary(database=DB):
    require(database.is_file(), "Journal not found")
    with sqlite3.connect(database) as conn:
        conn.execute(SQL)
        rows = conn.execute(
            "SELECT j.phase,j.result,o.result FROM journal j LEFT JOIN outcomes o USING (pair,signal,phase)"
        ).fetchall()
    require(bool(rows), "Empty journal")
    data = []
    for phase, source, result in rows:
        obs = json.loads(result) if result else {}
        data.append(
            dict(
                phase=phase,
                screen=json.loads(source)["pre_screen"],
                net=obs.get("net"),
                gap=obs.get("status") == "gap",
                canceled=obs.get("status") == "canceled",
                absolute_error=abs(obs["error"]) if obs else None,
            )
        )
    return (
        pd.DataFrame(data)
        .groupby(["phase", "screen"])
        .agg(
            records=("net", "size"),
            resolved=("net", "count"),
            gaps=("gap", "sum"),
            canceled=("canceled", "sum"),
            mean_unit_net=("net", "mean"),
            mae=("absolute_error", "mean"),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcome", nargs="?", type=Path)
    parser.add_argument("--database", type=Path, default=DB)
    args = parser.parse_args()
    if args.outcome:
        print(
            json.dumps(
                settle(json.loads(args.outcome.read_text()), args.database), indent=2
            )
        )
    print(summary(args.database).to_string())
