"""Score one preselected pair at a specified close. No order routing."""

import argparse
from functools import lru_cache
import json
import sqlite3
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
from forecast import review, score
from early import signal_features
from source import REF, ROOT, require, digest


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def exchange_calendar():
    return pd.DatetimeIndex(
        pd.read_csv(REF / "sessions.csv", parse_dates=["date"]).date
    )


def parse(packet):
    keys = {
        "pair",
        "as_of",
        "signal",
        "phase",
        "dates",
        "long",
        "short",
        "market",
        "prices",
    }
    require(
        set(packet) == keys and packet["phase"] in ("signal", "review"),
        "Use a signal or review packet with exact fields",
    )
    pair = packet["pair"]
    require(
        isinstance(pair, str) and pair.strip() == pair and 1 <= len(pair) <= 80,
        "Pair ID required",
    )
    dates = pd.DatetimeIndex(pd.to_datetime(packet["dates"], format="%Y-%m-%d"))
    calendar = exchange_calendar()
    extra = int(packet["phase"] == "review")
    n = 252 + extra
    require(
        len(dates) == n and dates.is_unique and dates.is_monotonic_increasing,
        "Wrong snapshot length or order",
    )
    i = calendar.get_indexer([dates[0]])[0]
    require(
        i >= 0 and dates.equals(calendar[i : i + n]),
        "Sessions outside frozen calendar or missing",
    )
    require(
        str(dates[251].date()) == packet["signal"]
        and str(dates[-1].date()) == packet["as_of"],
        "Wrong decision date",
    )
    y = str(dates[251].year)
    require(
        2005 <= int(y) <= 2026 and dates[-1].year == dates[251].year, "Unfitted year"
    )
    a, b, m, px = [
        np.asarray(packet[k], float) for k in ["long", "short", "market", "prices"]
    ]
    require(
        a.shape == b.shape == m.shape == (n,) and px.shape == (2,),
        "Unexpected observations",
    )
    require(
        np.isfinite([a, b, m]).all()
        and np.isfinite(px).all()
        and min(px) > 0
        and min(a.min(), b.min()) > -1,
        "Bad prices or missing returns",
    )
    r = np.column_stack([a, b])
    return r[:252][None], m[-252:][None], np.r_[r[-1], px][None], y


def decision(packet):
    h, m, mark, year = parse(packet)
    early = packet["phase"] == "signal"
    if early:
        feat, _ = signal_features(h, m, mark[:, 2:])
    else:
        feat = review(h, m, mark)
    s = feat.iloc[0]
    require(
        2 < s.deviation < 3.5 and 2 <= np.log(2) / np.exp(s.speed) <= 60,
        "Outside original signal range",
    )
    file = REF / ("early_models.json" if early else "models.json")
    model = json.loads(file.read_text())[year]["full"]
    value = float(score(model, feat)[0])
    require(np.isfinite(value), "Invalid forecast")
    flags = []
    if not s.eligible:
        flags.append("barrier_at_review")
    if value <= 0:
        flags.append("no_expected_profit")
    if not early:
        if s.break_flag:
            flags.append("potential_break")
        if s.stress:
            flags.append("stress")
    return dict(
        pair=packet["pair"],
        signal=packet["signal"],
        phase=packet["phase"],
        as_of=packet["as_of"],
        horizon_sessions=1 if early else 4,
        expected_net=value,
        break_flag=bool(s.break_flag),
        stress=bool(s.stress),
        pre_screen="excluded" if flags else "candidate",
        reasons=flags,
        daily_risk=float(s.risk),
        beta_long=float(s.beta_long),
        beta_short=float(s.beta_short),
        input_hash=fingerprint(packet),
        model_hash=digest(file),
        source_hash=fingerprint(
            {
                name: digest(ROOT / name)
                for name in ["forecast.py", "early.py", "paper.py"]
            }
        ),
    )


def record(result, database):
    """Insert observations once, refusing replacement even if forecasts change."""
    database.parent.mkdir(exist_ok=True, parents=True)
    with sqlite3.connect(database) as conn:
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS journal (pair TEXT, signal TEXT, phase TEXT, recorded TEXT, result TEXT, PRIMARY KEY(pair,signal,phase))"
            )
            conn.execute(
                "INSERT INTO journal VALUES (?,?,?,?,?)",
                (
                    result["pair"],
                    result["signal"],
                    result["phase"],
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(result, sort_keys=True, allow_nan=False),
                ),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError("Already recorded. Original decision retained.") from e


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--database", type=Path, default=ROOT / "journal/shadow.sqlite")
    args = p.parse_args()
    result = decision(json.loads(args.json.read_text()))
    if args.record:
        record(result, args.database)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
