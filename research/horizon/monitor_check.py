"""Day-by-day historical integration test for the read-only observer, not forward evidence."""

import argparse
from pathlib import Path
from contextlib import closing
import json
import sqlite3
import pandas as pd
import numpy as np
from monitor import append, report, Panel, DATES, FROZEN, require
from journal import append as add_scan
from scanner import sessions, CLOCK
from assemble import ranking, read_year
from estimation import historical_inputs, learn, predict
from measurement import losses
from calibration import annual


def coefficients():
    train, sets = historical_inputs()
    models, _ = learn(*train)
    scales = annual(*train).set_index("year")
    locked = json.loads(FROZEN.read_text())
    for year in [2024, 2025]:
        frozen = locked[str(year)]
        for method, fit in models[year].items():
            assert fit["inputs"] == frozen["models"][method]["inputs"]
            for field in ["center", "scale", "coef"]:
                np.testing.assert_allclose(
                    fit[field], frozen["models"][method][field], atol=1e-10, rtol=0
                )
        for k in ["prior", "factor"]:
            np.testing.assert_allclose(
                frozen[k], scales.loc[year, k], atol=1e-12, rtol=0
            )
    t, p = sets["ou"]
    sub = t[t.book.eq("bridge") & t.signal.dt.year.eq(2024)]
    q = predict(sub.reset_index(drop=True), models, "ou")
    actual = losses(q, p[sub.index])
    actual["rank"] = q["rank"]
    actual["segment"] = q.window
    actual["scaled"] = actual.expected * scales.loc[2024, "factor"]
    actual["prior"] = scales.loc[2024, "prior"]
    return actual


def panels(cache):
    source = np.concatenate([read_year(cache, y) for y in range(2022, 2025)])
    for m in [1, 4, 7, 10]:
        start = DATES[DATES >= pd.Timestamp(2024, m, 1)][0]
        _, quarter = sessions(start)
        dates, _ = sessions(quarter[-1])
        days = pd.Index(dates.strftime("%Y%m%d").astype(int))
        names = ranking(source[source["d"] == days[251]])[1700:2500]
        a = days.get_indexer(source["d"])
        b = pd.Index(names).get_indexer(source["id"])
        keep = (a >= 0) & (b >= 0)
        z = np.full((len(dates), 800, 2), np.nan, np.float32)
        z[a[keep], b[keep]] = np.column_stack(
            [source["ret"][keep], source["prc"][keep]]
        )
        for i in range(253, len(dates) + 1):
            yield Panel(dates[:i], names.astype(str), z[:i, :, 0], z[:i, :, 1])


def check(cache):
    expected = coefficients()
    require(len(expected) == 55, "Unexpected archive count")
    events = []
    outcomes = []
    with (
        closing(sqlite3.connect(":memory:")) as source,
        closing(sqlite3.connect(":memory:")) as observer,
    ):
        for i, p in enumerate(panels(cache)):
            day = p.dates[-1]
            now = CLOCK.at[day, "close"]
            add_scan(source, p, [], "replay", now)
            r = append(source, observer, p, "replay", now)
            events.extend(r["forecasts"])
            outcomes.extend(r["outcomes"])
            if (i + 1) % 30 == 0:
                print(
                    day.date(),
                    len(events),
                    "forecasts",
                    len(outcomes),
                    "settled",
                    flush=True,
                )
        view = report(observer, "replay")
        require(
            view["scanner_days"] == view["observer_days"] == 252,
            "Missing journal sessions",
        )
        require(
            not view["missed_observer_signals"]
            and not view["known_missed_scanner_signals"],
            "Missed signals",
        )
    observed = pd.DataFrame(
        [
            dict(
                signal=pd.Timestamp(e["signal"]),
                rank=e["rank"],
                segment=e["window"],
                **e["net"],
                expected=e["movement"]["raw"],
                scaled=e["movement"]["scaled"],
                prior=e["movement"]["prior"],
            )
            for e in events
        ]
    )
    values = pd.DataFrame(
        [
            dict(
                signal=pd.Timestamp(o["signal"]),
                rank=o["rank"],
                observed=o["change"],
                net=o["net"],
            )
            for o in outcomes
        ]
    )
    by = ["signal", "rank"]
    require(len(observed) == len(values) == 55, "Missing predictions or outcomes")
    result = (
        observed.merge(values, on=by, validate="one_to_one")
        .sort_values(by)
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        result,
        expected[result.columns].sort_values(by).reset_index(drop=True),
        rtol=0,
        atol=1e-10,
    )
    print(json.dumps(view, indent=2, allow_nan=False))
    print("Matched 55 predictions, net payoffs and log changes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    args = cli.parse_args()
    if args.cache:
        check(args.cache)
    else:
        coefficients()
        print("Both frozen coefficient sets matched their annual fits.")
