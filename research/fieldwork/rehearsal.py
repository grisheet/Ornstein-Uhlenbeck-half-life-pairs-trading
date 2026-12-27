"""A one-close-at-a-time integration check against the separate batch scoring path."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from base import require, save, check_inputs
from ledger import append, history, version
from monitor_check import panels
from regimes import samples, scorecard


def reconcile(rows, verify):
    parts = []
    for k, t, p, _ in samples(verify):
        if k["start"] == 2005 and k["group"] == "bridge":
            parts.append(scorecard(t, p))
    full = pd.concat(parts, ignore_index=True)
    expected = full[full.signal.dt.year == 2024].copy()
    expected["signal"] = expected.signal.dt.strftime("%Y-%m-%d")
    recorded = []
    settled = []
    for r in rows:
        obs = json.loads(r["observer"][-1])
        require(
            obs["missed_scanner_signals"] == obs["missed_observer_signals"] == 0,
            "Skipped a signal",
        )
        for e, c in zip(obs["forecasts"], r["challenger"], strict=True):
            recorded.append(
                dict(
                    **{k: e[k] for k in ["window", "signal", "rank"]},
                    **e["net"],
                    scaled=e["movement"]["scaled"],
                    prior=e["movement"]["prior"],
                    candidate=c["candidate"],
                    movement=c["movement"],
                )
            )
        for v in obs["outcomes"]:
            settled.append(
                dict(
                    signal=v["signal"], rank=v["rank"], net=v["net"], actual=v["change"]
                )
            )
    by = ["signal", "rank"]
    require(
        len(rows) == 252 and len(expected) == len(recorded) == len(settled) == 55,
        "Incomplete replay",
    )
    observed = (
        pd.DataFrame(recorded)
        .merge(pd.DataFrame(settled), on=by, validate="one_to_one")
        .set_index(by)
        .sort_index()
    )
    ref = expected.set_index(by).sort_index()[observed.columns]
    pd.testing.assert_frame_equal(observed, ref, rtol=0, atol=1e-10)
    results = []
    for window, part in observed.groupby("window"):
        errors = (
            part.drop(columns="window") - ref.loc[part.index].drop(columns="window")
        ).abs()
        results.append(
            dict(
                window=window,
                sessions=len(rows),
                signals=len(part),
                complete=int(part.actual.notna().sum()),
                **{k: bool(np.nanmax(errors[k]) < 1e-10) for k in errors},
            )
        )
    save("replay", pd.DataFrame(results), verify)
    print(pd.DataFrame(results).to_string(index=False))


def run(cache, verify):
    check_inputs(verify)
    with closing(sqlite3.connect(":memory:")) as db:
        for i, p in enumerate(panels(cache)):
            packet = append(db, p, [], "replay", {"source": "archived panel"})
            if (i + 1) % 30 == 0:
                print(i + 1, packet["day"], flush=True)
        _, rows = history(db, "replay", version(), packet["receipt"])
        from review import report

        view = report(db, "replay", packet["receipt"])
        require(
            view["decision"] == "hold"
            and not view["missing_closed_sessions"]
            and view["missing_tape_on_recorded_days"] == 275,
            "Unobserved quote count changed",
        )
        reconcile(rows, verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.verify)
