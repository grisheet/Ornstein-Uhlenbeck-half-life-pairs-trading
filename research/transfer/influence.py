"""Post-study sensitivity of the two modern rank-2,100 books to every annual cohort."""

import argparse
import numpy as np
import pandas as pd
from core import OUT, REF, require
from calendar_test import apply, late_sample
from transfer_run import subset
from prediction import load, annual
from clockbook import stream
from inference import growth


def simulate(frame, clock, marks, skip=None):
    q = frame.copy()
    if skip is not None:
        q.loc[q.signal.dt.year.eq(skip), "eligible"] = False
    tape, orders = stream(q, clock, marks, holding=4)
    filled = orders[orders.status.isin(["filled", "gap"])]
    require(
        abs(tape.nav.iloc[-1] - 100000 - filled.net.sum()) < 1e-6, "Ledger mismatch"
    )
    return growth(tape.ret), set(filled.eid)


def effect(baseline, variant, clock, marks, year, original):
    years = baseline.signal.dt.year
    untouched = ~years.between(year + 1, year + 15)
    np.testing.assert_allclose(
        baseline.full[untouched], variant.full[untouched], atol=1e-10, rtol=0
    )
    require(variant.eligible.all(), "Unexpected training shortfall")
    net, fills = original
    training, changed = simulate(variant, clock, marks)
    if year >= 2005:
        trading = simulate(baseline, clock, marks, year)[0]
        both = simulate(variant, clock, marks, year)[0]
    else:
        trading, both = net, training
    return dict(
        year=year,
        baseline=net,
        remove_training=training,
        remove_trades=trading,
        remove_both=both,
        decision_flips=(baseline.full.gt(0) != variant.full.gt(0)).sum(),
        trades_gained=len(changed - fills),
        trades_lost=len(fills - changed),
        trades_kept=len(changed & fills),
    )


def run(verify=False):
    f, marks, dates = load()
    clock = dates[(dates.year >= 2005) & (dates.year <= 2024)]
    t, _, models = annual(f, marks, dates)
    late, p = late_sample(dates)
    data = {
        "standard": (subset(t, "bridge", 2005), marks),
        "late": (subset(apply(late, models), "bridge", 2005), p),
    }
    base = {name: simulate(q, clock, path) for name, (q, path) in data.items()}
    rows = []
    for year in range(1990, 2025):
        # apply() restores trading eligibility in the omitted training year.
        refit = annual(f, marks, dates, omit=[year])[2]
        for name, (q, path) in data.items():
            alt = apply(q, refit)
            rows.append(
                dict(segment=name, **effect(q, alt, clock, path, year, base[name]))
            )
    result = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    file = OUT / "influence.csv"
    result.to_csv(file, index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(file), pd.read_csv(REF / "influence.csv"), rtol=1e-8, atol=1e-10
        )
    for name, frame in result.groupby("segment"):
        print(
            name,
            frame[["remove_training", "remove_trades", "remove_both"]].agg(
                ["min", "median", "max"]
            ),
        )
        print(frame.loc[frame.year.eq(2008)].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
