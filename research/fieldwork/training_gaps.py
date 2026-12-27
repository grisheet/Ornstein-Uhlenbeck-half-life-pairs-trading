"""Exploratory training-label sensitivity. Unchanged test prices and fixed thresholds."""

import argparse
import numpy as np
import pandas as pd
from base import REF, require, save, check_inputs
from regimes import design, FEATURES
from estimation import historical_inputs, training_mask
from core import fit, label, score, account, summary
from transfer_run import subset
from measurement import PRIMARY
from forecast import valid


def targets(paths, shock):
    missing = ~valid(paths[:, 1:6]).all(1)
    entry = valid(paths[:, 1])
    net = label(paths, 4)
    if shock is None:
        net[missing] = np.nan
        return net
    for idx in np.flatnonzero(missing & entry):
        assets = np.array([0.5, 0.5])
        fees = 0.001
        for row in paths[idx, 2:6]:
            ok = (
                np.isfinite(row[:2])
                & np.isfinite(row[2:])
                & (row[2:] > 0)
                & (row[:2] > -1)
            )
            fees += assets[1] * 0.02 / 252
            assets *= 1 + np.where(ok, row[:2], [-shock, shock])
            if not ok.all():
                break
        net[idx] = assets[0] - assets[1] - fees - assets.sum() * 0.001
    return net


def run(verify=False):
    check_inputs(verify)
    (f, paths, dates), sets = historical_inputs()
    t, p = sets["ou"]
    t = t[
        t.book.isin(["bridge", "upper", "lower"])
        & t.signal.dt.year.ge(2005)
        & t.window.eq("standard")
    ]
    p = p[t.index]
    t = t.reset_index(drop=True)
    require(t.eligible.all(), "Unexpected unscored rows")
    X, z = design(f), design(t)
    clock = dates[dates.year >= 2005]
    ref = (
        pd.read_csv(REF / "execution.csv")
        .query("policy=='candidate' and start==2005")
        .set_index(["group", "case"])
    )
    base = label(paths, 4)
    gap = ~valid(paths[:, 1:6]).all(1)
    rows = []
    for name, shock in [("recorded", 0.30), ("flat", 0), ("severe", 1), ("drop", None)]:
        y = targets(paths, shock)
        if name == "recorded":
            np.testing.assert_allclose(y, base, atol=1e-12, rtol=0)
        pred = np.zeros(len(t))
        for year in range(2005, 2025):
            use, _ = training_mask(f, dates, year)
            use &= np.isfinite(y)
            test = t.signal.dt.year.eq(year)
            require(use.sum() >= 250, "Insufficient training rows")
            model = fit(X[use], y[use], f.signal[use], FEATURES)
            pred[test] = score(model, z[test])
        if name == "recorded":
            original = pred.copy()
        for group in PRIMARY:
            a = subset(t, group, 2005)
            u = a.assign(full=pred[a.index])
            flips = (u.full.gt(0) != (original[u.index] > 0)).sum()
            for case in ["normal", "joint"]:
                d, o = account(
                    u, clock, p, "full", case, holding=4, reserve=0.5, guard=True
                )
                s = summary(d, o)
                if name == "recorded":
                    np.testing.assert_allclose(
                        s["total"], ref.loc[(group, case), "total"], rtol=0, atol=1e-12
                    )
                rows.append(
                    dict(
                        group=group,
                        case=case,
                        scenario=name,
                        training_gaps=gap.sum(),
                        modified=int((~np.isclose(base, y, atol=1e-12, rtol=0)).sum()),
                        flips=flips,
                        trades=s["trades"],
                        total=s["total"],
                    )
                )
    out = pd.DataFrame(rows)
    save("training_gaps", out, verify)
    print(out.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
