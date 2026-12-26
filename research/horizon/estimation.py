"""Chronological fits on archived rank data. Evaluation paths never enter a fit."""

import json
import numpy as np
import pandas as pd
from foundation import (
    DATES,
    END,
    ENTRY,
    KEY,
    PRIVATE,
    SCHEDULE,
    REDUCED,
    PREDICTORS,
    digest,
    require,
    score,
)
from core import fit, label
from prediction import load
from calendar_test import late_sample

EXTRAS = ["gap", "move1", "move5"]
MODELS = {"one": PREDICTORS, "four": PREDICTORS, "reduced": REDUCED}


def check_files(manifest):
    for name, expected in manifest.items():
        require(digest(PRIVATE / name) == expected, "Modified extract " + name)


def read_events(name):
    t = pd.read_csv(
        PRIVATE / (name + ".csv.gz"),
        parse_dates=["signal", "quarter"],
        float_precision="round_trip",
    )
    with np.load(PRIVATE / (name + ".npz")) as z:
        p = z["p"].astype(float)
    return t, p


def validate(t, p, clock):
    require(
        t.eid.is_unique and not t.duplicated(KEY).any() and p.shape == (len(t), 7, 4),
        "Bad extract shape or duplicates",
    )
    np.testing.assert_array_equal(p[:, 0, 2:], t[["price_long", "price_short"]])
    require(
        (p[:, 0, 2:] > 0).all()
        and np.isfinite(t[["risk", "beta_long", "beta_short"]]).all().all(),
        "Invalid sizing inputs",
    )
    require(clock.is_monotonic_increasing and clock.is_unique, "Unordered calendar")
    ix = clock.get_indexer(t.signal)
    require((ix >= 0).all() and (ix + 6 < len(clock)).all(), "Exit outside period")
    quarters = clock.to_period("Q")
    np.testing.assert_array_equal(quarters[ix], quarters[ix + 6])
    np.testing.assert_array_equal(quarters[ix], t.quarter.dt.to_period("Q"))
    # The final IJR quarter ends after the price cut-off. Count scheduled dates.
    calendar = DATES if clock[-1] == END else clock
    q = calendar.to_period("Q")
    remaining = (
        q.searchsorted(quarters[ix], side="right") - 1 - calendar.get_indexer(t.signal)
    )
    np.testing.assert_array_equal(
        t.window, np.where(remaining >= 22, "standard", "late")
    )
    for _, g in t.groupby(["window", "quarter"]):
        pairs = np.unique(np.sort(g[["id_a", "id_b"]].to_numpy(), axis=1), axis=0)
        require(
            len(np.unique(pairs)) == 2 * len(pairs),
            "Name shared by two different pairs",
        )


def historical_inputs():
    check_files(json.loads((PRIVATE / "historical.json").read_text()))
    f, p, clock = load()
    late, lp = late_sample(clock)
    require(
        f.book.eq("rank").sum() == 6376 and len(late) == 1864,
        "Archived signal count changed",
    )
    ext = pd.read_csv(PRIVATE / "extension.csv.gz", float_precision="round_trip")
    np.testing.assert_array_equal(ext.eid, np.r_[f.eid, late.eid])
    require(
        ext.eid.is_unique and np.isfinite(ext[EXTRAS]).all().all(),
        "Incomplete extension",
    )
    f[EXTRAS] = ext[EXTRAS].to_numpy()[: len(f)]
    late[EXTRAS] = ext[EXTRAS].to_numpy()[len(f) :]
    train = f.book.eq("rank")
    test = f[~train].drop(columns="mature").assign(window="standard")
    t = pd.concat(
        [test, late[test.columns.drop("window")].assign(window="late")],
        ignore_index=True,
    )
    require(len(t) == 8004, "Evaluation count changed")
    sets = {
        "ou": (t, np.concatenate([p[~train], lp])),
        "rolling": read_events("rolling"),
    }
    return (f[train].reset_index(drop=True), p[train], clock), sets


def fund_inputs():
    data = json.loads((PRIVATE / "fund.json").read_text())
    require(digest(SCHEDULE) == data["schedule"], "Changed scheduled dates")
    check_files(data["files"])
    coverage = pd.read_csv(PRIVATE / "coverage.csv.gz", float_precision="round_trip")
    return (
        {k: read_events("fund_" + k) for k in ["ou", "rolling"]},
        DATES[(DATES >= "2025") & (DATES <= END)],
        coverage,
    )


def training_mask(train, dates, year):
    start = pd.Timestamp(year, 1, 1)
    cutoff = dates[dates < start][-5]
    rows = train.signal.ge(start - pd.DateOffset(years=15)) & train.mature.lt(cutoff)
    return rows, cutoff


def learn(train, p, dates):
    require(
        train.book.eq("rank").all() and train.eligible.all(),
        "Training universe changed",
    )
    ref = json.loads((ENTRY / "reference/early_models.json").read_text())
    y = {n: label(p, holding=n) for n in [1, 4]}
    rows = []
    fitted = {}
    for year in range(1985, 2026):
        rows_used, cutoff = training_mask(train, dates, year)
        tr = train[rows_used]
        n = len(tr)
        rows.append(
            dict(
                year=year,
                earliest=tr.signal.min(),
                latest=tr.signal.max(),
                maturity=tr.mature.max(),
                embargo=cutoff,
                n_train=n,
                available=n >= 250,
            )
        )
        if n < 250:
            continue
        require(tr.mature.max() < cutoff < pd.Timestamp(year, 1, 1), "Training overlap")
        fitted[year] = {}
        for name, cols in MODELS.items():
            result = fit(tr, y[1 if name == "one" else 4][rows_used], tr.signal, cols)
            if name == "one" and year >= 2005:
                old = ref[str(year)]["full"]
                require(old["inputs"] == cols, "Changed features")
                for field in ["center", "scale", "coef"]:
                    np.testing.assert_allclose(
                        result[field],
                        old[field],
                        atol=1e-10,
                        rtol=0,
                        err_msg=f"Fit changed for {year}",
                    )
                result = old
            fitted[year][name] = result
    return fitted, pd.DataFrame(rows)


def predict(t, models, kind):
    t = t.copy()
    t["review"] = t.signal
    year = t.signal.dt.year.clip(upper=2025)
    t["eligible"] = year.isin(models)
    if kind == "ou":
        require(
            np.isfinite(t[PREDICTORS + EXTRAS]).all().all() and t.gap.gt(0).all(),
            "Invalid OU history",
        )
        for name in MODELS:
            t[name] = np.nan
        for yr in year[t.eligible].unique():
            test = year.eq(yr)
            for name, model in models[yr].items():
                t.loc[test, name] = score(model, t.loc[test])
        np.testing.assert_array_equal(t.eligible, t[list(MODELS)].notna().all(axis=1))
    return t
