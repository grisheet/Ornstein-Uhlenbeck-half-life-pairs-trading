"""Annual forecasts with optional removal of crisis-period training cohorts."""

import json
import numpy as np
import pandas as pd
from core import ROOT, ENTRY, PRIVATE, require, digest, label, fit, score, PREDICTORS


def load():
    require(
        digest(ROOT / "PLAN.md") == (ROOT / "PLAN.sha256").read_text().split()[0],
        "Experiment plan changed",
    )
    for k, v in json.loads((PRIVATE / "hashes.json").read_text()).items():
        require(digest(PRIVATE / k) == v, "Modified input " + k)
    f = pd.read_csv(
        PRIVATE / "events.csv.gz",
        parse_dates=["signal", "mature", "quarter"],
        float_precision="round_trip",
    )
    dates = pd.DatetimeIndex(
        pd.read_csv(PRIVATE / "sessions.csv.gz", parse_dates=["date"]).date
    )
    with np.load(PRIVATE / "marks.npz") as z:
        p = z["p"].astype(float)
    require(
        dates.is_monotonic_increasing
        and dates.is_unique
        and f.eid.is_unique
        and p.shape == (len(f), 7, 4),
        "Wrong calendar, ids or shapes",
    )
    ix = dates.get_indexer(f.signal)
    require((ix >= 0).all() and (dates[ix + 22] == f.mature).all(), "Wrong maturity")
    np.testing.assert_array_equal(f[["price_long", "price_short"]], p[:, 0, 2:])
    require(
        (f.eligible).all()
        and (p[:, 0, 2:] > 0).all()
        and np.isfinite(f[PREDICTORS]).all().all(),
        "Invalid signal",
    )
    for _, g in f[~f.book.eq("rank")].groupby("quarter"):
        pairs = g[["id_a", "id_b"]].drop_duplicates()
        require(
            len(set(pairs.id_a) | set(pairs.id_b)) == 2 * len(pairs),
            "Shared names in target quarter",
        )
    f["review"] = f.signal
    return f, p, dates


def annual(f, p, dates, omit=()):
    ref = json.loads((ENTRY / "reference/early_models.json").read_text())
    y = label(p, holding=1)
    t = f[~f.book.eq("rank")].copy()
    rows = []
    models = {}
    for year in range(1985, 2025):
        cutoff = dates[dates < pd.Timestamp(year, 1, 1)][-5]
        train = (
            f.book.eq("rank")
            & f.signal.ge(pd.Timestamp(year - 15, 1, 1))
            & f.mature.lt(cutoff)
            & ~f.signal.dt.year.isin(omit)
        )
        test = t.signal.dt.year.eq(year)
        require(
            f.mature[train].max() < cutoff and cutoff < pd.Timestamp(year, 1, 1),
            "Overlap",
        )
        rows.append(
            dict(
                year=year,
                earliest=f.signal[train].min(),
                last_seen=f.mature[train].max(),
                embargo=cutoff,
                n_train=train.sum(),
                test=test.sum(),
                available=train.sum() >= 250,
            )
        )
        if train.sum() < 250:
            continue
        fold = {}
        for method, cols in [("constant", []), ("full", PREDICTORS)]:
            model = fit(f[train], y[train], f.signal[train], cols)
            if not omit and year >= 2005:
                old = ref[str(year)][method]
                require(old["inputs"] == cols, "Feature drift")
                for field in ["center", "scale", "coef"]:
                    np.testing.assert_allclose(
                        model[field],
                        old[field],
                        atol=1e-10,
                        rtol=0,
                        err_msg=f"{year} coefficient mismatch",
                    )
                model = old
            fold[method] = model
            t.loc[test, method] = score(model, t[test])
        models[year] = fold
    t["outcome"] = y[t.index]
    t["eligible"] = t.full.notna() & ~t.signal.dt.year.isin(omit)
    return t, pd.DataFrame(rows), models
