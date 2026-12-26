"""Older chronological replication. Train entirely on earlier data, from 1970. See HISTORY.md."""

import numpy as np
import pandas as pd
from accounts import account
from bands import IN, OUT
from calendar_check import BOOKS, flags, opening_days
from forecast import fit, simul, training
from inference import err, sums
from panel import assign_timing
from selector import decide, estimate, labels as profit_labels
from trades import labels as timing_labels

PERIODS = {"1985-1994": (1985, 1994), "1995-2004": (1995, 2004), "1985-2004": (1985, 2004)}


def data():
    x = pd.read_csv(
        IN / "history_events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["signal", "quarter", "mature"],
        float_precision="round_trip",
    )
    days = pd.read_csv(IN / "history_calendar.csv.gz", parse_dates=["date"])
    with np.load(IN / "history_paths.npz") as z:
        paths = z["path"]
    assert np.array_equal(x.eid, np.arange(len(paths))) and x.kind.eq("ou").all()
    for name, g in x.groupby("book"):
        ix = pd.DatetimeIndex(days.loc[days.book == name, "date"])
        loc = ix.get_indexer(g.signal)
        assert ix.is_monotonic_increasing and ix.is_unique
        assert loc.min() >= 0 and (ix[loc + 22] == g.mature).all()
        assert (g.quarter.dt.to_period("Q") == g.mature.dt.to_period("Q")).all()
    return x, days, paths


def check_overlap(timed, paths):
    later = pd.read_csv(
        IN / "events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["signal"],
        float_precision="round_trip",
    )
    keys = ["signal", "id_a", "id_b"]
    lhs = timed[timed.book.eq("rank") & (timed.signal.dt.year >= 1995)]
    rhs = later[later.book.eq("rank") & later.kind.eq("ou") & (later.signal.dt.year < 2005)]
    j = lhs.merge(rhs, on=keys, how="outer", indicator=True, validate="one_to_one")
    assert j._merge.eq("both").all()
    for k in ["p5", "p10", "p20", "deadline", "gap", "est_net", "primary"]:
        np.testing.assert_allclose(
            j[k + "_x"].astype(float), j[k + "_y"].astype(float), atol=1.0e-9, rtol=1.0e-7
        )
    with np.load(IN / "marks.npz") as z:
        np.testing.assert_array_equal(paths[j.eid_x], z["path"][j.eid_y])
    print(
        "Matched",
        len(j),
        "earlier 1995-2004 opportunities with their prior timing forecasts and paths.",
    )


def predictions(events, cal, paths):
    logs = []
    base = events[events.primary & events.book.eq("rank")].reset_index(drop=True)
    b = base.merge(timing_labels(base, paths[base.eid]), on="eid", validate="one_to_one")
    assert np.isfinite(b[["ret5", "ret10", "ret20"]].to_numpy()).all()
    fits = {}
    for year in range(1980, 2005):
        t, cut = training(b, cal, year)
        assert (
            t.mature.max() < cut < pd.Timestamp(year, 1, 1)
            and t.primary.all()
            and t.book.eq("rank").all()
        )
        fits[str(year)] = fit(t)
        logs.append(
            dict(
                stage="timing",
                year=year,
                examples=len(t),
                first=t.signal.min(),
                last_mature=t.mature.max(),
                before=cut,
            )
        )
    timed = assign_timing(events[events.signal.dt.year >= 1980], fits)
    check_overlap(timed, paths)
    lab = profit_labels(timed, paths)
    full = timed.join(lab, on="eid", validate="one_to_one")
    out = []
    for year in range(1985, 2005):
        t, cut = training(full, cal, year)
        t = t[t.filled]
        target = timed[timed.primary & (timed.signal.dt.year == year)]
        assert t.mature.max() < cut <= target.signal.min() and t.book.eq("rank").all()
        assert not set(t.eid).intersection(target.eid)
        model = estimate(t)
        logs.append(
            dict(
                stage="profit",
                year=year,
                examples=len(t),
                first=t.signal.min(),
                last_mature=t.mature.max(),
                before=cut,
            )
        )
        out.append(target.join(decide(model, target)))
    tests = pd.concat(out, ignore_index=True)
    probes = timing_labels(tests, paths[tests.eid])
    test = tests.merge(probes, on="eid", validate="one_to_one")
    mc = simul(
        abs(test.gap.to_numpy()) / test.innovation.to_numpy(), np.exp(test.speed.to_numpy())
    )
    test = test.join(mc)
    test["later"] = flags(test, opening_days(test))
    pd.DataFrame(logs).to_csv(OUT / "history_training.csv", index=False)
    return test


def uncertainty(d):
    original = d["calendar"]
    sub = pd.DataFrame(dict(calendar=original, change=original - d["all"], days=1))
    arr = sub.groupby(sub.index.to_period("Q")).sum().to_numpy()
    assert arr.shape == (80, 3)
    rows = []
    for k in [4, 8]:
        z = sums(arr, k, np.random.default_rng(5401 + k), n=30_000)
        for i, measure in enumerate(["annual_mean", "annual_vs_all"]):
            vals = z[:, i] * 252 / z[:, -1]
            lo, hi = np.quantile(vals, [0.0125, 0.9875])
            rows.append(
                dict(
                    group="lower",
                    window="1985-2004",
                    measure=measure,
                    block=k,
                    point=arr[:, i].sum() * 252 / arr[:, -1].sum(),
                    adjusted_low=lo,
                    adjusted_high=hi,
                )
            )
    return rows


def run():
    x, days, paths = data()
    ix = pd.DatetimeIndex(days.loc[days.book.eq("rank"), "date"])
    v = predictions(x, ix, paths)
    v.to_csv(
        OUT / "history_scored.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    tables = []
    timing = []
    ledgers = []
    daily = []
    for name, (start, end) in PERIODS.items():
        for book in BOOKS:
            ds = pd.DatetimeIndex(
                days.loc[days.book.eq(book) & days.date.dt.year.between(start, end), "date"]
            )
            f = (
                v.loc[v.book.eq(book) & v.signal.dt.year.between(start, end)]
                .sort_values(["signal", "rank"])
                .reset_index(drop=True)
            )
            price = paths[f.eid.to_numpy()]
            z = f.loc[f.observed20]
            timing.append(
                dict(
                    window=name,
                    group=book,
                    signals=len(f),
                    complete=len(z),
                    observed10=z.hit10.mean(),
                    predicted10=z.p10.mean(),
                    ou10=z.ou10.mean(),
                    walk10=z.walk10.mean(),
                    model=err(z, "p").mean(),
                    ou=err(z, "ou").mean(),
                    walk=err(z, "walk").mean(),
                )
            )
            traces = pd.DataFrame(index=ds)
            for which, take in [
                ("calendar", f.later),
                ("selector", f.chosen),
                ("all", np.ones(len(f), bool)),
            ]:
                t = f.assign(chosen=take)
                rec = dict(window=name, group=book, rule=which)
                for scenario in ["new", "double", "late", "gross"]:
                    r, ledger, summary, _ = account(t, ds, price, scenario)
                    rec["standard" if scenario == "new" else scenario] = summary["total"]
                    if scenario != "new":
                        continue
                    traces[which] = r
                    qr = (1 + traces[which]).groupby(ds.to_period("Q")).prod() - 1
                    rec.update(
                        {
                            key: summary[key]
                            for key in [
                                "signals",
                                "approved",
                                "trades",
                                "wins",
                                "denied_cap",
                                "unfilled",
                                "midpoint_trades",
                                "missing_exit",
                                "drawdown",
                                "annual_avg",
                                "avg_gross",
                                "net_per_gross",
                            ]
                        }
                    )
                    rec.update(
                        active_quarters=ledger.quarter.nunique(),
                        best_quarter=str(qr.idxmax()),
                        without_best_quarter=(1 + summary["total"]) / (1 + qr.max()) - 1,
                    )
                    if which == "calendar":
                        assert (ledger.signal > ledger.quarter.map(opening_days(v))).all()
                    if name == "1985-2004":
                        ledgers.append(ledger.assign(group=book, rule=which))
                tables.append(rec)
            if name == "1985-2004":
                daily.append(traces.assign(group=book, date=ds))
                if book == "lower":
                    pd.DataFrame(uncertainty(traces)).to_csv(
                        OUT / "history_intervals.csv", index=False
                    )
    results = pd.DataFrame(tables)
    for key in ["standard", "double", "late", "gross"]:
        table = results.pivot(index=["group", "rule"], columns="window", values=key)
        np.testing.assert_allclose(
            (1 + table["1985-1994"]) * (1 + table["1995-2004"]),
            1 + table["1985-2004"],
            atol=1.0e-10,
        )
    results.to_csv(OUT / "history_accounts.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT / "history_timing.csv", index=False)
    pd.concat(ledgers).to_csv(
        OUT / "history_trades.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.concat(daily).to_csv(
        OUT / "history_daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Earlier sample", len(v), "primary signals with separately trained models.")


if __name__ == "__main__":
    run()
