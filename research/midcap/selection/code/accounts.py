"""Run the registered comparisons with the pre-existing portfolio engine."""

import numpy as np
import pandas as pd
from bands import IN, OUT
from portfolio import metrics, positions

PERIODS = {
    "decision": ("rank", 2015, 2024),
    "first": ("rank", 2005, 2014),
    "full": ("rank", 2005, 2024),
    "fund": ("fund", 2020, 2024),
    "recent": ("recent", 2025, 2026),
    "large": ("large", 2005, 2024),
    "small": ("small", 2005, 2024),
    "lower": ("lower", 2005, 2024),
}


def open_data():
    ev = pd.read_csv(
        OUT / "scored_events.csv.gz",
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    cal = pd.read_csv(IN / "calendar.csv.gz", parse_dates=["date"])
    with np.load(IN / "marks.npz") as z:
        paths = z["path"]
    assert ev.eid.is_unique and ev.chosen.dtype == bool and ev.accept.dtype == bool
    return ev, cal, paths


def cohort(ev, cal, group, kind):
    book, start, end = PERIODS[group]
    f = ev[(ev.kind == kind) & (ev.book == book) & ev.signal.dt.year.between(start, end)].copy()
    dates = cal.loc[(cal.book == book) & cal.date.dt.year.between(start, end), "date"]
    f = f.sort_values(["signal", "rank"]).reset_index(drop=True)
    ix = pd.DatetimeIndex(dates)
    assert ix.is_monotonic_increasing and ix.is_unique
    assert (ix[ix.get_indexer(f.signal) + 22] == f.mature).all()
    return f, ix


def account(f, ix, path, rule, omit=None):
    """All rule choices are made on information available at signal close."""
    z = f.copy()
    if rule == "all":
        z["accept"] = True
    elif rule != "old":
        z["accept"] = z.chosen
    if rule != "old":
        z["est_net"] = z.expected_net
    scenario = {
        "double": "double",
        "gross": "gross",
        "late": "late",
        "gap0": "zero_gap",
        "gap100": "full_gap",
    }.get(rule, "candidate")
    r, orders, stats, ex = positions(z, ix, path, scenario, omit)
    orders["rule"] = stats["rule"] = rule
    return r, orders, stats, ex


def run():
    ev, cal, paths = open_data()
    summary = []
    daily = []
    ledgers = []
    sensitivity = []
    annual = []
    attrib = []
    for group in PERIODS:
        for kind in ["ou", "shock"]:
            q, ix = cohort(ev, cal, group, kind)
            path = paths[q.eid.to_numpy()]
            series = pd.DataFrame(dict(group=group, kind=kind, date=ix))
            controls = ["all", "old"] if kind == "ou" else ["all"]
            for rule in ["new", *controls, "double", "late", "gross", "gap0", "gap100"]:
                r, t, stats, ex = account(q, ix, path, rule)
                series[rule] = r
                if rule in ("new", "old", "all"):
                    series["exposure_" + rule] = ex
                stats["net_per_gross"] = t.net_return_on_gross.mean()
                summary.append(dict(group=group, kind=kind, **stats))
                if rule == "new":
                    for lab, k in [
                        ("trade", t.eid),
                        ("pair", t.id_a + "|" + t.id_b),
                        ("year", t.entry.dt.year),
                    ]:
                        if not len(t):
                            continue
                        best = t.net_dollars.groupby(k).sum().idxmax()
                        killed = t.loc[k == best, "eid"]
                        rr, _, st, _ = account(q, ix, path, "new", set(killed))
                        sensitivity.append(
                            dict(
                                group=group,
                                kind=kind,
                                excluded=lab,
                                identifier=best,
                                removed=len(killed),
                                **st,
                            )
                        )
                if rule in ("new", "old", "all", "double", "late"):
                    for yr in sorted(set(ix.year)):
                        sel = t[t.entry.dt.year == yr]
                        annual.append(
                            dict(
                                group=group,
                                kind=kind,
                                rule=rule,
                                year=yr,
                                trades=len(sel),
                                wins=(sel.net_dollars > 0).sum(),
                                **metrics(r[ix.year == yr]),
                            )
                        )
                    for reason, u in t.groupby("reason"):
                        attrib.append(
                            dict(
                                group=group,
                                kind=kind,
                                rule=rule,
                                exit=reason,
                                n=len(u),
                                gross=u.gross_dollars.sum(),
                                fees=u.fees_dollars.sum(),
                                borrow=u.borrow_dollars.sum(),
                                net=u.net_dollars.sum(),
                            )
                        )
                if group not in ("decision", "first"):
                    ledgers.append(t.assign(group=group, kind=kind))
            daily.append(series)
        print("Simulation complete", group, flush=True)
    tables = pd.DataFrame(summary)
    ts = pd.concat(daily, ignore_index=True)
    # No positions extend across quarter or year boundaries.
    for kind in ["ou", "shock"]:
        for r in tables[tables.kind == kind].rule.unique():
            full = ts[(ts.kind == kind) & (ts.group == "full")].set_index("date")[r]
            parts = (
                ts[(ts.kind == kind) & ts.group.isin(["decision", "first"])]
                .set_index("date")[r]
                .sort_index()
            )
            np.testing.assert_allclose(full, parts, atol=1e-12)
    prev = pd.read_csv(IN / "prior_daily.csv.gz", parse_dates=["date"])
    for group in ["full", "fund", "recent"]:
        for k, column in [("old", "candidate"), ("all", "timing")]:
            old = prev[prev["sample"] == ("main" if group == "full" else group)].set_index("date")[
                column
            ]
            new = ts[(ts.kind == "ou") & (ts.group == group)].set_index("date")[k]
            assert old.index.equals(new.index)
            np.testing.assert_allclose(old, new, rtol=1e-9, atol=1e-11)
    for file, data in [
        ("performance", tables),
        ("influence", pd.DataFrame(sensitivity)),
        ("years", pd.DataFrame(annual)),
        ("exits", pd.DataFrame(attrib)),
    ]:
        data.to_csv(OUT / (file + ".csv"), index=False)
    for file, data in [("daily", ts), ("orders", pd.concat(ledgers, ignore_index=True))]:
        data.to_csv(
            OUT / (file + ".csv.gz"), index=False, compression={"method": "gzip", "mtime": 0}
        )
    print("Prior daily accounts and split periods verified")


if __name__ == "__main__":
    run()
