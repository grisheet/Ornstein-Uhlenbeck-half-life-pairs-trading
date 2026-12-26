"""Separate calendar-only follow-up. No fitted parameters are changed."""

import json
from dataclasses import replace
import numpy as np
import pandas as pd
from policy import IN, OUT, GZIP, review, as_book
from accounts import books
from engine import Fills, OPTIONS
from scalar import ledger

NAMES = ["upper", "lower"]


def additional(models, ix):
    events = pd.read_csv(
        IN / "additional.csv.gz",
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    with np.load(IN / "additional.npz") as z:
        paths = z["path"]
    assert np.array_equal(events.eid, np.arange(len(paths)) + 100000)
    for year, q in events.groupby(events.signal.dt.year):
        m = models[str(year)]
        for h in (0, 5, 10):
            x = paths[q.index, :h] if h else None
            events.loc[q.index, "score" + str(h)] = review(m[str(h)], q, x)
    events["direct_approval"] = events.score0.gt(0)
    events["deadline"] = np.where(events.score5.gt(0), np.where(events.score10.gt(0), 20, 10), 5)
    for name in NAMES:
        f = events[events.book == name].sort_values(["signal", "rank"])
        for _, q in f.groupby("quarter"):
            unique = q[["id_a", "id_b"]].drop_duplicates()
            assert len(unique) <= 80 and len(set(unique.id_a) | set(unique.id_b)) == 2 * len(
                unique
            )
        yield as_book(name, ix, f, paths[f.index])


def calculate(b):
    f = b.signals
    simple = replace(b, timed=True, signals=f.assign(deadline=4))
    d = pd.DataFrame(index=b.days)
    stats = []
    trades = []
    for case in ("standard", "gross", "double", "late", "joint", "all", "review"):
        op = OPTIONS.get(case, OPTIONS["standard"])
        temp = simple
        if case == "all":
            temp = replace(simple, signals=simple.signals.assign(direct_approval=True))
        if case == "review":
            temp = b
        a = Fills(temp, op.entry, op.exit).schedule(op.fee, op.borrow)
        equity, risk, rows, counts = ledger(temp, op)
        np.testing.assert_allclose(equity, np.cumprod(1 + a.daily), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(risk, a.gross, atol=1e-11)
        o = a.orders().drop(columns=["activation"])
        for x, u in zip(o.itertuples(), rows, strict=True):
            eid, i, j, reason, size, net = u
            assert (x.eid, x.entry, x.exit, x.reason) == (eid, b.days[i], b.days[j], reason)
            assert abs(x.net - net * 10000) < 1.0e-8 and abs(x.size - size * 10000) < 1.0e-7
        if case != "review":
            assert o.days[o.reason != "gap"].eq(4).all()
        if case == "standard":
            trades.append(o.assign(group=b.name))
        d[case] = a.daily
        d[case + "_x"] = a.gross
        stats.append(dict(group=b.name, case=case, **a.stats))
    return d, stats, trades


def tests(d, n=30000):
    q = d[["standard", "standard_x", "all", "all_x", "joint", "review"]].copy()
    q["n"] = 1
    q = q.groupby(q.index.to_period("Q")).sum().to_numpy()
    assert len(q) == 80

    def means(x):
        a, g, z, u, s, r, count = x.T
        assert u.min() > 0
        return np.column_stack([a, s, a - z * g / u, a - r]) * 252 / count[:, None]

    estimate = means(q.sum(axis=0, keepdims=True))[0]
    for size in [4, 8]:
        rng = np.random.default_rng(8192 + size)
        circ = sum(np.roll(q, -i, axis=0) for i in range(size))
        boot = means(circ[rng.integers(0, len(q), size=(n, 80 // size))].sum(axis=1))
        for i, measure in enumerate(["net", "stress", "over_matched", "over_review"]):
            lo, hi = np.quantile(boot[:, i], [0.00625, 0.99375])
            yield dict(
                measure=measure,
                estimate=estimate[i],
                block=size,
                draws=n,
                adjusted_low=lo,
                adjusted_high=hi,
            )


def run():
    models = json.loads((OUT / "models.json").read_text())
    old = {b.name: b for b in books()}
    ds = {}
    totals = []
    stats = []
    orders = []
    for b in [old["rank"], old["cross"], *additional(models, old["rank"].days)]:
        d, r, o = calculate(b)
        ds[b.name] = d
        stats.extend(r)
        orders.extend(o)
        print("Tested fixed holding interval", b.name, flush=True)
    ds["combined"] = (ds["upper"] + ds["lower"]) * 0.5
    refs = pd.read_csv(OUT / "summary.csv").set_index("group")
    for name, d in ds.items():
        assert np.isfinite(d).all().all()
        ratio = d.standard_x.mean() / d.all_x.mean()
        d["matched"] = d["all"] * ratio
        row = {k: (1 + d[k]).prod() - 1 for k in d.columns if not k.endswith("_x")}
        if name in ("rank", "cross"):
            np.testing.assert_allclose(row["review"], refs.loc[name, "standard"], atol=1.0e-12)
        records = [
            s
            for s in stats
            if s["case"] == "standard" and s["group"] in (NAMES if name == "combined" else [name])
        ]
        totals.append(
            dict(
                group=name,
                signals=sum(x["signals"] for x in records),
                trades=sum(x["trades"] for x in records),
                exposure=d.standard_x.mean(),
                multiplier=ratio,
                **row,
            )
        )
    pd.DataFrame(list(tests(ds["combined"]))).to_csv(OUT / "short_intervals.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "short_accounts.csv", index=False)
    pd.DataFrame(totals).to_csv(OUT / "short_summary.csv", index=False)
    pd.concat(orders, ignore_index=True).to_csv(OUT / "short_trades.csv", index=False)
    pd.concat([v.assign(group=k) for k, v in ds.items()]).to_csv(
        OUT / "short_daily.csv.gz", index_label="date", compression=GZIP
    )


if __name__ == "__main__":
    run()
