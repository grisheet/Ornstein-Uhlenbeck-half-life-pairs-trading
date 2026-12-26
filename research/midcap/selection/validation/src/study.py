"""Read the frozen signal panel. Forecasting and accounting remain separate."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from engine import Book, Fills, OPTIONS

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "inputs"
OUT = ROOT / "output"
NAMES = ["prior", "reference", "band1", "band2", "fund", "recent"]
SOURCES = {"prior": "rank", "reference": "rank", "fund": "fund", "recent": "recent"}


def prob(bundle, x):
    z = (
        (x[bundle["features"]].to_numpy() - np.asarray(bundle["mean"]))
        / np.asarray(bundle["scale"])
    ).clip(-6, 6)
    assert np.isfinite(z).all()
    v = []
    for h in (5, 10, 20):
        w = np.array(bundle["weights"]["hit" + str(h)])
        v.append(1 / (1 + np.exp(-w[0] - z @ w[1:])))
    a, b, c = v
    m = (a + b + c) / 3
    left = np.minimum(np.minimum(a, (a + b) / 2), m)
    right = np.maximum(np.maximum(c, (b + c) / 2), m)
    return np.column_stack([left, np.clip(b, left, right), right])


def load(private=None):
    models = json.loads((IN / "timing.json").read_text())
    decisions = pd.read_csv(
        IN / "decisions.csv.gz",
        parse_dates=["signal", "quarter"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    assert (
        decisions.chosen.dtype == bool and (decisions.chosen == (decisions.expected_net > 0)).all()
    )
    assert (decisions.chosen == (decisions.win_prob > decisions.breakeven)).all()
    days = pd.read_csv(IN / "sessions.csv.gz", parse_dates=["date"])
    books = {}
    select = NAMES if private is None else list(private)
    if private is None:
        panel = pd.read_csv(
            IN / "events.csv.gz",
            parse_dates=["signal", "quarter", "mature"],
            dtype={"id_a": str, "id_b": str},
            float_precision="round_trip",
        )
        with np.load(IN / "paths.npz") as z:
            paths = z["path"]
        assert np.array_equal(panel.eid, np.arange(len(paths)))
    for book in select:
        if private is not None:
            panel = pd.read_csv(
                ROOT / "work" / (book + ".csv.gz"),
                parse_dates=["signal", "quarter", "mature"],
                dtype={"id_a": str, "id_b": str},
                float_precision="round_trip",
            )
            panel["eid"] = np.arange(len(panel))
            with np.load(ROOT / "work" / (book + ".npz")) as z:
                paths = z["path"]
        key = "reference" if book.startswith("band") else book
        ix = pd.DatetimeIndex(days.loc[days.book == key, "date"])
        quarters = ix[~ix.to_period("Q").duplicated()]
        tr = decisions.loc[decisions.book.eq(SOURCES[key]) & decisions.quarter.isin(quarters)]
        assert (
            tr.signal.isin(ix).all()
            and (tr.signal.dt.to_period("Q") == tr.quarter.dt.to_period("Q")).all()
        )
        triggers = tr.loc[tr.chosen].groupby("quarter").signal.min().reindex(quarters)
        f = panel[panel.book == book].copy().sort_values(["signal", "rank"]).reset_index(drop=True)
        assert f.quarter.isin(quarters).all()
        assert not f.duplicated(["signal", "rank"]).any() and f["rank"].between(1, 80).all()
        assert (f[["p5", "p10", "p20"]].diff(axis=1).iloc[:, 1:] >= 0).all().all()
        for dt, g in f.groupby("quarter"):
            u = g[["id_a", "id_b"]].drop_duplicates()
            ids = set(u.id_a) | set(u.id_b)
            assert len(ids) == 2 * len(u)
            b = tr.loc[tr.quarter == dt]
            assert not ids.intersection(set(b.id_a) | set(b.id_b))
        assert (
            f.groupby(["quarter", "id_a", "id_b"])
            .signal.transform(lambda x: pd.Series(ix.get_indexer(x), index=x.index).diff())
            .dropna()
            >= 22
        ).all()
        for year, q in f.groupby(f.signal.dt.year):
            if str(year) in models:
                np.testing.assert_allclose(
                    prob(models[str(year)], q), q[["p5", "p10", "p20"]], atol=1.0e-8, rtol=1.0e-7
                )
        np.testing.assert_array_equal(
            f.deadline, np.select([f.p5 >= 0.4, f.p10 >= 0.4], [5, 10], default=20)
        )
        books[book] = Book(book, ix, f, paths[f.eid.to_numpy()], triggers)
    return books


def scenario(book):
    lag = {(a, b): Fills(book, a, b) for a in (1, 2) for b in (1, 2)}
    result = {}
    for name, c in OPTIONS.items():
        fill = lag[c.entry, c.exit]
        result[name] = fill.schedule(c.fee, c.borrow, c.cancel)
    result["all"] = lag[1, 1].schedule(allow=np.ones(len(book.signals), bool))
    return result


def reconcile(book, reference):
    assert book.name in ("prior", "reference")
    x = pd.read_csv(
        IN / "benchmark.csv.gz",
        parse_dates=["signal", "entry", "exit"],
        dtype={"id_a": str, "id_b": str},
    )
    x = x.loc[x.signal.isin(book.days)]
    y = reference.orders()
    keys = ["signal", "id_a", "id_b", "entry", "exit", "reason"]
    m = x.merge(y, on=keys, how="outer", indicator=True, validate="one_to_one")
    assert m._merge.eq("both").all()
    np.testing.assert_allclose(m.net_dollars, m.net, atol=1.0e-9)
    np.testing.assert_allclose(m.notional, m["size"], atol=1.0e-8)
    return len(m)
