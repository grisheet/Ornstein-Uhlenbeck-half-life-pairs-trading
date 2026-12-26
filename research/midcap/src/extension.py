"""Supplement late-quarter observations without altering the main assessment."""

import json

import numpy as np
import pandas as pd

from forecast import predict
from panels import CACHE, IN, OUT, R, source
from signals import events
from trades import labels, simulate


def pending():
    with np.load(CACHE / "recent-202610.npz") as f:
        ds = pd.DatetimeIndex(f["dates"])
        x = events(ds, f["names"], f["returns"], f["prices"], "recent", cutoff="2026-11-30")[0]
    cohort = pd.DataFrame(x)
    return cohort[cohort.mature.isna()].reset_index(drop=True)


def ingest(names):
    import prepare_recent
    from quotes import retrieve

    prepare_recent.END = "2026-12-23"
    retrieve(names)
    closes = {t: prepare_recent.load(t, R / "raw") for t in names}
    for t, arr in closes.items():
        assert arr is not None and arr.index[-1] == pd.Timestamp(prepare_recent.END), t
        if not np.isfinite(arr.adj.iloc[-1]) and (R / "raw" / (t + "-check.json")).exists():
            # Short-range re-request of the same public series, checked against the overlapping dates.
            fresh = prepare_recent.load(t + "-check", R / "raw")
            np.testing.assert_allclose(
                fresh.adj.iloc[:-1], arr.adj.reindex(fresh.index[:-1]), rtol=2e-5
            )
            arr.loc[fresh.index[-1]] = fresh.iloc[-1]
    out = pd.concat([a.loc["2026-11-01":].assign(symbol=s) for s, a in closes.items()])
    out.to_csv(IN / "extension.csv", index_label="date")


def run(download=False):
    e = pending()
    pred = predict(json.loads((OUT / "fitted_models.json").read_text())["2026"], e)
    if download:
        ingest(sorted(set(e.id_a) | set(e.id_b)))
    ext = pd.read_csv(IN / "extension.csv", index_col=0, parse_dates=True)
    adj = ext.pivot(columns="symbol", values="adj")
    raw = ext.pivot(columns="symbol", values="last")
    old = source("adj")
    past = adj.index.intersection(old.index)
    delta = (
        np.abs(
            old.loc[past, adj.columns].pct_change(fill_method=None)
            - adj.loc[past].pct_change(fill_method=None)
        )
        .max()
        .max()
    )
    assert delta < 0.0001
    paths = []
    ds = []
    for row in e.itertuples():
        cols = [row.id_a, row.id_b] if row.gap < 0 else [row.id_b, row.id_a]
        ret = adj.loc[row.signal :, cols].pct_change(fill_method=None).iloc[1:23]
        assert len(ret) == 22 and ret.notna().all().all()
        ds.append(ret.index)
        paths.append(np.column_stack((ret.to_numpy(), raw.loc[ret.index, cols].to_numpy())))
    p = np.stack(paths)
    e["eid"] = np.arange(len(e))
    y = labels(e, p)
    tr, _, _ = simulate(p, abs(e.gap.to_numpy()), pred.deadline)
    d = pd.concat(
        [
            e[["id_a", "id_b", "signal", "first_fill"]],
            pred[["p5", "p10", "p20", "deadline", "accept"]],
            y[["hit5", "hit10", "hit20"]],
            tr[["reason", "net"]],
        ],
        axis=1,
    )
    d["mature"] = [i[-1] for i in ds]
    d["hypothetical_exit"] = [i[j - 1] for i, j in zip(ds, tr.exit_day)]
    d["max_overlap_return_drift"] = delta
    d.to_csv(OUT / "extension.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    import sys

    run("--download" in sys.argv)
