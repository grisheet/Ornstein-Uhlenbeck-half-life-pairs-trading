"""Match each archived OU signal to both raw legs. All last-seen data are audit-only."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from base import PRIVATE, require, digest, GZIP
from estimation import historical_inputs
from panels import historical
from formation import pairs
from audit import read_year, EXPECTED


def classify(px, ret, after):
    return np.select(
        [
            px < 0,
            ret == -1,
            ~np.isfinite(px) | (px == 0),
            ~np.isfinite(ret) | (ret < -1),
        ],
        [
            "midpoint",
            "total_loss",
            np.where(after, "price_gap", "last_seen"),
            "return_gap",
        ],
        default="ok",
    )


def last_seen(cache):
    require(digest(cache / "raw/history.zip") == EXPECTED, "Archive changed")
    seen = np.zeros(1000000, dtype=int)
    for year in range(1968, 2025):
        a = read_year(cache, year)
        mask = np.isfinite(a["prc"]) & (abs(a["prc"]) > 0)
        ids = a["id"][mask]
        require(ids.min() > 0 and ids.max() < len(seen), "Unexpected identifier")
        np.maximum.at(seen, ids, a["d"][mask])
    return seen


def trace(t, p, panel, last, training=False):
    dates, names, r, px, book, end = panel
    stamps = dates.strftime("%Y%m%d").astype(int).to_numpy()
    latest = last[names.astype(int)]
    valid = np.isfinite(r) & (r > -1) & (px > 0)
    formation = (
        (px[251] >= 5)
        & ((px[:252] > 0).mean(0) >= 0.95)
        & (np.isfinite(r[:252]) & (r[:252] > -1)).all(0)
    )
    ended = latest < stamps[-1]
    stats = dict(
        quarter=dates[252],
        book=book,
        members=len(names),
        usable=formation.sum(),
        midpoint_at_formation=(px[251] < 0).sum(),
        end_before_close=ended.sum(),
        usable_end=(ended & formation).sum(),
        incomplete=((~valid[252:]).any(0) & formation).sum(),
        signals=len(t),
    )
    rows = []
    lookup = []
    order = np.argsort(names)
    basket = None if training or book == "leaders" else set(names[:400])
    edges, _, _ = pairs(
        r[:252, order].astype(float),
        px[:252, order].astype(float),
        names[order],
        basket,
    )
    for e in t.itertuples():
        i = dates.get_loc(e.signal)
        if training:
            ids = pd.Index(names).get_indexer([e.a, e.b])
            require(ids.min() >= 0, "Training identifier absent")
        else:
            a, b, _ = edges[e.rank - 1]
            ids = order[[a, b]]
        marks = p[e.Index]
        if not np.array_equal(px[i, ids], marks[0, 2:]) or not np.array_equal(
            r[i, ids], marks[0, :2]
        ):
            ids = ids[::-1]
        np.testing.assert_array_equal(
            np.column_stack([r[i : i + 7, ids], px[i : i + 7, ids]]), marks
        )
        state = classify(
            marks[:, 2:], marks[:, :2], latest[ids][None, :] >= stamps[i : i + 7, None]
        )
        require((state[0] == "ok").all(), "Invalid signal close")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = marks[1:, 2:] / marks[:-1, 2:] / (1 + marks[1:, :2])
        mismatch = (state[:-1] == "ok") & (state[1:] == "ok") & (abs(ratio - 1) > 0.01)
        for j, side in enumerate(["long", "short"]):
            rows.append(
                dict(
                    eid=e.eid,
                    side=side,
                    book=book,
                    signal=e.signal,
                    quarter=e.quarter,
                    prior_midpoints=int((px[i - 251 : i + 1, ids[j]] < 0).sum()),
                    stale21=int((r[i - 20 : i + 1, ids[j]] == 0).sum()),
                    ends_in_quarter=bool(ended[ids[j]]),
                    **{f"m{k}": state[k, j] for k in range(1, 7)},
                    **{f"basis{k}": bool(mismatch[k - 1, j]) for k in range(1, 7)},
                )
            )
            lookup.append(
                dict(
                    eid=e.eid,
                    side=side,
                    permno=names[ids[j]],
                    last_price=latest[ids[j]],
                    signal=e.signal,
                )
            )
    return rows, stats, lookup


def run(cache):
    seen = last_seen(cache)
    tr, test = historical_inputs()
    t, p = test["ou"]
    f, m, _ = tr
    allrows = []
    panels = []
    private = []

    def collect(*args):
        a, b, c = trace(*args)
        allrows.extend(a)
        panels.append(b)
        private.extend(c)

    raw = (
        pd.read_csv(
            Path(__file__).resolve().parents[1] / "midcap/payoff/inputs/events.csv.gz",
            usecols=["book", "id_a", "id_b", "rank", "signal", "quarter"],
            dtype={"id_a": str, "id_b": str},
            parse_dates=["signal", "quarter"],
        )
        .query("book=='rank'")
        .reset_index(drop=True)
    )
    np.testing.assert_array_equal(
        f[["signal", "quarter", "rank"]], raw[["signal", "quarter", "rank"]]
    )
    f = f.assign(a=raw.id_a, b=raw.id_b)
    for q, g in f.groupby("quarter"):
        with np.load(cache / f"cache/rank-{q:%Y%m}.npz") as z:
            days = pd.DatetimeIndex(z["dates"]).as_unit("ns")
            collect(
                g,
                m,
                (days, z["names"], z["returns"], z["prices"], "rank", days[-1]),
                seen,
                True,
            )
    print("Verified training", len(allrows), flush=True)
    by = t.groupby(["quarter", "book"]).indices
    for panel in historical(cache):
        key = panel[0][252], panel[4]
        collect(t.iloc[by.get(key, [])], p, panel, seen)
    legs = pd.DataFrame(allrows)
    require(
        len(legs) == 2 * (6376 + 8004) and not legs.duplicated(["eid", "side"]).any(),
        "Bad pairing",
    )
    PRIVATE.mkdir(exist_ok=True)
    files = {}
    for name, table in [
        ("legs", legs),
        ("panels", pd.DataFrame(panels)),
        ("crosswalk", pd.DataFrame(private)),
    ]:
        file = PRIVATE / (name + ".csv.gz")
        table.to_csv(file, index=False, compression=GZIP)
        if name != "crosswalk":
            files[file.name] = digest(file)
    (PRIVATE / "lineage.json").write_text(json.dumps(files, indent=2))
    print(legs[[f"m{k}" for k in range(1, 7)]].apply(pd.Series.value_counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
