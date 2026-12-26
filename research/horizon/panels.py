"""Rebuild original events and an independent rolling mean comparison."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from foundation import (
    PRIVATE,
    KEY,
    GZIP,
    digest,
    require,
    features,
    risk_only,
    benchmark,
    check_plan,
    PREDICTORS,
)
from assemble import ranking, read_year, BANDS, training
from formation import pairs, form
from prediction import load
from calendar_test import late_sample


def historical(cache):
    memo = {}
    for yr in range(1985, 2025):
        memo = {
            y: memo[y] if y in memo else read_year(cache, y)
            for y in range(yr - 2, yr + 1)
        }
        days = np.unique(np.concatenate([np.unique(v["d"]) for v in memo.values()]))
        dates = pd.to_datetime(days, format="%Y%m%d")
        chunks = []
        for month in [1, 4, 7, 10]:
            q = pd.Timestamp(yr, month, 1)
            i, j = dates.searchsorted([q, q + pd.DateOffset(months=3)])
            prior = memo[dates[i - 1].year]
            members = ranking(prior[prior["d"] == days[i - 1]])[:3300]
            require(len(np.unique(members)) == 3300, "Incomplete universe")
            chunks.append((i, j, members))
        names = pd.Index(np.unique(np.concatenate([v[-1] for v in chunks])))
        cal = pd.Index(days)
        array = np.full((len(days), len(names), 2), np.nan, np.float32)
        for v in memo.values():
            idx = names.get_indexer(v["id"])
            ok = idx >= 0
            array[cal.get_indexer(v["d"][ok]), idx[ok]] = np.column_stack(
                [v["ret"][ok], v["prc"][ok]]
            )
        for i, j, members in chunks:
            for book, (lo, hi) in BANDS.items():
                ids = members[lo:hi]
                ret, px = array[i - 252 : j, names.get_indexer(ids)].transpose(2, 0, 1)
                yield dates[i - 252 : j], ids.astype(str), ret, px, book, dates[j - 1]
        print("Panel reconstruction", yr, flush=True)


def plain_hits(ret, px, edges, last):
    """Generate chronological raw-spread crossings on the fixed disjoint pairs."""
    if not edges:
        return []
    a, b, _ = map(np.array, zip(*edges, strict=True))
    good = np.isfinite(ret) & (ret > -1)
    logs = np.log1p(np.where(good, ret, 0.0).astype(float))
    x = (logs[:, a] - logs[:, b]).cumsum(0)
    w = np.lib.stride_tricks.sliding_window_view(x, 252, axis=0)
    z = (w[:, :, -1] - w.mean(2)) / np.maximum(w.std(2), 1e-12)
    good[252:] &= np.isfinite(px[252:]) & (px[252:] != 0)
    ok = np.logical_and.accumulate(good[:, a] & good[:, b], axis=0)
    hit = (abs(z[:-1]) < 2) & (abs(z[1:]) > 2) & (abs(z[1:]) < 3.5)
    valid = (
        hit[: last - 252] & ok[252:last] & (px[252:last, a] > 0) & (px[252:last, b] > 0)
    )
    previous = np.full(len(edges), -1000)
    rows = []
    for u, k in zip(*np.where(valid), strict=True):
        at = u + 252
        if at - previous[k] < 22:
            continue
        previous[k] = at
        legs = [a[k], b[k]] if z[u + 1, k] < 0 else [b[k], a[k]]
        rows.append((at, k + 1, legs))
    return rows


def events(panel):
    dates, names, ret, px, book, end = panel
    order = np.argsort(names)
    basket = set(names[:400]) if book in {"upper", "lower", "small", "bridge"} else None
    names = names[order]
    r = ret[:, order].astype(float)
    p = px[:, order].astype(float)
    # The last partially observed quarter also needs four holding days plus lag.
    last = len(dates) - 6
    require(last > 252 and dates[-1] <= end, "Invalid calendar")
    raw, _, info = form(dates, names, r, p, book, basket, through=dates[last - 1])
    edges, _, _ = pairs(r[:252], p[:252], names, basket)
    require(len(edges) == info["core"], "Pair count changed")
    basic = plain_hits(r, p, edges, last)
    # Market construction deliberately retains the original member order.
    market, _ = benchmark(ret, px)
    history = []
    payload = []
    for e in raw:
        i, j, _ = edges[e["rank"] - 1]
        require((names[i], names[j]) == (e["id_a"], e["id_b"]), "Pair order changed")
        legs = [i, j] if e["gap"] < 0 else [j, i]
        history.append((dates.get_loc(e["signal"]), e["rank"], legs))
    for kind, rows in [("ou", history), ("rolling", basic)]:
        if not rows:
            continue
        meta = []
        h = []
        path = []
        m = []
        for at, rank, legs in rows:
            remaining = len(dates) - 1 - at
            if end > dates[-1]:
                from foundation import DATES

                remaining = DATES.get_loc(end) - DATES.get_loc(dates[at])
            require(remaining >= 6, "Insufficient dates")
            meta.append(
                dict(
                    book=book,
                    quarter=dates[252],
                    signal=dates[at],
                    rank=int(rank),
                    window="standard" if remaining >= 22 else "late",
                    id_a=str(names[legs[0]]),
                    id_b=str(names[legs[1]]),
                )
            )
            h.append(r[at - 251 : at + 1, legs])
            m.append(market[at - 251 : at + 1])
            path.append(np.column_stack((r[at : at + 7, legs], p[at : at + 7, legs])))
        a = np.asarray(path)
        method = features if kind == "ou" else risk_only
        extra = method(np.asarray(h), np.asarray(m), a[:, 0, 2:])
        if kind == "ou":
            np.testing.assert_allclose(
                extra.gap, np.abs([e["gap"] for e in raw]), atol=1e-9, rtol=0
            )
        frame = pd.concat([pd.DataFrame(meta), extra], axis=1)
        payload.append((kind, frame, a))
    return payload


def combined(panels):
    data = {"ou": [], "rolling": []}
    for panel in panels:
        for kind, t, p in events(panel):
            data[kind].append((t, p))
    for kind, items in data.items():
        t, p = zip(*items, strict=True)
        frame = pd.concat(t, ignore_index=True)
        require(not frame.duplicated(KEY).any(), "Duplicate event")
        codes = np.unique(frame[["id_a", "id_b"]].values)
        for key in ["id_a", "id_b"]:
            frame[key] = np.searchsorted(codes, frame[key])
        data[kind] = (frame, np.concatenate(p))
    return data


def save(name, frame, path=None):
    PRIVATE.mkdir(exist_ok=True)
    file = PRIVATE / (name + ".csv.gz")
    frame.to_csv(file, index=False, compression=GZIP)
    manifest = {file.name: digest(file)}
    if path is not None:
        file = PRIVATE / (name + ".npz")
        np.savez_compressed(file, p=path)
        manifest[file.name] = digest(file)
    return manifest


def align(t, p, origin, marks):
    index = t.set_index(KEY).index.get_indexer(pd.MultiIndex.from_frame(origin[KEY]))
    require(
        len(t) == len(origin) and (index >= 0).all() and len(set(index)) == len(index),
        "Missing or extra event",
    )
    np.testing.assert_array_equal(p[index], marks)
    fields = PREDICTORS + ["beta_long", "beta_short", "price_long", "price_short"]
    a = t.iloc[index].reset_index(drop=True)
    np.testing.assert_allclose(a[fields], origin[fields], rtol=0, atol=1.0e-10)
    return a[["gap", "move1", "move5"]].assign(eid=origin.eid.to_numpy())


def run(cache):
    check_plan()
    f, marks, d = load()
    late, latepath = late_sample(d)
    train, records = training(cache)
    h, m, p = (np.asarray(v, float) for v in zip(*records, strict=True))
    tf = pd.concat([train[KEY], features(h, m, p[:, 0, 2:])], axis=1)
    mask = f.book.eq("rank")
    extra = align(tf, p, f[mask], marks[mask])
    print("Matched training", len(extra), flush=True)
    del records, h, m, tf
    data = combined(historical(cache))
    t, p = data["ou"]
    other = align(
        t,
        p,
        pd.concat(
            [f[~mask].drop(columns="mature"), late.drop(columns="mature")],
            ignore_index=True,
        ),
        np.concatenate([marks[~mask], latepath]),
    )
    rolling, rpath = data["rolling"]
    rolling["eid"] = np.arange(len(rolling)) + 600000
    manifest = save("extension", pd.concat([extra, other], ignore_index=True))
    manifest.update(save("rolling", rolling, rpath.astype(np.float32)))
    (PRIVATE / "historical.json").write_text(json.dumps(manifest, indent=2))
    print(
        "Matched evaluation",
        len(other),
        "rolling-only detector",
        len(rolling),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    run(cli.parse_args().cache)
