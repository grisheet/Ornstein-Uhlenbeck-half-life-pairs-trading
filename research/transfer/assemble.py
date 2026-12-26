"""Upstream panel reconstruction from the audited research cache."""

import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from core import (
    ROOT,
    PRIVATE,
    BANDS,
    GZIP,
    require,
    signal_features,
    digest,
    PREDICTORS,
)

sys.path.extend([str(ROOT.parent / "lab"), str(ROOT.parent / "midcap/payoff/src")])
from audit import read_year  # noqa: E402
from formation import form  # noqa: E402
from source import read  # noqa: E402

PAY = ROOT.parent / "midcap/payoff/inputs"


def ranking(rows):
    ok = (
        np.isin(rows["sh"], [10, 11])
        & np.isin(rows["ex"], [1, 2, 3])
        & (rows["shares"] > 0)
        & (abs(rows["prc"]) > 0)
    )
    v = rows[ok]
    cap = abs(v["prc"].astype(float)) * v["shares"] * 1000
    idx = np.lexsort((v["id"], -cap))
    return v["id"][idx]


def benchmark(r, price):
    valid = np.isfinite(r) & (r > -1)
    use = (price[251] >= 5) & ((price[:252] > 0).mean(0) >= 0.95) & valid[:252].all(0)
    x = np.where(valid[:, use], r[:, use], 0.0).astype(float)
    return np.log1p(x).mean(1), use.sum()


def extract(g, dates, ids, ret, px, late=False):
    m, eligible = benchmark(ret, px)
    names = pd.Index(ids)
    out = []
    for row in g:
        k = dates.get_loc(row["signal"])
        loc = names.get_indexer([row["id_a"], row["id_b"]])
        if row["gap"] > 0:
            loc = loc[::-1]
        require(
            k >= 252
            and k + 6 < len(dates)
            and loc.min() >= 0
            and (
                row["mature"] == dates[k + 22]
                if k + 22 < len(dates)
                else late and pd.isna(row["mature"])
            ),
            "Invalid signal key",
        )
        h = ret[k - 251 : k + 1, loc]
        marks = np.column_stack([ret[k : k + 7, loc], px[k : k + 7, loc]])
        out.append((h, m[k - 251 : k + 1], marks))
    return out, eligible


def training(cache):
    raw = read(PAY / "events.csv.gz")
    f = raw[raw.book.eq("rank")].reset_index(drop=True)
    restored = [None] * len(f)
    with np.load(PAY / "marks.npz") as z:
        past = z["path"]
    for q, t in f.groupby("quarter"):
        with np.load(cache / f"cache/rank-{q:%Y%m}.npz") as z:
            d = pd.DatetimeIndex(z["dates"]).as_unit("ns")
            records, _ = extract(
                t.to_dict("records"), d, z["names"], z["returns"], z["prices"]
            )
        for k, (h, m, p) in zip(t.index, records, strict=True):
            np.testing.assert_array_equal(p[1:], past[f.eid[k], :6])
            restored[k] = (h, m, p)
    return f, restored


def build(cache, first=1985, last=2024, late=False):
    memo = {}
    rows = []
    history = []
    diagnostics = []
    for y in range(first, last + 1):
        memo = {
            yr: memo[yr] if yr in memo else read_year(cache, yr)
            for yr in range(y - 2, y + 1)
        }
        days = np.unique(np.concatenate([np.unique(v["d"]) for v in memo.values()]))
        dates = pd.to_datetime(days, format="%Y%m%d")
        quarters = []
        for month in (1, 4, 7, 10):
            q = pd.Timestamp(y, month, 1)
            i, j = dates.searchsorted([q, q + pd.DateOffset(months=3)])
            prior = memo[dates[i - 1].year]
            selected = ranking(prior[prior["d"] == days[i - 1]])[:3300]
            quarters.append((i, j, selected))
        # One calendar-year grid, never backfill missing quotes.
        ids = pd.Index(np.unique(np.concatenate([x[2] for x in quarters])))
        grid = np.full((len(days), len(ids), 2), np.nan, np.float32)
        calendar = pd.Index(days)
        for v in memo.values():
            k = ids.get_indexer(v["id"])
            ok = k >= 0
            grid[calendar.get_indexer(v["d"][ok]), k[ok]] = np.column_stack(
                [v["ret"][ok], v["prc"][ok]]
            )
        for i, j, selected in quarters:
            d = dates[i - 252 : j]
            require(len(set(selected)) == len(selected), "Duplicate member")
            for book, (a, b) in BANDS.items():
                names = selected[a:b].astype(str)
                ix = ids.get_indexer(selected[a:b])
                ret, price = grid[i - 252 : j, ix].transpose(2, 0, 1)
                basket = None if book == "leaders" else set(names[:400])
                events, paths, info = form(
                    d, names, ret, price, book, basket, through=d[-7] if late else None
                )
                if late:
                    paths = [None] * len(events)
                r, usable = extract(events, d, names, ret, price, late=late)
                for v, path, z in zip(events, paths, r, strict=True):
                    if basket is not None:
                        require(
                            (v["id_a"] in basket) ^ (v["id_b"] in basket), "Wrong band"
                        )
                    if not late:
                        np.testing.assert_array_equal(path[:6], z[2][1:])
                    rows.append(
                        {
                            k: v[k]
                            for k in [
                                "book",
                                "quarter",
                                "signal",
                                "mature",
                                "id_a",
                                "id_b",
                                "gap",
                                "rank",
                            ]
                        }
                    )
                    history.append(z)
                diagnostics.append(
                    dict(
                        book=book,
                        formation=dates[i - 1],
                        quarter=d[252],
                        members=len(names),
                        usable=usable,
                        pairs=info["core"],
                        events=len(events),
                        days=j - i,
                    )
                )
        print("Reconstructed", y, len(rows), flush=True)
    return pd.DataFrame(rows), history, pd.DataFrame(diagnostics)


def transform(events, records):
    h, m, p = (np.asarray(r, float) for r in zip(*records, strict=True))
    feat, start = signal_features(h, m, p[:, 0, 2:])
    np.testing.assert_array_equal(start, p[:, 0])
    np.testing.assert_allclose(feat.gap, abs(events.gap), rtol=0, atol=1e-9)
    require(feat.eligible.all(), "Invalid signal")
    keep = ["book", "quarter", "signal", "mature", "id_a", "id_b", "rank"]
    extra = list(
        dict.fromkeys(
            PREDICTORS
            + ["beta_long", "beta_short", "price_long", "price_short", "eligible"]
        )
    )
    return pd.concat([events[keep], feat[extra]], axis=1), p


def save(cache):
    PRIVATE.mkdir(exist_ok=True)
    train, origin = training(cache)
    t, p = transform(train, origin)
    print("Rank training paths checked", len(t), flush=True)
    data, raw, quarters = build(cache)
    target, path = transform(data, raw)
    # Prior event IDs only resolve priority ties within the historical comparison.
    prev = read(PAY / "additional.csv.gz")
    keys = ["book", "quarter", "signal", "rank", "id_a", "id_b"]
    same = target.book.isin(["upper", "lower"]) & target.signal.dt.year.ge(2005)
    lookup = prev.set_index(keys).eid
    matched = lookup.reindex(
        pd.MultiIndex.from_frame(target.loc[same, keys])
    ).to_numpy()
    require(
        len(matched) == len(prev) == 2173
        and len(np.unique(matched)) == 2173
        and np.isfinite(matched).all(),
        "Control event mismatch",
    )
    with np.load(PAY / "additional.npz") as z:
        np.testing.assert_array_equal(path[same, 1:], z["path"][matched - 100000, :6])
    target["eid"] = np.arange(len(target)) + 200000
    target.loc[same, "eid"] = matched
    t["eid"] = train.eid
    events = pd.concat([t, target], ignore_index=True)
    codes = np.unique(events[["id_a", "id_b"]].values)
    for key in ["id_a", "id_b"]:
        events[key] = np.searchsorted(codes, events[key])
    events.to_csv(PRIVATE / "events.csv.gz", compression=GZIP, index=False)
    np.savez_compressed(
        PRIVATE / "marks.npz", p=np.concatenate([p, path]).astype(np.float32)
    )
    sessions = pd.read_csv(PAY / "sessions.csv.gz")
    sessions.loc[sessions.book == "rank", ["date"]].to_csv(
        PRIVATE / "sessions.csv.gz", compression=GZIP, index=False
    )
    quarters.to_csv(PRIVATE / "coverage.csv", index=False)
    files = ["events.csv.gz", "marks.npz", "sessions.csv.gz", "coverage.csv"]
    (PRIVATE / "hashes.json").write_text(
        json.dumps({k: digest(PRIVATE / k) for k in files}, indent=2)
    )
    print("All source checks passed", len(events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    save(parser.parse_args().cache)
