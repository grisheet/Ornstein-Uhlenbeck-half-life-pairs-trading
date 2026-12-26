"""Validate the archive, normalized cache and every quarterly formation panel."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import zipfile
import numpy as np
import pandas as pd

EXPECTED = "0aaf4f22aca6525ddf8500314b019dda65f4a21649a0b57b602dc244d2985ecc"
DT = np.dtype("i4,i4,i1,i1,f4,f4,f4")
DT.names = ("id", "d", "sh", "ex", "prc", "ret", "shares")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def compare_archive(root):
    archive = root / "raw/history.zip"
    with archive.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED,
            "Unexpected source archive",
        )
    offsets = Counter()
    bins = {
        y: np.memmap(root / f"cache/{y}.bin", dtype=DT, mode="r")
        for y in range(1968, 2025)
    }
    with zipfile.ZipFile(archive) as z, z.open("crsp_data_dump_daily.csv") as src:
        for i, part in enumerate(
            pd.read_csv(
                src,
                usecols=range(7),
                chunksize=650000,
                dtype={"RET": str, "date": "category"},
            )
        ):
            dates = part.date.cat.categories.str.replace("-", "", regex=False).to_numpy(
                int
            )
            check((part.date.cat.codes >= 0).all(), "Undated source row")
            ds = dates[part.date.cat.codes]
            columns = {
                "id": part.PERMNO,
                "d": ds,
                "sh": part.SHRCD.fillna(-1),
                "ex": part.EXCHCD.fillna(-1),
                "prc": part.PRC,
                "ret": pd.to_numeric(part.RET, errors="coerce"),
                "shares": part.SHROUT,
            }
            arrays = {k: np.asarray(v, dtype=DT[k]) for k, v in columns.items()}
            for year, idx in part.groupby(ds // 10000, sort=False).indices.items():
                start = offsets[year]
                stop = start + len(idx)
                window = bins[year][start:stop]
                for name, values in arrays.items():
                    if not np.array_equal(values[idx], window[name], equal_nan=True):
                        raise ValueError(
                            f"Archive mismatch {year} {name} after {start} rows"
                        )
                offsets[year] = stop
            if i % 20 == 0:
                print("Archive", sum(offsets.values()), flush=True)
    check(all(offsets[y] == len(bins[y]) for y in bins), "Source row count mismatch")
    return sum(offsets.values())


def read_year(root, yr):
    rows = np.fromfile(root / f"cache/{yr}.bin", dtype=DT)
    check((rows["d"] // 10000 == yr).all(), f"Wrong year {yr}")
    index = rows["id"].astype(np.int64) * 100000000 + rows["d"]
    check(pd.Index(index).is_unique, f"Duplicate ID and date {yr}")
    return rows


def universe(rows, skip):
    ok = (
        np.isin(rows["sh"], [10, 11])
        & np.isin(rows["ex"], [1, 2, 3])
        & (rows["shares"] > 0)
        & (abs(rows["prc"]) > 0)
    )
    m = rows[ok]
    cap = m["shares"].astype(float) * abs(m["prc"]) * 1000
    check(np.isfinite(cap).all(), "Nonfinite market value")
    order = np.lexsort((m["id"], -cap))
    return m["id"][order[skip : skip + 400]]


def panels(root):
    cache = root / "cache"
    memo = {}
    log = []
    for yr in range(1970, 2025):
        memo = {
            y: memo[y] if y in memo else read_year(root, y)
            for y in range(yr - 2, yr + 1)
        }
        days = np.unique(np.concatenate([np.unique(x["d"]) for x in memo.values()]))
        check(
            (pd.to_datetime(days, format="%Y%m%d").dayofweek < 5).all(),
            "Weekend prices",
        )
        sources = [("rank", 500, cache)]
        if yr >= 2005:
            sources.extend(
                [
                    ("lower", 900, cache),
                    ("large", 100, root / "selection/work"),
                    ("small", 1300, root / "selection/work"),
                ]
            )
        plan = []
        for month in (1, 4, 7, 10):
            first, last = np.searchsorted(
                days,
                [
                    yr * 10000 + month * 100 + 1,
                    yr * 10000 + (month + 3) * 100 + 1
                    if month < 10
                    else (yr + 1) * 10000 + 101,
                ],
            )
            cut = days[first - 1]
            r = memo[cut // 10000]
            r = r[r["d"] == cut]
            for label, skip, folder in sources:
                path = folder / f"{label}-{yr}{month:02}.npz"
                plan.append((label, path, first, last, universe(r, skip)))
        ids = pd.Index(np.unique(np.concatenate([row[-1] for row in plan])))
        lookup = pd.Index(days)
        grid = np.full((len(days), len(ids), 2), np.nan, dtype=np.float32)
        for a in memo.values():
            j = ids.get_indexer(a["id"])
            use = j >= 0
            grid[lookup.get_indexer(a["d"][use]), j[use]] = np.column_stack(
                [a[k][use] for k in ["ret", "prc"]]
            )
        for label, path, first, last, symbols in plan:
            dates = days[first - 252 : last]
            cells = grid[first - 252 : last, ids.get_indexer(symbols)]
            with np.load(path, allow_pickle=False) as f:
                check(
                    np.array_equal(f["names"].astype(int), symbols),
                    f"Rank error {path.name}",
                )
                d = pd.to_datetime(dates, format="%Y%m%d").values.astype(
                    "datetime64[D]"
                )
                check(np.array_equal(f["dates"], d), f"Calendar error {path.name}")
                for col, k in enumerate(("returns", "prices")):
                    check(
                        np.array_equal(f[k], cells[:, :, col], equal_nan=True),
                        f"Bad {k} in {path.name}",
                    )
            ret, px = cells[252:, :, 0], cells[252:, :, 1]
            check(
                not (np.isinf(cells).any() or (cells[:, :, 0] < -1).any()),
                "Invalid marks",
            )
            missing = ~(np.isfinite(ret) & np.isfinite(px) & (px != 0) & (ret > -1))
            log.append(
                dict(
                    sample=label,
                    formation=dates[251],
                    first=dates[252],
                    last=dates[-1],
                    members=len(symbols),
                    sessions=len(ret),
                    cells=ret.size,
                    missing=int(missing.sum()),
                    names_with_gaps=int(missing.any(axis=0).sum()),
                    midpoint=int((px < 0).sum()),
                    large_moves=int((abs(ret) > 0.25).sum()),
                    panel_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        if yr % 5 == 4:
            print("Checked through", yr, flush=True)
    return pd.DataFrame(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panels-only", action="store_true")
    a = parser.parse_args()
    if not a.panels_only:
        print("All archive rows verified", compare_archive(a.cache_root), flush=True)
    df = panels(a.cache_root)
    print(df.groupby("sample")[["sessions", "cells", "missing", "midpoint"]].sum())
    a.out.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.out, index=False)
