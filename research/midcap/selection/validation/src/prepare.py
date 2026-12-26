"""Optional upstream preparation from the earlier study cache and the public IJR extracts.
The portable rebuild uses the frozen events and subsequent paths produced here.
"""

import json
import sys
import numpy as np
import pandas as pd
from disclosures import ROOT, WORK, IN

PREV = ROOT.parent
BASE = PREV.parent
sys.path[:0] = [str(PREV / "code"), str(BASE / "src")]
from panels import year, rank, quarters  # noqa: E402
from panel import form  # noqa: E402
from signals import FEATURES  # noqa: E402
from forecast import predict  # noqa: E402

ROSTER = {"band1": 1700, "band2": 2100}
SPECS = [
    "book",
    "quarter",
    "signal",
    "mature",
    "rank",
    "id_a",
    "id_b",
    "gap",
    "deadline",
    "p5",
    "p10",
    "p20",
    "innovation",
]
FORMULA = json.loads((BASE / "output/fitted_models.json").read_text())
COMPRESS = {"method": "gzip", "mtime": 0}


def presample():
    # Only contemporaneous columns are retained. Do not use eventual fill status for activation.
    files = []
    for earlier in [True, False]:
        source = (
            PREV / "results" / ("history_scored.csv.gz" if earlier else "scored_events.csv.gz")
        )
        d = pd.read_csv(
            source,
            dtype={"id_a": str, "id_b": str},
            parse_dates=["signal", "mature", "quarter"],
            float_precision="round_trip",
        )
        d = d[d.kind.eq("ou")]
        driver = d[d.book.isin(["rank", "fund", "recent"])][
            [
                "book",
                "signal",
                "quarter",
                "id_a",
                "id_b",
                "chosen",
                "expected_net",
                "win_prob",
                "breakeven",
            ]
        ]
        assert (driver.chosen == (driver.expected_net > 0)).all()
        files.append(driver)
        c = d[d.book.eq("lower")].copy()
        if not earlier:
            u = pd.read_csv(
                PREV / "inputs/events.csv.gz",
                usecols=["eid", "innovation", *FEATURES],
                float_precision="round_trip",
            )
            c = c.merge(u, on="eid", validate="one_to_one")
        name = "prior" if earlier else "reference"
        c["book"] = name
        with np.load(PREV / "inputs" / ("history_paths.npz" if earlier else "marks.npz")) as z:
            paths = z["path"][c.eid.to_numpy()]
        c[SPECS + FEATURES].to_csv(WORK / (name + ".csv.gz"), index=False, compression=COMPRESS)
        np.savez_compressed(WORK / (name + ".npz"), path=paths)
    flags = pd.concat(files).sort_values(["quarter", "book", "signal", "id_a"])
    flags.to_csv(IN / "decisions.csv.gz", index=False, compression=COMPRESS)
    tables = []
    for key, file, select in [
        ("prior", "history_calendar", "lower"),
        ("reference", "calendar", "lower"),
        ("fund", "calendar", "fund"),
        ("recent", "calendar", "recent"),
    ]:
        x = pd.read_csv(PREV / "inputs" / (file + ".csv.gz"))
        x = x.loc[x.book.eq(select)].copy()
        x.book = key
        tables.append(x)
    pd.concat(tables).to_csv(IN / "sessions.csv.gz", index=False, compression=COMPRESS)
    pd.read_csv(PREV / "results/calendar_orders.csv", dtype={"id_a": str, "id_b": str}).query(
        "group=='lower'"
    )[["signal", "id_a", "id_b", "entry", "exit", "reason", "notional", "net_dollars"]].to_csv(
        IN / "benchmark.csv.gz", index=False, compression=COMPRESS
    )
    (IN / "timing.json").write_text(
        json.dumps({k: v for k, v in FORMULA.items() if int(k) >= 2005}, sort_keys=True)
    )


def read_holdings():
    tab = pd.read_csv(
        IN / "ijr.csv",
        dtype={"isin": str, "cusip": str, "symbol": str},
        keep_default_na=False,
        parse_dates=["filed", "asof"],
    )
    tab["key"] = tab["isin"].where(
        tab["isin"] != "", tab.cusip.where(~tab.cusip.eq("000000000"), "")
    )
    tab["ok"] = tab.key.ne("") & ~tab.duplicated(["filed", "key"], keep=False) & tab.ref.gt(0)
    return tab


def map_codes():
    tab = read_holdings()
    prior = {}
    values = []
    for date, g in tab[tab["asof"].dt.year <= 2024].groupby("asof"):
        t = year(date.year)
        end = t.d.loc[t.d <= int(date.strftime("%Y%m%d"))].max()
        price = t.loc[t.d.eq(end)].set_index("id").prc.abs().sort_values()
        candidates = {}
        for row in g[g.ok].itertuples():
            lo = price.searchsorted(row.ref - 0.0051)
            hi = price.searchsorted(row.ref + 0.0051, side="right")
            match = set(price.index[lo:hi])
            candidates[row.key] = match
            overlap = match & prior.get(row.key, set())
            if len(overlap) == 1:
                values.append((row.Index, next(iter(overlap))))
        prior = candidates
    a = pd.Series(dict(values))
    tab["mapped"] = a.reindex(tab.index)
    tab.loc[tab.duplicated(["filed", "mapped"], keep=False), "mapped"] = np.nan
    return tab


def map_names(series):
    tab = read_holdings()
    prior = {}
    good = {}
    for day, g in tab.groupby("asof"):
        pos = series.index.searchsorted(day, side="right") - 1
        current = {}
        if pos >= 0:
            for row in g.loc[g.ok & ~g.duplicated("symbol", keep=False)].itertuples():
                if row.symbol not in series:
                    continue
                observed = series.iloc[pos][row.symbol]
                if abs(observed - row.ref) <= 0.011:
                    current[row.key] = row.symbol
                    if row.symbol == prior.get(row.key):
                        good[row.Index] = row.symbol
        prior = current
    tab["mapped"] = pd.Series(good).reindex(tab.index)
    return tab


def members(held, known, trigger_names):
    disclosed = held.loc[held.filed < known]
    released = disclosed.filed.max()
    current = disclosed[disclosed.filed == released]
    assert len(current) > 500 and current.filed.max() < known and current["asof"].nunique() == 1
    identified = current.loc[current.mapped.notna() & current.weight.gt(0)].copy()
    found = identified.mapped.tolist()
    if all(isinstance(x, (float, int)) for x in found):
        found = [int(x) for x in found]
    keep = [str(x) not in trigger_names for x in found]
    h = identified.loc[keep]
    chosen = [x for x, yes in zip(found, keep, strict=True) if yes]
    assert len(chosen) == len(set(chosen)) and not set(map(str, chosen)) & trigger_names
    info = dict(
        asof=current["asof"].iloc[0],
        published=released,
        reported=len(current),
        identified=len(identified),
        removed_overlap=len(identified) - len(h),
        covered_weight=h.weight.sum() / current.weight.sum(),
    )
    return chosen, info


def historical_panel(hist, dates, ids, lo, hi):
    time = pd.Index(dates[lo - 252 : hi])
    names = pd.Index(ids)
    obs = pd.concat(
        [m[m.id.isin(ids) & m.d.between(time[0], time[-1])] for m in hist.values()],
        ignore_index=True,
    )
    t = time.get_indexer(obs.d)
    j = names.get_indexer(obs.id)
    assert min(t) >= 0 and min(j) >= 0 and not obs.duplicated(["id", "d"]).any()
    ret = np.full((len(time), len(ids)), np.nan, "f4")
    px = ret.copy()
    ret[t, j] = obs.ret
    px[t, j] = obs.prc
    return ret, px


def add(block, days, names, ret, prices, rows, paths, cover, details):
    assert days[252].to_period("Q") == days[-1].to_period("Q")
    events, next_prices, diag = form(days, np.asarray(names, dtype=str), ret, prices, block)
    selected = [(e, p) for e, p in zip(events, next_prices, strict=True) if e["kind"] == "ou"]
    assert all(r["primary"] for r, p in selected)
    if selected:
        f = pd.DataFrame([r for r, _ in selected])
        pred = predict(FORMULA[str(days[252].year)], f)
        for key in ["deadline", "p5", "p10", "p20"]:
            f[key] = pred[key]
        rows.append(f[SPECS + FEATURES])
        paths.extend(p for _, p in selected)
    cover.append(dict(**diag, signals=len(selected), formation=days[251], **details))


def save(name, frames, paths, cover):
    event = pd.concat(frames, ignore_index=True)
    assert len(event) == len(paths) and event.mature.notna().all()
    event.to_csv(WORK / (name + ".csv.gz"), index=False, compression=COMPRESS)
    np.savez_compressed(WORK / (name + ".npz"), path=np.stack(paths))
    pd.DataFrame(cover).to_csv(WORK / (name + "_coverage.csv"), index=False)


def historical():
    presample()
    held = map_codes()
    hist = {}
    blocks = {k: ([], [], []) for k in [*ROSTER, "fund"]}
    for yr in range(2005, 2025):
        hist = {y: hist[y] if y in hist else year(y) for y in range(yr - 2, yr + 1)}
        dates = np.unique(np.concatenate([b.d.unique() for b in hist.values()]))
        ix = pd.to_datetime(dates, format="%Y%m%d")
        for lo, hi in quarters(ix, yr):
            start = ix[lo]
            ds = ix[lo - 252 : hi]
            base = hist[ix[lo - 1].year]
            formation = base[base.d == dates[lo - 1]]
            used = set()
            for key in ["rank", "lower", "small"]:
                with np.load(
                    (PREV / "work" if key == "small" else BASE / "cache")
                    / (key + "-" + start.strftime("%Y%m") + ".npz")
                ) as z:
                    assert np.array_equal(pd.DatetimeIndex(z["dates"]), ds)
                    used.update(z["names"])
            for name, offset in ROSTER.items():
                ids, info = rank(formation, offset)
                assert not used.intersection(map(str, ids))
                used.update(map(str, ids))
                ret, px = historical_panel(hist, dates, ids, lo, hi)
                assert np.isfinite(px[251]).all()
                add(
                    name,
                    ds,
                    ids,
                    ret,
                    px,
                    *blocks[name],
                    {k: info[k] for k in ["low_cap", "high_cap"]},
                )
            if start >= pd.Timestamp("2020-04-01"):
                with np.load(BASE / "cache" / ("fund-" + start.strftime("%Y%m") + ".npz")) as z:
                    assert np.array_equal(pd.DatetimeIndex(z["dates"]), ds)
                    ids, info = members(held, start, set(z["names"]))
                assert info["published"] <= ds[251]
                ret, px = historical_panel(hist, dates, ids, lo, hi)
                add("fund", ds, ids, ret, px, *blocks["fund"], info)
        print("Prepared", yr, flush=True)
    for key, v in blocks.items():
        save(key, *v)


def recent():
    with np.load(WORK / "ijr.npz") as z:
        index = pd.DatetimeIndex(z["dates"])
        adj, last, vol = [
            pd.DataFrame(z[k], index=index, columns=z["names"]) for k in ["adj", "last", "volume"]
        ]
    matched = map_names(last)
    ret = adj.pct_change(fill_method=None)
    px = last.where(vol > 0)
    output = ([], [], [])
    for file in sorted((BASE / "cache").glob("recent-*.npz")):
        with np.load(file) as z:
            ds = pd.DatetimeIndex(z["dates"]).as_unit("ns")
            ids, info = members(matched, ds[252], set(z["names"]))
        assert index[index.get_indexer(ds)].equals(ds)
        assert info["published"] <= ds[251]
        add(
            "recent",
            ds,
            ids,
            ret.loc[ds, ids].to_numpy("f4"),
            px.loc[ds, ids].to_numpy("f4"),
            *output,
            info,
        )
    save("recent", *output)


def pack():
    xs = []
    path = []
    cover = []
    for name in ["prior", "reference", *ROSTER, "fund", "recent"]:
        q = pd.read_csv(
            WORK / (name + ".csv.gz"),
            dtype={"id_a": str, "id_b": str},
            float_precision="round_trip",
        )
        xs.append(q)
        with np.load(WORK / (name + ".npz")) as z:
            assert len(z["path"]) == len(q)
            path.append(z["path"])
        if name not in ("prior", "reference"):
            cover.append(pd.read_csv(WORK / (name + "_coverage.csv")))
    f = pd.concat(xs, ignore_index=True)
    f.insert(0, "eid", np.arange(len(f)))
    assert not f.duplicated(["book", "signal", "id_a", "id_b"]).any()
    f.to_csv(IN / "events.csv.gz", index=False, compression=COMPRESS)
    np.savez_compressed(IN / "paths.npz", path=np.concatenate(path))
    pd.concat(cover).to_csv(IN / "coverage.csv", index=False)
    print(f.groupby("book").size())


def direct():
    # Earlier primary mid-cap signals. Retain only contemporaneous features.
    t = pd.read_csv(
        PREV / "inputs/events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    x = t.loc[
        t.primary & t.kind.eq("ou") & t.book.isin(["rank", "fund", "recent"]),
        ["eid", *SPECS, *FEATURES],
    ].copy()
    x.to_csv(IN / "direct.csv.gz", index=False, compression=COMPRESS)
    with np.load(PREV / "inputs/marks.npz") as z:
        np.savez_compressed(IN / "direct.npz", path=z["path"][x.eid.to_numpy()])
    cal = pd.read_csv(PREV / "inputs/calendar.csv.gz")
    cal.loc[cal.book.isin(["rank", "fund", "recent"])].to_csv(
        IN / "direct_calendar.csv.gz", index=False, compression=COMPRESS
    )
    prior = pd.read_csv(PREV / "reference/performance.csv")
    prior.loc[
        prior.kind.eq("ou") & prior.rule.eq("new") & prior.group.isin(["full", "fund", "recent"]),
        ["group", "signals", "trades", "total"],
    ].to_csv(IN / "benchmark_direct.csv", index=False)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"historical": historical, "recent": recent, "pack": pack, "direct": direct}[stage]()
