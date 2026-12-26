"""Quarterly historical selection from prior closes and filings only."""

import numpy as np
import pandas as pd

from clean import CACHE, R, year
from quotes import sym

IN = R / "inputs"
OUT = R / "output"


def source(k):
    return pd.read_csv(
        IN / (k + ".csv.gz"), index_col=0, parse_dates=True, float_precision="round_trip"
    )


def filings():
    df = pd.read_csv(IN / "holdings.csv", dtype={"cusip": str}, parse_dates=["asof", "filed"])
    assert (
        pd.to_datetime(df.public_utc, utc=True)
        .dt.tz_localize(None)
        .dt.normalize()
        .equals(df.filed)
    )
    df["key"] = np.where(df.cusip.str.fullmatch("0+"), df.symbol, df.cusip)
    assert not df.duplicated(["key", "filed"]).any()
    return df


def mapping():
    # Candidate security IDs use the fund's reported closing price on that exact date.
    # Only the current and immediately preceding published report may confirm a match.
    df = filings()
    daily = source("last")
    history = {}
    results = []
    lastyr = 0
    for date, g in df.groupby("asof"):
        if date.year != lastyr:
            lastyr = date.year
            a = year(lastyr) if lastyr <= 2024 else None
        if a is not None:
            market = a.loc[a.d <= int(date.strftime("%Y%m%d")), "d"].max()
            price = a.loc[a.d == market].set_index("id").prc.abs()
        k = daily.index.searchsorted(date, side="right") - 1
        today = {}
        for r in g.itertuples():
            key = r.key
            name = sym(r.symbol)
            prev = history.get(key)
            matches = (
                set(price.index[(price - r.reference).abs() <= 0.0051]) if a is not None else set()
            )
            shared = matches.intersection(prev[0]) if prev else set()
            perm = next(iter(shared)) if len(shared) == 1 else 0
            # Require two adjacent reports for the date-specific ticker, including the prior
            # close if that ticker changed and both histories were properly restated.
            recent_ok = False
            if prev and name in daily and k >= 0:
                before = daily.at[prev[1], name]
                now = daily.iat[k, daily.columns.get_loc(name)]
                recent_ok = bool(
                    abs(before - prev[2]) <= 0.011 and abs(now - r.reference) <= 0.011
                )
            results.append(
                dict(
                    filed=r.filed,
                    asof=r.asof,
                    ticker=r.symbol,
                    key=key,
                    weight_pct=r.weight_pct,
                    consecutive=prev is not None,
                    price_candidates=len(matches),
                    intersection=len(shared),
                    perm=perm,
                    verified_ticker=name if recent_ok else "",
                )
            )
            today[key] = (matches, daily.index[k], r.reference)
        history = today
    tab = pd.DataFrame(results)
    assert not tab[tab.perm != 0].duplicated(["filed", "perm"]).any()
    tab.to_csv(OUT / "security_map.csv", index=False)
    return tab


def asdate(d):
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


def trailing_report(records, cut, lookup):
    eligible = records.loc[records.filed <= cut]
    if not len(eligible):
        raise ValueError("no public report")
    g = eligible[eligible.filed == eligible.filed.max()]
    h = g[g.perm.ne(0)] if lookup == "perm" else g[g.verified_ticker != ""]
    info = dict(
        filing=g.filed.iloc[0],
        asof=g["asof"].iloc[0],
        names=len(g),
        consecutive=int(g.consecutive.sum()),
        matched=len(h),
        weight_matched=h.weight_pct.sum() / g.weight_pct.sum(),
    )
    assert h[lookup].is_unique
    return h[lookup].tolist(), info


def rank(formation, skip=500):
    good = (
        formation.sh.isin([10, 11])
        & formation.ex.isin([1, 2, 3])
        & (formation.shares > 0)
        & (formation.prc.abs() > 0)
    )
    m = formation[good].copy()
    m["cap"] = m.shares.astype(float) * m.prc.abs() * 1000
    ranked = m.sort_values(["cap", "id"], ascending=[False, True]).iloc[skip : skip + 400]
    assert len(ranked) == 400
    return ranked.id.tolist(), dict(
        names=len(ranked), matched=len(ranked), low_cap=ranked.cap.min(), high_cap=ranked.cap.max()
    )


def quarters(ix, y):
    for month in [1, 4, 7, 10]:
        start = pd.Timestamp(y, month, 1)
        lo = ix.searchsorted(start)
        hi = ix.searchsorted(start + pd.offsets.QuarterBegin(startingMonth=1))
        assert lo >= 252 and 45 <= hi - lo <= 68
        yield lo, hi


def save(data, book, ix, names, ret, prc, info):
    assert (
        ret.shape == prc.shape
        and ret.shape == (len(ix), len(names))
        and ix.is_monotonic_increasing
    )
    ids = np.asarray(names, dtype="str")
    p = CACHE / (book + "-" + ix[252].strftime("%Y%m") + ".npz")
    np.savez_compressed(
        p,
        dates=ix.to_numpy(dtype="datetime64[D]"),
        names=ids,
        returns=ret.astype("float32"),
        prices=prc.astype("float32"),
    )
    data.append(
        dict(
            book=book, cutoff=ix[251], start=ix[252], end=ix[-1], n_sessions=len(ix) - 252, **info
        )
    )


def assemble():
    maps = mapping()
    data = []
    hist = {}
    auth = []
    for yr in range(1970, 2025):
        ix0 = yr - 2
        for j in range(ix0, yr + 1):
            if j not in hist:
                hist[j] = year(j)
        hist = {j: b for j, b in hist.items() if j >= ix0}
        daily = np.unique(np.concatenate([a.d.unique() for a in hist.values()]))
        ix = pd.to_datetime(daily, format="%Y%m%d")
        picks = []
        for lo, hi in quarters(ix, yr):
            src = hist[ix[lo - 1].year]
            a, info = rank(src[src.d == daily[lo - 1]])
            picks.append(("rank", lo, hi, a, info))
            if ix[lo] >= pd.Timestamp("2020-04-01"):
                b, details = trailing_report(maps, ix[lo - 1], "perm")
                picks.append(("fund", lo, hi, b, details))
        allow = sorted(set(k for _, _, _, ids, _ in picks for k in ids))
        rows = pd.concat([v[v.id.isin(allow)] for v in hist.values()], ignore_index=True)
        idx = pd.Index(allow)
        xyz = pd.Index(daily).get_indexer(rows.d)
        cols = idx.get_indexer(rows.id)
        returns = np.full((len(ix), len(idx)), np.nan, dtype=np.float32)
        prices = returns.copy()
        returns[xyz, cols] = rows.ret
        prices[xyz, cols] = rows.prc
        for book, lo, hi, ids, info in picks:
            part = ix[lo - 252 : hi]
            ii = idx.get_indexer(ids)
            assert (ii >= 0).all()
            save(
                data, book, part, ids, returns[lo - 252 : hi, ii], prices[lo - 252 : hi, ii], info
            )
            if book == "fund":
                names = (
                    maps.loc[maps.filed == info["filing"]]
                    .set_index("perm")
                    .verified_ticker.to_dict()
                )
                for n in ids:
                    if names.get(n):
                        auth.append(dict(id=n, symbol=names[n], start=part[252], end=part[-1]))
        print("built", yr, flush=True)
    other = source("adj")
    last = source("last")
    vol = source("volume")
    changes = other.pct_change(fill_method=None)
    last = last.where(vol > 0)
    ix = other.index
    for yr in (2025, 2026):
        for lo, hi in quarters(ix, yr):
            names, info = trailing_report(maps, ix[lo - 1], "verified_ticker")
            part = ix[lo - 252 : hi]
            save(
                data,
                "recent",
                part,
                names,
                changes.loc[part, names].to_numpy(),
                last.loc[part, names].to_numpy(),
                info,
            )
    tab = pd.DataFrame(data)
    tab.to_csv(OUT / "quarter_coverage.csv", index=False)
    assert (tab.cutoff < tab.start).all() and (
        tab.loc[tab.filing.notna(), "filing"] <= tab.loc[tab.filing.notna(), "cutoff"]
    ).all()
    # Cross-source return diagnostics never change pairing or trades.
    cross = []
    for file in sorted(CACHE.glob("fund-*.npz")):
        q = np.load(file)
        ds = pd.DatetimeIndex(q["dates"][252:])
        link = {row["id"]: row["symbol"] for row in auth if row["start"] == ds[0]}
        current = q["returns"]
        for j, num in enumerate(q["names"]):
            s = link.get(int(num))
            if not s:
                continue
            x = current[252:, j]
            y = changes[s].reindex(ds).to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 5:
                continue
            delta = abs(x[ok] - y[ok])
            cross.append(
                dict(
                    start=ds[0],
                    id=num,
                    symbol=s,
                    obs=ok.sum(),
                    over1pct=(delta > 0.01).sum(),
                    sum_error=delta.sum(),
                    max_abs=delta.max(),
                    corr=np.corrcoef(x[ok], y[ok])[0, 1],
                )
            )
    pd.DataFrame(cross).to_csv(OUT / "cross_source.csv", index=False)


if __name__ == "__main__":
    assemble()
