"""Resolve coverage in the original quote cache for the additional opening audit."""

import json

import numpy as np
import pandas as pd
from bands import BASE, CACHE, IN, OUT, WORK


def sources():
    files = {}
    for root in [BASE.parents[1] / "validation" / "prices", BASE.parent / "raw"]:
        for p in root.glob("*.json"):
            if p.stem.isupper() and not p.stem.endswith("-check"):
                files[p.stem] = p
    return files


def frame(s, p, start="2014-01-01"):
    d = json.loads(p.read_bytes())
    if not d.get("chart", {}).get("result"):
        return
    x = d["chart"]["result"][0]
    if x["meta"]["currency"] != "USD" or x["meta"]["symbol"] != s:
        return
    ix = (
        pd.to_datetime(x["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    if not ix.is_unique or not ix.is_monotonic_increasing:
        return
    bars = pd.DataFrame(x["indicators"]["quote"][0], index=ix)
    bars["adj"] = x["indicators"]["adjclose"][0]["adjclose"]
    usable = (
        (bars.volume > 0)
        & (bars.low > 0)
        & (bars.open >= bars.low)
        & (bars.open <= bars.high)
        & (bars.close >= bars.low)
        & (bars.close <= bars.high)
    )
    return pd.DataFrame(
        {
            "ratio": (bars.open / bars.close).where(usable),
            "ret": bars.adj.pct_change(fill_method=None),
        }
    ).loc[start:"2026-12-11"]


def resolve(target, ref):
    """Correlations computed only on overlapping past observations."""
    ok = np.isfinite(ref)
    valid = np.isfinite(target)
    x = np.where(valid, target, 0.0).astype(float)
    y = np.where(ok, ref, 0.0).astype(float)
    a = valid.astype(float)
    b = ok.astype(float)
    n = a.T @ b
    denom = np.maximum(n, 1.0)
    sx = x.T @ b
    sy = a.T @ y
    xy = x.T @ y - sx * sy / denom
    xx = (x * x).T @ b - sx**2 / denom
    yy = a.T @ (y * y) - sy**2 / denom
    co = xy / np.sqrt(np.maximum(xx * yy, 1.0e-30))
    accepted = []
    for k in range(x.shape[1]):
        candidates = np.flatnonzero((n[k] >= 120) & (co[k] >= 0.999))
        match = []
        for j in candidates:
            overlap = valid[:, k] & ok[:, j]
            rate = (abs(target[overlap, k] - ref[overlap, j]) <= 0.0005).mean()
            if rate >= 0.98:
                match.append((j, int(n[k, j]), co[k, j], rate))
        accepted.append(match[0] if len(match) == 1 else (None, 0, np.nan, np.nan))
    return accepted


def extract():
    frames = {}
    for i, (s, p) in enumerate(sorted(sources().items())):
        q = frame(s, p)
        if q is not None:
            frames[s] = q
        if i % 200 == 0:
            print("OHLC cache", i, flush=True)
    print("Usable series", len(frames))
    ret = pd.DataFrame({k: q.ret for k, q in frames.items()})
    ratio = pd.DataFrame({k: q.ratio for k, q in frames.items()})
    prior = pd.read_csv(BASE.parent / "inputs" / "prior_pairs.csv")
    needed = {s for pair in prior.pair for s in pair.split("/")}
    assert needed.issubset(ret.columns)
    links = []
    for group in ["rank", "fund", "recent"]:
        for f in sorted(CACHE.glob(group + "-*.npz")):
            with np.load(f) as a:
                ds = pd.DatetimeIndex(a["dates"])
                if ds[252].year < 2015:
                    continue
                ix = ds[126:252]
                hist = ret.reindex(ix)
                names = a["names"]
                hits = resolve(a["returns"][126:252].astype(float), hist.to_numpy())
                for symbol, (k, n, c, r) in zip(names, hits):
                    label = hist.columns[k] if k is not None else ""
                    if group == "recent" and label != symbol:
                        label = ""
                    links.append(
                        dict(
                            book=group,
                            quarter=ds[252],
                            id=symbol,
                            ticker=label,
                            observations=n,
                            corr=c,
                            agreement=r,
                        )
                    )
    mapping = pd.DataFrame(links)
    mapping.to_csv(WORK / "links.csv.gz", index=False)
    print(mapping.assign(match=mapping.ticker != "").groupby("book").match.mean())
    orders = pd.read_csv(
        OUT / "orders.csv.gz",
        parse_dates=["signal", "quarter", "entry", "exit"],
        dtype={"long": str, "short": str, "id_a": str, "id_b": str},
    )
    orders = orders[
        orders.group.isin(["full", "fund", "recent"])
        & (orders.signal.dt.year >= 2015)
        & (
            ((orders.kind == "ou") & orders.rule.isin(["new", "old", "all"]))
            | ((orders.kind == "shock") & orders.rule.eq("new"))
        )
    ]
    use = {
        (("rank" if o.group == "full" else o.group), o.quarter, k)
        for o in orders.itertuples()
        for k in [o.long, o.short]
    }
    mapping = mapping.loc[mapping.set_index(["book", "quarter", "id"]).index.isin(use)]
    mapping.to_csv(IN / "links.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    matched = mapping.set_index(["book", "quarter", "id"]).ticker.to_dict()
    needed = set()
    for o in orders.itertuples():
        for k in [o.long, o.short]:
            s = matched[("rank" if o.group == "full" else o.group, o.quarter, k)]
            if s:
                needed.update([(s, o.entry), (s, o.exit)])
    old = pd.read_csv(
        BASE.parent / "inputs" / "prior_ledger.csv", parse_dates=["entry_date", "exit_date"]
    )
    for o in old.itertuples():
        for s in o.pair.split("/"):
            needed.update([(s, o.entry_date), (s, o.exit_date)])
    record = []
    for s, d in sorted(needed):
        record.append(
            dict(
                ticker=s,
                date=d,
                ratio=ratio.at[d, s] if d in ratio.index else np.nan,
                ret=ret.at[d, s] if d in ret.index else np.nan,
            )
        )
    pd.DataFrame(record).to_csv(
        IN / "opens.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Saved", len(needed), "daily ticker observations")


if __name__ == "__main__":
    extract()
