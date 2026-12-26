"""Package the point-in-time data boundary and validate alignment to previous studies."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
IN = ROOT / "inputs"
UP = ROOT.parent / "midcap/payoff"
OUT = ROOT / "runs"
REF = ROOT / "reference"
GZIP = {"method": "gzip", "mtime": 0}
BANDS = {
    "rank": ["rank"],
    "cross": ["rank", "lower"],
    "upper": ["large", "rank"],
    "lower": ["lower", "small"],
    "fund": ["fund"],
    "recent": ["recent"],
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(
        path,
        parse_dates=["quarter", "signal", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
        low_memory=False,
    )


def panel(root, book, period):
    parts = []
    for name in BANDS[book]:
        folder = root / ("selection/work" if name in ("large", "small") else "cache")
        with np.load(folder / f"{name}-{period:%Y%m}.npz") as z:
            parts.append(dict(z))
    names = pd.Index(np.concatenate([a["names"] for a in parts]))
    d = pd.DatetimeIndex(parts[0]["dates"])
    require(
        names.is_unique
        and d.is_unique
        and d.is_monotonic_increasing
        and all(pd.DatetimeIndex(p["dates"]).equals(d) for p in parts),
        "Panel disagreement",
    )
    r, px = [np.column_stack([p[k] for p in parts]) for k in ("returns", "prices")]
    ok = np.isfinite(r) & (r > -1)
    use = ok[:252].all(0) & ((px[:252] > 0).mean(0) >= 0.95) & (px[251] >= 5)
    m = np.log1p(np.where(ok[:, use], r[:, use].astype(float), 0)).mean(1)
    return names, d, r, px, m


def build(root):
    IN.mkdir(exist_ok=True)
    t = read(UP / "inputs/events.csv.gz")
    a = read(UP / "inputs/additional.csv.gz")
    t = pd.concat([t, a], ignore_index=True)
    with (
        np.load(UP / "inputs/marks.npz") as z,
        np.load(UP / "inputs/additional.npz") as u,
    ):
        p = np.concatenate([z["path"], u["path"]])
    mask = t.signal.dt.year.ge(1990)
    f = t.loc[
        mask,
        [
            "eid",
            "book",
            "quarter",
            "signal",
            "mature",
            "id_a",
            "id_b",
            "gap",
            "abs_z",
            "speed",
            "rank",
            "primary",
        ],
    ].reset_index(drop=True)
    future = p[mask, :7]
    require(f.eid.is_unique and len(f) == 9413, "Unexpected event universe")
    h = np.empty((len(f), 252, 2), np.float32)
    market = np.empty((len(f), 252))
    signal = np.empty((len(f), 3))
    for (book, q), g in f.groupby(["book", "quarter"]):
        names, d, r, px, m = panel(root, book, q)
        pos = d.get_indexer(g.signal)
        i, j = names.get_indexer(g.id_a), names.get_indexer(g.id_b)
        require(
            d[252] == q
            and (pos >= 252).all()
            and (d[pos + 22] == g.mature).all()
            and (i >= 0).all()
            and (j >= 0).all()
            and (i != j).all(),
            "Misaligned event",
        )
        if len(BANDS[book]) == 2:
            require(((i >= 400) ^ (j >= 400)).all(), "Band error")
        for k, s, left, rgt in zip(g.index, pos, i, j, strict=True):
            legs = [left, rgt] if f.gap[k] < 0 else [rgt, left]
            h[k] = r[s - 251 : s + 1, legs]
            signal[k] = [m[s - 251], *px[s, legs]]
            market[k] = m[s - 250 : s + 2]
            np.testing.assert_array_equal(
                future[k],
                np.column_stack([u[s + 1 : s + 8, legs] for u in (r, px)]),
                err_msg=f"Bad path {k}",
            )
    # Keep anonymous IDs so concurrent orders cannot share securities.
    ids = np.unique(f[["id_a", "id_b"]].values)
    for key in ("id_a", "id_b"):
        f[key] = np.searchsorted(ids, f[key])
    f.to_csv(IN / "events.csv.gz", index=False, compression=GZIP)
    np.savez_compressed(
        IN / "data.npz", history=h, market=market, path=future, signal=signal
    )
    days = pd.read_csv(UP / "inputs/sessions.csv.gz")
    days = days[days.book.isin(["rank", "fund", "recent"]) & days.date.ge("1990")]
    days.to_csv(IN / "sessions.csv.gz", index=False, compression=GZIP)
    old = pd.read_csv(UP / "output/short_daily.csv.gz", float_precision="round_trip")
    old[["group", "date", "standard", "joint", "standard_x"]].to_csv(
        IN / "baseline.csv.gz", index=False, compression=GZIP
    )
    prior = pd.read_csv(
        UP / "output/short_trades.csv",
        usecols=["eid", "group", "size", "net"],
        float_precision="round_trip",
    )
    prior.to_csv(IN / "prior.csv.gz", index=False, compression=GZIP)
    files = [
        IN / k
        for k in [
            "events.csv.gz",
            "data.npz",
            "sessions.csv.gz",
            "baseline.csv.gz",
            "prior.csv.gz",
        ]
    ]
    (IN / "sha256.json").write_text(
        json.dumps({p.name: digest(p) for p in files}, indent=2)
    )
    print("Aligned", len(f), "events")


def load():
    require(
        digest(ROOT / "DESIGN.md") == (ROOT / "DESIGN.sha256").read_text().split()[0],
        "Design changed",
    )
    for k, v in json.loads((IN / "sha256.json").read_text()).items():
        require(digest(IN / k) == v, "Input changed " + k)
    f = read(IN / "events.csv.gz")
    with np.load(IN / "data.npz") as z:
        h, m, p = z["history"].astype(float), z["market"], z["path"]
    days = pd.read_csv(IN / "sessions.csv.gz", parse_dates=["date"])
    calendars = {k: pd.DatetimeIndex(g.date) for k, g in days.groupby("book")}
    for book, g in f.groupby("book"):
        d = calendars.get(book, calendars["rank"])
        ix = d.get_indexer(g.signal)
        require(
            d.is_unique
            and d.is_monotonic_increasing
            and (ix >= 0).all()
            and (d[ix + 22] == g.mature).all(),
            "Misaligned days",
        )
        f.loc[g.index, "review"] = d[ix + 1]
    require(
        h.shape == (len(f), 252, 2)
        and m.shape == (len(f), 252)
        and p.shape == (len(f), 7, 4),
        "Array shapes",
    )
    require(
        np.isfinite(h).all()
        and h.min() > -1
        and np.isfinite(m).all()
        and f.eid.is_unique,
        "Invalid history",
    )
    return (
        f,
        h,
        m,
        p,
        calendars,
        pd.read_csv(
            IN / "baseline.csv.gz", parse_dates=["date"], float_precision="round_trip"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
