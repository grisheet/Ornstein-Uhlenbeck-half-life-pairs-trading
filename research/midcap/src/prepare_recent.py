"""Normalize raw daily bars to split-adjusted closing and total-return series."""

import json
import sys
from pathlib import Path

import pandas as pd

from quotes import R, sym

END = "2026-12-11"


def load(t, cached):
    p = R / "raw" / (t + ".json")
    if not p.exists():
        p = cached / (t + ".json")
    if not p.is_file():
        return
    j = json.loads(p.read_text())["chart"]["result"][0]
    assert j["meta"]["symbol"] == t.removesuffix("-check") and j["meta"]["currency"] == "USD"
    ix = (
        pd.to_datetime(j["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    assert ix.is_unique and ix.is_monotonic_increasing
    g = j["indicators"]
    d = pd.DataFrame(
        {
            "adj": g["adjclose"][0]["adjclose"],
            "last": g["quote"][0]["close"],
            "volume": g["quote"][0]["volume"],
        },
        index=ix,
    )
    for x in j.get("events", {}).get("splits", {}).values():
        dt = pd.to_datetime(x["date"], unit="s", utc=True).normalize().tz_localize(None)
        d.loc[d.index < dt, "last"] *= x["numerator"] / x["denominator"]
    return d.loc["2018-01-01":END]


def main(cached):
    held = pd.read_csv(R / "inputs/holdings.csv", dtype={"cusip": str})
    target = sorted(set(held.symbol.map(sym)) | {"MDY", "BIL", "SPY"})
    calendar = load("MDY", cached).index
    assert calendar[-1] == pd.Timestamp(END)
    raw = {}
    for s in target:
        z = load(s, cached)
        if z is not None and len(z):
            raw[s] = z.reindex(calendar)
    for k in ["adj", "last", "volume"]:
        x = pd.DataFrame({t: s[k] for t, s in raw.items()})
        x.to_csv(
            R / ("inputs/" + k + ".csv.gz"),
            index_label="date",
            compression={"method": "gzip", "mtime": 0, "compresslevel": 4},
        )
    print("daily coverage", len(raw), len(target), len(calendar))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "raw")
