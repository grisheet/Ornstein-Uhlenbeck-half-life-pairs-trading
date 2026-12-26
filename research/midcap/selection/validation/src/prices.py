"""Recent public adjusted closes for SEC holdings. Log unavailable names, do not backfill them."""

import gzip
import json
import re
import subprocess
import time
import numpy as np
import pandas as pd
from disclosures import IN, WORK, ROOT
from concurrent.futures import ThreadPoolExecutor
from threading import Event

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&period1=1688169600&period2=1797033600&events=div%2Csplits"
CACHE = WORK / "prices"
PAUSE = Event()


def raw(s):
    for d in (ROOT.parents[1] / "raw", ROOT.parents[2] / "validation/prices"):
        f = d / (s + ".json")
        if f.is_file():
            return f.read_bytes()
    z = CACHE / (s + ".json.gz")
    if z.is_file():
        return gzip.decompress(z.read_bytes())


def bars(payload, s):
    q = json.loads(payload)["chart"]["result"][0]
    if q["meta"]["symbol"] != s or q["meta"]["currency"] != "USD":
        raise ValueError("bad symbol or currency")
    ix = (
        pd.to_datetime(q["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    if ix.has_duplicates or not ix.is_monotonic_increasing:
        raise ValueError("invalid dates")
    ind = q["indicators"]
    f = pd.DataFrame(
        dict(
            adj=ind["adjclose"][0]["adjclose"],
            last=ind["quote"][0]["close"],
            volume=ind["quote"][0]["volume"],
        ),
        index=ix,
    )
    for x in q.get("events", {}).get("splits", {}).values():
        date = pd.to_datetime(x["date"], unit="s", utc=True).normalize().tz_localize(None)
        f.loc[f.index < date, "last"] *= x["numerator"] / x["denominator"]
    return f.loc["2023-07-01":"2026-12-11"]


def get(s):
    path = CACHE / (s + ".json.gz")
    if not re.fullmatch("[A-Z0-9-]+", s):
        return "invalid"
    data = raw(s)
    if data is not None:
        try:
            if len(bars(data, s)):
                return "archive"
        except (KeyError, ValueError, TypeError, IndexError):
            pass
    if PAUSE.is_set():
        return "defer"
    result = subprocess.run(
        [
            "curl",
            "-sSL",
            "--compressed",
            "--max-time",
            "30",
            "-A",
            "Mozilla/5.0 (compatible; OU-Research/1.0)",
            "-w",
            "%{http_code}",
            URL.format(s),
        ],
        capture_output=True,
    )
    code = result.stdout[-3:].decode("ascii", "ignore")
    if code == "429":
        PAUSE.set()
        return "limited"
    if code != "200":
        return "http_" + code
    try:
        z = bars(result.stdout[:-3], s)
        if z.empty:
            return "empty"
    except (ValueError, TypeError, KeyError, IndexError):
        return "unverified"
    path.write_bytes(gzip.compress(result.stdout[:-3], compresslevel=3, mtime=0))
    return "downloaded"


def names():
    h = pd.read_csv(IN / "ijr.csv", keep_default_na=False)
    return sorted(set(h.loc[h["asof"].between("2024-06-30", "2026-06-30"), "symbol"]) | {"IJR"})


def retrieve():
    CACHE.mkdir(exist_ok=True, parents=True)
    syms = names()
    print(len(syms), "names", flush=True)
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, s in enumerate(syms):
            if PAUSE.is_set():
                time.sleep(90)
                PAUSE.clear()
            jobs.append((i, s, pool.submit(get, s)))
            if raw(s) is None:
                time.sleep(0.72)
            while len(jobs) >= 2:
                j, x, t = jobs.pop(0)
                print(j, x, t.result(), flush=True)
        for i, s, t in jobs:
            print(i, s, t.result(), flush=True)


def assemble():
    series = {}
    for s in names():
        if re.fullmatch("[A-Z0-9-]+", s) and raw(s):
            try:
                t = bars(raw(s), s)
                if len(t):
                    series[s] = t
            except (ValueError, TypeError, KeyError, IndexError):
                pass
    days = series["IJR"].index
    assert days[-1] == pd.Timestamp("2026-12-11")
    arrays = {
        k: np.column_stack([v[k].reindex(days) for v in series.values()])
        for k in ["adj", "last", "volume"]
    }
    np.savez_compressed(
        WORK / "ijr.npz", names=np.array(list(series)), dates=days.to_numpy(), **arrays
    )
    print("Price histories", len(series), len(days), flush=True)


if __name__ == "__main__":
    retrieve()
    assemble()
