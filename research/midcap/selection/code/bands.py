"""Build previously unevaluated comparison groups using prior-quarter ranks."""

from pathlib import Path

import numpy as np
import pandas as pd
from panels import CACHE, quarters, rank, year

BASE = Path(__file__).resolve().parents[1]
IN = BASE / "inputs"
OUT = BASE / "results"
WORK = BASE / "work"


def build():
    hist = {}
    WORK.mkdir(exist_ok=True)
    records = []
    for y in range(2005, 2025):
        hist = {yr: hist[yr] if yr in hist else year(yr) for yr in range(y - 2, y + 1)}
        dates = np.unique(np.concatenate([u.d.unique() for u in hist.values()]))
        ix = pd.to_datetime(dates, format="%Y%m%d")
        for lo, hi in quarters(ix, y):
            table = hist[ix[lo - 1].year]
            period = ix[lo].strftime("%Y%m")
            used = set()
            for g in ("rank", "lower"):
                with np.load(CACHE / (g + "-" + period + ".npz")) as z:
                    assert set(z["names"]).isdisjoint(used)
                    used.update(z["names"])
                    np.testing.assert_array_equal(pd.DatetimeIndex(z["dates"]), ix[lo - 252 : hi])
            for name, offset in [("large", 100), ("small", 1300)]:
                ids, info = rank(table[table.d == dates[lo - 1]], offset)
                assert len(ids) == 400 and used.isdisjoint(map(str, ids))
                used.update(map(str, ids))
                days = pd.Index(dates[lo - 252 : hi])
                ret = np.full((len(days), len(ids)), np.nan, "f4")
                prc = ret.copy()
                for yr in range(ix[lo - 252].year, ix[hi - 1].year + 1):
                    h = hist[yr]
                    v = h[h.id.isin(ids) & h.d.between(days[0], days[-1])]
                    it = days.get_indexer(v.d)
                    jj = pd.Index(ids).get_indexer(v.id)
                    assert (it >= 0).all() and (jj >= 0).all()
                    ret[it, jj] = v.ret
                    prc[it, jj] = v.prc
                assert np.isfinite(prc[251]).all()
                records.append(
                    dict(book=name, cutoff=ix[lo - 1], first=ix[lo], last=ix[hi - 1], **info)
                )
                np.savez_compressed(
                    WORK / (name + "-" + period + ".npz"),
                    dates=ix[lo - 252 : hi].to_numpy(dtype="datetime64[D]"),
                    names=np.array(ids, dtype=str),
                    returns=ret,
                    prices=prc,
                )
            assert len(used) == 1600
        print("Built comparison panels", y, flush=True)
    pd.DataFrame(records).to_csv(IN / "bands.csv", index=False)


if __name__ == "__main__":
    build()
