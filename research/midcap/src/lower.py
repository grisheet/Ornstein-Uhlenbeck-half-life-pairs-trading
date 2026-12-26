"""Generate disjoint size-rank comparison panels for the exploratory check."""

import numpy as np
import pandas as pd

from panels import CACHE, OUT, quarters, rank, save, year


def prepare():
    entries = []
    hist = {}
    for y in range(2005, 2025):
        for j in range(y - 2, y + 1):
            if j not in hist:
                hist[j] = year(j)
        hist = {a: b for a, b in hist.items() if a >= y - 2}
        dates = np.unique(np.concatenate([u.d.unique() for u in hist.values()]))
        ix = pd.to_datetime(dates, format="%Y%m%d")
        for lo, hi in quarters(ix, y):
            table = hist[ix[lo - 1].year]
            names, info = rank(table[table.d == dates[lo - 1]], 900)
            idx = pd.Index(names)
            days = pd.Index(dates[lo - 252 : hi])
            ret = np.full((len(days), len(idx)), np.nan, dtype="f4")
            prc = ret.copy()
            for yr in range(ix[lo - 252].year, ix[hi - 1].year + 1):
                v = hist[yr]
                a = v[v.id.isin(names) & v.d.between(days[0], days[-1])]
                it = days.get_indexer(a.d)
                jj = idx.get_indexer(a.id)
                ret[it, jj] = a.ret
                prc[it, jj] = a.prc
            with np.load(CACHE / ("rank-" + ix[lo].strftime("%Y%m") + ".npz")) as f:
                assert set(f["names"]).isdisjoint(map(str, names))
            save(entries, "lower", ix[lo - 252 : hi], names, ret, prc, info)
        print("built", y, flush=True)
    pd.DataFrame(entries).to_csv(OUT / "lower_coverage.csv", index=False)


if __name__ == "__main__":
    prepare()
