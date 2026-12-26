"""Assemble earlier features and price paths from the pre-existing raw history cache."""

import numpy as np
import pandas as pd
from bands import CACHE, IN
from panel import form
from panels import rank, quarters, year


def build():
    hist = {}
    rows, paths, coverage, sessions = [], [], [], []
    for y in range(1970, 2005):
        hist = {j: hist[j] if j in hist else year(j) for j in range(y - 2, y + 1)}
        daily = np.unique(np.concatenate([a.d.unique() for a in hist.values()]))
        ix = pd.to_datetime(daily, format="%Y%m%d")
        for lo, hi in quarters(ix, y):
            cut = hist[ix[lo - 1].year]
            prior = cut[cut.d == daily[lo - 1]]
            slots = {"rank": 500}
            if y >= 1985:
                slots.update(large=100, lower=900, small=1300)
            ids = {k: rank(prior, n)[0] for k, n in slots.items()}
            all_ids = pd.Index(sorted(set(x for g in ids.values() for x in g)))
            assert len(all_ids) == len(slots) * 400
            obs = pd.concat(
                [
                    b[b.id.isin(all_ids) & b.d.between(daily[lo - 252], daily[hi - 1])]
                    for b in hist.values()
                ],
                ignore_index=True,
            )
            days = pd.Index(daily[lo - 252 : hi])
            time = days.get_indexer(obs.d)
            col = all_ids.get_indexer(obs.id)
            assert time.min() >= 0 and col.min() >= 0
            ret = np.full((len(days), len(all_ids)), np.nan, np.float32)
            px = ret.copy()
            ret[time, col] = obs.ret
            px[time, col] = obs.prc
            for name, numbers in ids.items():
                order = all_ids.get_indexer(numbers)
                a, b = ret[:, order], px[:, order]
                ds = ix[lo - 252 : hi]
                if name == "rank":
                    with np.load(CACHE / ("rank-" + ix[lo].strftime("%Y%m") + ".npz")) as source:
                        np.testing.assert_array_equal(
                            source["names"], np.array(numbers, dtype=str)
                        )
                        np.testing.assert_array_equal(source["returns"], a)
                        np.testing.assert_array_equal(source["prices"], b)
                part, prices, diag = form(
                    ds,
                    np.array(numbers, dtype=str),
                    a,
                    b,
                    name,
                    extend=name == "rank" and y >= 1980,
                )
                assert all(v["kind"] == "ou" for v in part)
                rows.extend(part)
                paths.extend(prices)
                coverage.append(dict(**diag, events=len(part), prior=ix[lo - 1]))
                sessions.extend((name, d) for d in ds[252:])
        print("Earlier histories", y, len(rows), flush=True)
    x = pd.DataFrame(rows)
    x.insert(0, "eid", np.arange(len(x)))
    assert not x.duplicated(["book", "id_a", "id_b", "signal"]).any()
    assert len(x) == len(paths) and x.mature.notna().all() and len(coverage) == 380
    for key, frame in [
        ("events", x),
        ("calendar", pd.DataFrame(sessions, columns=["book", "date"])),
        ("coverage", pd.DataFrame(coverage)),
    ]:
        frame.to_csv(
            IN / ("history_" + key + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    np.savez_compressed(IN / "history_paths.npz", path=np.stack(paths))


if __name__ == "__main__":
    build()
