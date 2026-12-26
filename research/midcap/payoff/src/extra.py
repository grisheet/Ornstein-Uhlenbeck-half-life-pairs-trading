"""Assemble two new cross-group samples from the existing quarterly coverage archive."""

from pathlib import Path
import numpy as np
import pandas as pd
from prepare import CACHE, PRIOR, IN, COLUMNS, GZIP, join_panels
from formation import form


def read(name, period):
    folder = CACHE if name in ["rank", "lower"] else PRIOR / "work"
    with np.load(Path(folder) / (name + "-" + period + ".npz")) as z:
        return {k: z[k] for k in ("dates", "names", "prices", "returns")}


def run():
    signals, paths, meta = [], [], []
    for file in sorted(CACHE.glob("lower-*.npz")):
        period = file.stem.split("-")[-1]
        members = set()
        for name, x, y in [("upper", "large", "rank"), ("lower", "lower", "small")]:
            a, b = read(x, period), read(y, period)
            z = join_panels(a, b)
            assert members.isdisjoint(z["names"])
            if name == "upper" and period == "200810":
                np.savez_compressed(IN / "example_upper.npz", **z)
            members.update(z["names"])
            first = set(a["names"])
            dates = pd.DatetimeIndex(z["dates"]).as_unit("ns")
            f, p, m = form(dates, z["names"], z["returns"], z["prices"], name, first)
            assert all((s["id_a"] in first) != (s["id_b"] in first) for s in f)
            signals.extend(f)
            paths.extend(p)
            meta.append(dict(**m, signals=len(f), formation=dates[251]))
        assert len(members) == 1600
        if period.endswith("10"):
            print(period, len(signals), flush=True)
    t = pd.DataFrame(signals)[COLUMNS]
    t.insert(0, "eid", np.arange(len(t)) + 100000)
    assert (
        len(t) == len(paths)
        and len(meta) == 160
        and not t.duplicated(["book", "signal", "rank"]).any()
    )
    t.to_csv(IN / "additional.csv.gz", index=False, compression=GZIP)
    np.savez_compressed(IN / "additional.npz", path=np.stack(paths))
    pd.DataFrame(meta).to_csv(IN / "additional_coverage.csv", index=False)
    print(t.groupby("book").size())


if __name__ == "__main__":
    run()
