"""Optional upstream assembly. Only needed with the prior research cache."""

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from formation import form, FEATURES, CONTEXT

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "inputs"
PRIOR = ROOT.parent / "selection"
SOURCE = PRIOR / "inputs"
CACHE = ROOT.parent / "cache"
GZIP = {"method": "gzip", "mtime": 0}
COLUMNS = [
    "book",
    "quarter",
    "signal",
    "mature",
    "rank",
    "primary",
    "id_a",
    "id_b",
    "gap",
    "innovation",
    *FEATURES,
    *CONTEXT,
]
KEY = ["book", "signal", "id_a", "id_b"]


def load_older(prefix):
    t = pd.read_csv(
        SOURCE / (prefix + "events.csv.gz"),
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    x = t.loc[t.kind.eq("ou") & t.book.isin(["rank", "fund", "recent"])]
    with np.load(SOURCE / ("history_paths.npz" if prefix else "marks.npz")) as z:
        p = z["path"][x.eid.to_numpy()]
    q = pd.read_csv(SOURCE / (prefix + "calendar.csv.gz"), parse_dates=["date"])
    return x[COLUMNS].copy().reset_index(drop=True), p, q[q.book.isin(x.book.unique())]


def source(name):
    with np.load(CACHE / name) as z:
        return {k: z[k] for k in ("returns", "prices", "dates", "names")}


def join_panels(a, b):
    assert np.array_equal(a["dates"], b["dates"]) and not set(a["names"]) & set(b["names"])
    return dict(
        dates=a["dates"],
        names=np.r_[a["names"], b["names"]],
        returns=np.column_stack([a["returns"], b["returns"]]),
        prices=np.column_stack([a["prices"], b["prices"]]),
    )


def run():
    a, p, d = load_older("history_")
    b, q, e = load_older("")
    both = a.signal.dt.year >= 1995
    earlier = b.signal.dt.year < 2005
    shared = b[earlier].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[both].reset_index(drop=True), shared, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(p[both], q[earlier])
    print("Matched earlier opportunities and marks", len(shared), flush=True)
    t = pd.concat([a, b[~earlier]], ignore_index=True)
    path = np.concatenate([p, q[~earlier]])
    days = pd.concat([d, e[e.date.dt.year >= 2005]], ignore_index=True)
    rows = []
    marks = []
    meta = []
    for file in sorted(CACHE.glob("lower-*.npz")):
        period = file.stem.split("-")[-1]
        top = source("rank-" + period + ".npz")
        low = source(file.name)
        pair = join_panels(top, low)
        names = set(top["names"])
        dates = pd.DatetimeIndex(pair["dates"]).as_unit("ns")
        raw, prices, info = form(
            dates, pair["names"], pair["returns"], pair["prices"], "cross", names
        )
        assert all((r["id_a"] in names) != (r["id_b"] in names) for r in raw)
        meta.append(dict(**info, signals=len(raw), formation=dates[251]))
        for r in raw:
            r["upper_id"] = r["id_a"] if r["id_a"] in names else r["id_b"]
        rows.extend(raw)
        marks.extend(prices)
        if period == "202401":
            np.savez_compressed(IN / "example_cross.npz", **pair)
        if period.endswith("10"):
            print(period, len(rows), flush=True)
    assert len(meta) == 80
    cross = pd.DataFrame(rows)
    t = pd.concat([t, cross], ignore_index=True)
    days = pd.concat(
        [days, days.loc[days.book.eq("rank") & days.date.dt.year.ge(2005)].assign(book="cross")],
        ignore_index=True,
    )
    path = np.concatenate([path, np.stack(marks)])
    assert (
        len(path) == len(t)
        and not t.duplicated(KEY).any()
        and not days.duplicated(["book", "date"]).any()
    )
    t.insert(0, "eid", np.arange(len(t)))
    previous = PRIOR / "validation/output"
    f = pd.read_csv(
        previous / "direct_events.csv.gz",
        parse_dates=["signal"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    bench = t.loc[t.primary & t.book.ne("cross") & t.signal.dt.year.ge(2005), [*KEY, "eid"]].merge(
        f[[*KEY, "eid", "deadline", "direct_approval"]].rename(columns={"eid": "old_id"}),
        on=KEY,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert bench._merge.eq("both").all()
    bench[["eid", "old_id", "deadline", "direct_approval"]].to_csv(
        IN / "previous.csv", index=False
    )
    shutil.copy2(previous / "direct_trades.csv", IN / "previous_trades.csv")
    for name, df in [("events", t), ("sessions", days), ("formation", pd.DataFrame(meta))]:
        df.to_csv(IN / (name + ".csv.gz"), index=False, compression=GZIP)
    np.savez_compressed(IN / "marks.npz", path=path)
    for filename in ["opens.csv.gz", "links.csv.gz"]:
        shutil.copy2(SOURCE / filename, IN / filename)
    for code in ["rank-200810", "rank-201904", "recent-202604", "recent-202607"]:
        shutil.copy2(CACHE / (code + ".npz"), IN / ("example_" + code + ".npz"))
    print(t.groupby(["book", "primary"]).size())


if __name__ == "__main__":
    run()
