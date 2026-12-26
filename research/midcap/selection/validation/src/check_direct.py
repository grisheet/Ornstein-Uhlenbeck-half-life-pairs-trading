"""Check saved mid-cap balances without refitting the annual models."""

import numpy as np
import pandas as pd
from direct import replay
from study import IN, OUT


def verify():
    f = pd.read_csv(
        OUT / "direct_events.csv.gz",
        parse_dates=["signal", "mature", "quarter"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    base = pd.read_csv(IN / "direct.csv.gz", usecols=["eid"])
    f.index = pd.Index(base.eid).get_indexer(f.eid)
    assert f.index.min() >= 0 and f.index.is_unique
    cal = pd.read_csv(IN / "direct_calendar.csv.gz", parse_dates=["date"])
    with np.load(IN / "direct.npz") as z:
        path = z["path"]
    daily = pd.read_csv(
        OUT / "direct_daily.csv.gz",
        index_col="date",
        parse_dates=["date"],
        float_precision="round_trip",
    )
    saved = pd.read_csv(
        OUT / "direct_trades.csv",
        parse_dates=["quarter", "signal", "entry", "exit"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    for name, t in f.groupby("book"):
        ix = pd.DatetimeIndex(cal.loc[cal.book.eq(name) & cal.date.dt.year.ge(2005), "date"])
        rows, checks, d, tests, orders, summary = replay(name, t, ix, path)
        pd.testing.assert_frame_equal(d, daily[daily.group == name], atol=1e-11, rtol=1e-10)
        pd.testing.assert_frame_equal(
            orders.reset_index(drop=True),
            saved[saved.group == name].reset_index(drop=True),
            atol=1e-9,
            rtol=1e-10,
        )


if __name__ == "__main__":
    verify()
