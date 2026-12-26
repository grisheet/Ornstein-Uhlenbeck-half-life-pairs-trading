"""Common unaltered samples for the post-study diagnostics."""

import numpy as np
import pandas as pd
from accounts import open_data
from bands import IN, OUT
from calendar_check import BOOKS, opening_days, flags
from history import data


def windows():
    _, days, paths = data()
    prev = pd.read_csv(
        OUT / "history_scored.csv.gz",
        parse_dates=["quarter", "signal", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    assert prev.primary.all() and prev.kind.eq("ou").all()
    assert (prev.later == flags(prev, opening_days(prev))).all()
    for book in BOOKS:
        ix = pd.DatetimeIndex(days.loc[(days.book == book) & (days.date.dt.year >= 1985), "date"])
        a = prev.loc[prev.book.eq(book)].sort_values(["signal", "rank"]).reset_index(drop=True)
        yield "1985-2004", book, a, ix, paths[a.eid.to_numpy()]
    events, days, marks = open_data()
    now = events.loc[events.kind.eq("ou")].copy()
    now["later"] = flags(now, opening_days(now))
    e = pd.read_csv(
        IN / "events.csv.gz",
        usecols=["eid", "innovation", "recent_risk", "speed"],
        float_precision="round_trip",
    )
    now = now.merge(e, on="eid", validate="one_to_one")
    for book in [*BOOKS, "fund", "recent"]:
        ix = pd.DatetimeIndex(days.loc[(days.book == book) & (days.date.dt.year >= 2005), "date"])
        a = now.loc[now.book.eq(book)].sort_values(["signal", "rank"]).reset_index(drop=True)
        name = {"fund": "2020-2024", "recent": "2025-2026"}.get(book, "2005-2024")
        assert np.array_equal(ix[ix.get_indexer(a.signal) + 22], a.mature)
        yield name, book, a, ix, marks[a.eid.to_numpy()]


def reference(window, book):
    if window == "1985-2004":
        saved = pd.read_csv(OUT / "history_accounts.csv")
        u = saved[(saved.window == window) & (saved.group == book)].set_index("rule")
        return u.loc["selector", "standard"], u.loc["calendar", "standard"]
    saved = pd.read_csv(OUT / "performance.csv")
    key = "full" if book == "rank" else book
    x = saved.loc[saved.group.eq(key) & saved.rule.eq("new") & saved.kind.eq("ou"), "total"].item()
    cal = pd.read_csv(OUT / "calendar_test.csv")
    y = cal.query("window=='full' and group==@book").standard.item() if book in BOOKS else None
    return x, y
