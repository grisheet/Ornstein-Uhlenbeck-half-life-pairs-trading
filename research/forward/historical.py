"""Rebuild 2024 day by day. Requires annual cache and Study 08 private results."""

import argparse
import sqlite3
from journal import append, summary
from scanner import DATES, sessions, Panel, outcome, CLOCK, ROOT
from assemble import read_year, ranking
from pathlib import Path
import pandas as pd
import numpy as np


def validate(cache):
    conn = sqlite3.connect(":memory:")
    base = ROOT.parent / "transfer/runs"
    orig = pd.read_csv(base / "forecasts.csv.gz")
    late = pd.read_csv(base / "late_scores.csv.gz")
    old = pd.concat([orig, late], ignore_index=True)
    old = (
        old[(old.book == "bridge") & old.signal.str.startswith("2024")]
        .sort_values(["signal", "rank"])
        .reset_index(drop=True)
    )
    source = np.concatenate([read_year(cache, y) for y in (2022, 2023, 2024)])
    events = []
    for m in [1, 4, 7, 10]:
        q = DATES[DATES >= pd.Timestamp(2024, m, 1)][0]
        dates, quarter = sessions(q)
        dates, _ = sessions(quarter[-1])
        rankdate = int(dates[251].strftime("%Y%m%d"))
        stocks = ranking(source[source["d"] == rankdate])[1700:2500]
        i = pd.Index(dates.strftime("%Y%m%d").astype(int)).get_indexer(source["d"])
        j = pd.Index(stocks).get_indexer(source["id"])
        valid = (i >= 0) & (j >= 0)
        gp = np.full((len(dates), 800, 2), np.nan, np.float32)
        gp[i[valid], j[valid]] = np.column_stack(
            [source["ret"][valid], source["prc"][valid]]
        )
        p = Panel(dates, stocks.astype(str), gp[:, :, 0], gp[:, :, 1])
        for k in range(253, len(dates) + 1):
            now = append(
                conn,
                Panel(dates[:k], p.names, p.returns[:k], p.prices[:k]),
                [],
                "replay",
                CLOCK.at[dates[k - 1], "close"],
            )
            for e in now["signals"]:
                events.append(dict(**e, net=outcome(p, e, 1)["net"]))
        print(m, len(events), flush=True)
    t = pd.DataFrame(events)
    pd.testing.assert_frame_equal(t[["signal", "rank"]], old[["signal", "rank"]])
    np.testing.assert_allclose(t.expected, old.full, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(t.net, old.outcome, rtol=0, atol=1.0e-10)
    print(
        "2024 matched",
        len(t),
        "max difference",
        abs(t.expected - old.full).max(),
        abs(t.net - old.outcome).max(),
    )
    report = summary(conn)
    print(report)
    np.testing.assert_equal(
        [report["signals"], report["missing_sessions"], report["known_missed_signals"]],
        [55, 0, 0],
    )
    np.testing.assert_equal(sum(x["pending"] for x in report["groups"]), 0)
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    validate(parser.parse_args().cache)
