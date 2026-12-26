"""Freeze earlier order attributes and the two execution-day stock prints."""

import numpy as np
import pandas as pd
from bands import BASE, IN, WORK
from extract_open import frame

VALIDATION = BASE.parents[1] / "validation"


def build():
    df = pd.read_csv(WORK / "earlier.csv")
    df["source"] = "earlier"
    final = pd.read_csv(BASE.parent / "inputs/prior_ledger.csv")
    final["source"] = "later"
    final["block"] = "2022-03-01"
    final["beta"] = pd.read_csv(BASE.parent / "inputs/old_signals.csv").beta
    a = (
        pd.read_csv(VALIDATION / "output/stocks_frozen/trades.csv.gz")
        .query("variant=='model'")
        .copy()
    )
    a["source"] = "stocks"
    ledger = pd.concat([df, final, a], ignore_index=True)
    fields = [
        "source",
        "block",
        "pair",
        "direction",
        "signal_date",
        "entry_date",
        "exit_signal_date",
        "exit_date",
        "exit_reason",
        "beta",
        "gross_notional",
        "net_pnl",
    ]
    ledger = ledger[fields]
    for k in ["block", "signal_date", "entry_date", "exit_signal_date", "exit_date"]:
        ledger[k] = pd.to_datetime(ledger[k])
    tickers = sorted(set(s for pair in ledger.pair for s in pair.split("/")))
    print(len(tickers), "symbols", len(ledger), "trades", flush=True)
    cached = {}
    for i, s in enumerate(tickers):
        path = VALIDATION / "prices" / (s + ".json")
        if path.is_file():
            cached[s] = frame(s, path, "1980-01-01")
        if i % 100 == 0:
            print("Symbols checked", i, flush=True)
    calendar = []
    paths = []
    offset = [0]
    details = []
    for name, z in ledger.groupby("source", sort=False):
        prices = pd.read_csv(
            VALIDATION / ("inputs/" + ("stocks" if name == "stocks" else "midcaps") + ".csv.gz"),
            parse_dates=True,
            index_col=0,
            float_precision="round_trip",
        )
        finish = {"earlier": "2022-02-28", "later": "2026-12-11", "stocks": "2026-12-11"}[name]
        calendar.extend((name, date) for date in prices.loc[z.block.min() : finish].index)
        for r in z.itertuples():
            assert r.Index == len(paths)
            syms = r.pair.split("/")
            q = prices[syms].loc[r.signal_date : r.exit_date]
            assert (
                q.index[1] == r.entry_date
                and q.index[-1] == r.exit_date
                and np.isfinite(q).all().all()
            )
            assert q.index[-2] == r.exit_signal_date or (
                r.exit_reason == "end_of_sample" and r.exit_signal_date == r.exit_date
            )
            paths.append(q.to_numpy())
            offset.append(offset[-1] + len(q))
            for day in (r.entry_date, r.exit_date):
                for s in syms:
                    if s not in cached or cached[s] is None or day not in cached[s].index:
                        ratio = ret = np.nan
                    else:
                        row = cached[s].loc[day]
                        ratio, ret = row.ratio, row.ret
                    details.append(dict(ticker=s, date=day, ratio=ratio, ret=ret))
    table = pd.DataFrame(details).drop_duplicates()
    assert not table.duplicated(["ticker", "date"]).any()
    for name, t in [
        ("past_opens", table),
        ("past_orders", ledger),
        ("past_dates", pd.DataFrame(calendar, columns=["source", "date"])),
    ]:
        t.to_csv(IN / (name + ".csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(IN / "past_prices.npz", prices=np.vstack(paths), offsets=np.array(offset))
    print(ledger.groupby("source").size())


if __name__ == "__main__":
    build()
