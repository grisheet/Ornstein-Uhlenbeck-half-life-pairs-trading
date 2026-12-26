"""Create one daily snapshot from a point-in-time stock list and daily bars."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scanner import Panel, require, sessions


def members(stocks, date):
    require(
        set(stocks.columns) == {"date", "id", "market_cap"} and len(stocks) >= 2500,
        "Supply the eligible common-stock universe",
    )
    require(
        stocks.date.eq(str(date.date())).all(),
        "Stock list must be from the preceding quarter close",
    )
    names = stocks.id
    require(
        names.is_unique and names.str.fullmatch(r"[^\s]{1,60}").all(),
        "Invalid or duplicate security ID",
    )
    cap = pd.to_numeric(stocks.market_cap, errors="raise")
    require((np.isfinite(cap) & (cap > 0)).all(), "Invalid market value")
    ranked = stocks.assign(market_cap=cap).sort_values(
        ["market_cap", "id"], ascending=[False, True]
    )
    return ranked.id.iloc[1700:2500].to_numpy(dtype=str)


def prepare(stocks, observations, day):
    dates, _ = sessions(day)
    names = members(stocks, dates[251])
    require(
        set(observations.columns) == {"date", "id", "total_return", "price"},
        "Unexpected daily bar fields",
    )
    items = observations[observations.id.isin(names)].copy()
    expected = pd.MultiIndex.from_product(
        [dates.strftime("%Y-%m-%d"), names], names=["date", "id"]
    )
    rows = items.set_index(["date", "id"])
    require(
        rows.index.is_unique
        and len(rows) == len(expected)
        and expected.isin(rows.index).all(),
        "Supply one row per security and session, including missing marks",
    )
    ordered = rows.reindex(expected)

    def array(field):
        values = pd.to_numeric(ordered[field].replace("", np.nan), errors="raise")
        return values.to_numpy(dtype=float).reshape(len(dates), len(names))

    return Panel(dates, names, array("total_return"), array("price")).validate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day")
    parser.add_argument("stocks", type=Path)
    parser.add_argument("bars", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    def read(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    panel = prepare(read(args.stocks), read(args.bars), args.day)
    require(args.destination.suffix == ".npz", "Destination must end in .npz")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("xb") as f:
        panel.save(f)
    print(
        args.destination, len(panel.dates), "sessions", len(panel.names), "securities"
    )


if __name__ == "__main__":
    main()
