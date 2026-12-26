"""Deterministic synthetic rank panel. Does not fetch financial data."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scanner import Panel, sessions, CLOCK, ROOT


def sample():
    dates, _ = sessions("2027-01-11")
    gen = np.random.default_rng(751)
    n = len(dates)
    market = gen.normal(0, 0.01, n)
    spread = np.zeros(n)
    for i in range(1, 252):
        spread[i] = 0.87 * spread[i - 1] + gen.normal(0, 0.008)
    spread[252:] = np.linspace(-0.059, -0.016, n - 252)
    step = np.diff(spread, prepend=0)
    r = gen.normal(0, 0.015, (n, 800))
    r[:, 0] = market + step / 2
    r[:, 400] = market - step / 2
    prices = 50 * np.exp(r.cumsum(axis=0))
    return Panel(
        dates, np.array([f"SIM{i:04}" for i in range(800)]), np.expm1(r), prices
    )


def partial(p, i):
    return Panel(p.dates[:i], p.names, p.returns[:i], p.prices[:i])


def quote(p):
    close = CLOCK.at[p.dates[253], "close"]
    a, b = p.prices[253, [0, 400]].tolist()
    return dict(
        long=p.names[0],
        short=p.names[400],
        time=close.isoformat(),
        loan_time=(close - pd.Timedelta(minutes=30)).isoformat(),
        long_bid=a - 0.01,
        long_ask=a + 0.01,
        short_bid=b - 0.01,
        short_ask=b + 0.01,
        source="synthetic",
        available_shares=0,
        annual_rate=0.07,
    )


def observation(p, idx):
    close = CLOCK.at[p.dates[idx], "close"]
    a, b = p.prices[idx, [0, 400]].tolist()
    return dict(
        long=str(p.names[0]),
        short=str(p.names[400]),
        time=close.isoformat(),
        source="synthetic",
        long_bid=a - 0.01,
        long_ask=a + 0.01,
        short_bid=b - 0.01,
        short_ask=b + 0.01,
        long_bid_size=100,
        long_ask_size=100,
        short_bid_size=100,
        short_ask_size=100,
        loan=dict(
            time=(close - pd.Timedelta(minutes=30)).isoformat(),
            source="synthetic",
            status="confirmed",
            shares=100,
            annual_rate=0.07,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "private/demo")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    p = sample()
    for i in range(253, len(p.dates) + 1):
        partial(p, i).save(args.folder / f"{i - 252}.npz")
        if i > 253:
            (args.folder / f"tape-{i - 252}.json").write_text(
                json.dumps([observation(p, i - 1)], indent=2)
            )
    (args.folder / "quotes.json").write_text(json.dumps([quote(p)]))
    print("Synthetic example written to", args.folder)
