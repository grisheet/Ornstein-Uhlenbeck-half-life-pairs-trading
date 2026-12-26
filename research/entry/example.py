"""Synthetic historical packet for exercising the local forecast journal."""

from paper import exchange_calendar, fingerprint
import numpy as np
import json
import argparse


def example(phase):
    dates = exchange_calendar()
    extra = int(phase == "review")
    n = 252 + extra
    pos = dates.get_loc("2024-03-01")
    ds = dates[pos - 251 : pos + 1 + extra].strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(751)
    market = rng.normal(0, 0.01, 253)
    level = np.zeros(253)
    for i in range(1, 251):
        level[i] = 0.87 * level[i - 1] + rng.normal(0, 0.008)
    level[251:] = [-0.043, -0.037]
    moves = np.diff(level, prepend=0)
    return dict(
        pair="SYNTHETIC-A-B",
        phase=phase,
        as_of=ds[-1],
        signal=ds[251],
        dates=ds,
        long=np.expm1(market + moves / 2)[:n].tolist(),
        short=np.expm1(market - moves / 2)[:n].tolist(),
        market=market[:n].tolist(),
        prices=[45.0, 33.0],
    )


def outcome(phase):
    pkt = example(phase)
    d = exchange_calendar()
    i = d.get_loc(pkt["as_of"]) + 1
    n = 2 if phase == "signal" else 5
    rows = [[0.01, -0.01, 45.45, 32.67]]
    for j in range(1, n):
        rows.append([0.002, 0.001, rows[-1][2] * 1.002, rows[-1][3] * 1.001])
    return dict(
        pair=pkt["pair"],
        signal=pkt["signal"],
        phase=phase,
        input_hash=fingerprint(pkt),
        dates=d[i : i + n].strftime("%Y-%m-%d").tolist(),
        marks=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["signal", "review"])
    parser.add_argument("--outcome", action="store_true")
    args = parser.parse_args()
    print(json.dumps((outcome if args.outcome else example)(args.phase)))
