"""Future outcomes are kept apart from the contemporaneous signal features."""

import numpy as np
import pandas as pd

from signals import CACHE, OUT, H, load


def marks(path):
    # Order is candidate long then short. A missing quote is never filled from a later date.
    v = path[:, :, :2]
    px = path[:, :, 2:4]
    return np.isfinite(v) & (v > -1) & np.isfinite(px) & (px != 0)


def remaining(path, distance):
    v = path[:, :, :2]
    ok = marks(path)
    steps = np.where(ok, v, 0.0)
    x = np.log1p(steps)
    rem = 1 - (x[:, :, 0] - x[:, :, 1]).cumsum(axis=1) / distance[:, None]
    if path.shape[2] == 5:
        rem = path[:, :, 4].copy()
    rem[~np.logical_and.accumulate(ok.all(axis=2), axis=1)] = np.nan
    return rem


def simulate(path, distance, horizon, fees=10.0, borrow=200.0, lag=1, shock=0.30):
    # Dollar-neutral at fill, fixed adjusted units until liquidation. Day 1 is the close after the signal.
    n = len(path)
    nxt = np.arange(n)
    days = np.arange(1, 23)[None, :]
    assert lag in (1, 2)
    h = np.broadcast_to(np.asarray(horizon, dtype=int), (n,))
    assert np.isin(h, H).all()
    fresh = marks(path)
    ok = fresh.all(axis=2)
    fill = ok[:, :lag].all(axis=1)
    first_missing = np.where(~ok, days, 23).min(axis=1)
    left = remaining(path, distance)
    target = (left <= 0.5) & (days >= lag)
    stop = (left >= 1.5) & (days >= lag)
    first = np.where((target | stop), days, 23).min(axis=1)
    intended = np.minimum(first, h)
    exit_day = np.minimum(first_missing, intended + lag)
    bad = first_missing <= intended + lag
    exit_day = np.where(fill, exit_day, lag)
    end = exit_day - 1
    reason = np.select(
        [~fill, bad, first > h, target[nxt, intended - 1]],
        ["no_fill", "gap", "timeout", "target"],
        default="stop",
    )
    # For an unobserved open leg, only the exposure on the affected leg suffers the stress.
    rel = np.where((days > lag)[:, :, None] & fresh, 1.0 + path[:, :, :2], 1.0).cumprod(axis=1)
    shockday = (days == first_missing[:, None]) & (days > lag)
    rel[:, :, 0] *= np.where(shockday & ~fresh[:, :, 0], 1.0 - shock, 1.0)
    rel[:, :, 1] *= np.where(shockday & ~fresh[:, :, 1], 1.0 + shock, 1.0)
    active = (days >= lag) & (days <= exit_day[:, None]) & fill[:, None]
    prices = rel.sum(axis=2) * 0.5
    change = (rel[:, :, 0] - rel[:, :, 1]) * 0.5
    gross = np.diff(change, axis=1, prepend=0.0) * active
    fees_path = fees * 1e-4 * ((days == lag) + (days == exit_day[:, None]) * prices) * active
    borrow_path = (
        borrow * 1e-4 / 252 * 0.5 * np.roll(rel[:, :, 1], 1, axis=1) * active * (days > lag)
    )
    daily = gross - fees_path - borrow_path
    live = active & (days < exit_day[:, None])
    amount = prices * live
    summaries = pd.DataFrame(
        dict(
            filled=fill,
            entry_day=lag,
            exit_day=exit_day,
            reason=reason,
            gross=gross.sum(axis=1),
            fees=fees_path.sum(axis=1),
            borrow=borrow_path.sum(axis=1),
            net=daily.sum(axis=1),
            midpoint=((path[:, :, 2:4] < 0).any(axis=2) & active).any(axis=1),
            short_exposure=(rel[:, :, 1] * live * 0.5).sum(axis=1),
        )
    )
    np.testing.assert_allclose(summaries.gross, change[nxt, end] * fill, atol=1e-12)
    np.testing.assert_allclose(
        summaries.borrow, summaries.short_exposure * borrow * 1e-4 / 252, atol=1e-12
    )
    return summaries, daily, amount


def labels(df, path):
    gap = abs(df.gap.to_numpy())
    left = remaining(path, gap)
    times = np.where(left <= 0.5, np.arange(1, 23)[None, :], 23).min(axis=1)
    y = pd.DataFrame(
        dict(
            eid=df.eid,
            observed20=np.isfinite(left[:, 19]),
            first_hit=np.where(times <= 20, times, np.nan),
            remaining10=left[:, 9],
            remaining20=left[:, 19],
        )
    )
    for h in H:
        y["hit" + str(h)] = np.where(
            np.isfinite(left[:, h - 1]), (times <= h).astype(float), np.nan
        )
        g, _, _ = simulate(path, gap, h)
        y["ret" + str(h)] = g.net
        y["exit" + str(h)] = g.reason
    return y


if __name__ == "__main__":
    df = load()
    p = np.load(CACHE / "future.npz")["v"]
    y = labels(df, p)
    y.to_csv(OUT / "labels.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(y.groupby(df.book).observed20.agg(["size", "sum"]))
