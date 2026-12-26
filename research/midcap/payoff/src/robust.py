"""Concentration, activity and fee sensitivity for the fixed calendar test."""

import json
from dataclasses import replace
import numpy as np
import pandas as pd
from policy import OUT
from accounts import books, break_even
from engine import Fills, OPTIONS
from short import additional


def combine(accounts):
    return np.mean([a.daily for a in accounts], axis=0)


def omissions(name, accounts, key):
    d = accounts[0].fills.book.days
    r = combine(accounts)
    original = (1 + r).prod() - 1
    prior = np.r_[1.0, (1 + r).cumprod()[:-1]]
    contributions = []
    for a in accounts:
        b = a.fills.book
        assert b.days.equals(d)
        weight = prior / np.r_[1.0, (1 + a.daily).cumprod()[:-1]] / len(accounts)
        span = b.at[:, None] + np.arange(1, 23)
        delta = a.fills.gross - a.fee * a.fills.fees - a.borrow * a.fills.carry
        net = (weight[span] * delta).sum(axis=1) * a.sizes
        contributions.append(
            pd.DataFrame(dict(eid=b.signals.eid, signal=b.signals.signal, net=net))[a.sizes > 0]
        )
    trade = pd.concat(contributions, ignore_index=True)
    np.testing.assert_allclose(trade.net.sum(), original, atol=1e-11)

    def recompute(masks):
        simulated = []
        for a, mask in zip(accounts, masks, strict=True):
            simulated.append(a.fills.schedule(a.fee, a.borrow, allow=a.fills.book.active & ~mask))
        return (1 + combine(simulated)).prod() - 1

    best = trade.loc[trade.net.idxmax()]
    date = trade.groupby("signal").net.sum().idxmax()
    year = trade.groupby(trade.signal.dt.year).net.sum().idxmax()
    summary = dict(
        group=name,
        case=key,
        trades=len(trade),
        dates=trade.signal.nunique(),
        total=original,
        active_days=int((np.sum([a.gross for a in accounts], axis=0) > 0).sum()),
        sessions=len(d),
        best_trade=best.eid,
        best_date=date,
        best_year=year,
    )
    for title, field, value in [
        ("trade", "eid", best.eid),
        ("date", "signal", date),
        ("year", "year", year),
    ]:
        series = [a.fills.book.signals for a in accounts]
        summary["without_" + title] = recompute(
            [
                (t[field] if field != "year" else t.signal.dt.year).eq(value).to_numpy()
                for t in series
            ]
        )
    np.testing.assert_allclose(
        summary["without_year"], (1 + r[d.year != year]).prod() - 1, atol=1e-11
    )
    if len(accounts) == 1:
        z, fee, status = break_even(accounts[0].fills)
    else:

        def trial(c):
            return (1 + combine([a.fills.schedule(c, 2) for a in accounts])).prod() - 1

        z = trial(0)
        if z <= 0:
            fee, status = np.nan, "loss_at_zero"
        elif trial(200) >= 0:
            fee, status = np.nan, "above_range"
        else:
            low, high = 0.0, 200.0
            for _ in range(22):
                m = (low + high) / 2
                if trial(m) > 0:
                    low = m
                else:
                    high = m
            fee, status = (high + low) / 2, "solved"
    summary.update(fee_zero=z, break_even_bps=fee, status=status)
    history = []
    for title, years in (
        [(str(y), [y]) for y in range(2005, 2025)]
        + [(f"{y}-{y + 4}", range(y, y + 5)) for y in range(2005, 2025, 5)]
        + [("2008+2009+2020", [2008, 2009, 2020]), ("2015-2024", range(2015, 2025))]
    ):
        on = np.isin(d.year, years)
        history.append(
            dict(
                group=name,
                case=key,
                period=title,
                trades=trade.signal.dt.year.isin(years).sum(),
                within=(1 + r[on]).prod() - 1,
                without=(1 + r[~on]).prod() - 1,
            )
        )
    return summary, history


def run():
    models = json.loads((OUT / "models.json").read_text())
    rank, cross = list(books())[:2]
    specs = [rank, cross, *additional(models, rank.days)]
    rows, periods = [], []
    for key in ("standard", "joint"):
        op = OPTIONS[key]
        groups = {}
        for b in specs:
            u = replace(b, timed=True, signals=b.signals.assign(deadline=4))
            a = Fills(u, op.entry, op.exit).schedule(op.fee, op.borrow)
            groups[b.name] = [a]
        groups["combined"] = groups["upper"] + groups["lower"]
        for name, accounts in groups.items():
            x, y = omissions(name, accounts, key)
            rows.append(x)
            periods.extend(y)
    pd.DataFrame(rows).to_csv(OUT / "short_influence.csv", index=False)
    pd.DataFrame(periods).to_csv(OUT / "short_periods.csv", index=False)


if __name__ == "__main__":
    run()
