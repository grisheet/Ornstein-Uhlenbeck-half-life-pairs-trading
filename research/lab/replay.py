"""Matched historical orders, self-financing P&L in dollars. No broker connection."""

import numpy as np
import pandas as pd
from models import update, observed
from audit import check

METHODS = ("equal", "ols", "kalman", "rolling")


def weights(slope):
    return np.array([1.0, slope]) / (1 + slope)


def orders(path, initial, ols, method, lag, days):
    """Cash flows per dollar gross. Day zero of the result is the entry close."""
    check(
        method in METHODS and lag in (1, 2) and 0 < days <= len(path) - lag,
        "Invalid order",
    )
    check(
        observed(path[None, : lag + days]).all() and (path[: lag + days, 2:] > 0).all(),
        "Unpriced or midpoint order",
    )
    fee, borrow = 0.001 * lag, 0.02 * lag / 252
    beta = {"equal": 1.0, "ols": ols}.get(method, np.clip(initial[0], 0.25, 2))
    pos = weights(beta)
    # Columns are gross P&L, transaction cost, stock loan, turnover, gross, signed dollars, common-move P&L.
    cash = np.zeros((days + 1, 7))
    cash[0] = 0.0, fee, 0.0, 1.0, 1.0, pos[0] - pos[1], 0.0
    state = initial
    for i in range(1, days + 1):
        tilt = (pos[0] - pos[1]) * path[lag + i - 1, :2].mean()
        move = pos * path[lag + i - 1, :2]
        charge = borrow * pos[1]
        pos = pos + move
        turnover = 0.0
        if i == days:
            turnover = pos.sum()
            pos[:] = 0.0
        elif method == "rolling":
            # Fill at signal+lag+i, using data only through signal+i.
            # Any such rebalance was submitted strictly before the exit trigger.
            state = update(state, path[i - 1, :2])
            target = weights(np.clip(state[0], 0.25, 2)) * pos.sum()
            turnover = abs(target - pos).sum()
            pos = target
        cash[i] = (
            move[0] - move[1],
            turnover * fee,
            charge,
            turnover,
            pos.sum(),
            pos[0] - pos[1],
            tilt,
        )
    return cash


def account(dates, ledger, t, path, states, ols, case, method):
    lag = {"standard": 1, "joint": 2}[case]
    check(
        ledger.entry.is_monotonic_increasing and ledger.eid.is_unique,
        "Invalid ordering",
    )
    cash = np.zeros((len(dates), 7))
    count = np.zeros(len(dates), int)
    rows = []
    at = dates.get_indexer(ledger.entry)
    end = dates.get_indexer(ledger.exit)
    ids = pd.Index(t.eid).get_indexer(ledger.eid)
    check((ids >= 0).all() and (at >= 0).all() and (end >= 0).all(), "Unknown order")
    check(
        (dates.get_indexer(t.signal.iloc[ids]) + lag == at).all()
        and (end - at == ledger.days).all(),
        "Date mismatch",
    )
    equity = 10000.0
    last = 0
    for k, i, j in zip(ids, at, end, strict=True):
        # Only consume existing cashflows through this close, even for tied entries.
        changes = cash[last + 1 : i + 1, :3].sum(0)
        equity += changes[0] - changes[1:].sum()
        last = i
        amount = min(0.05 * equity, equity - cash[i, 4])
        check(
            amount > 0 and count[i] < 20,
            "Order calendar would diverge under capacity rule",
        )
        unit = orders(path[k], tuple(a[k] for a in states), ols[k], method, lag, j - i)
        flows = unit * amount
        cash[i : j + 1] += flows
        count[i:j] += 1
        equity -= flows[0, 1]
        gross, fees, loan, volume = flows[:, :4].sum(0)
        rows.append(
            dict(
                eid=t.eid.iloc[k],
                entry=dates[i],
                exit=dates[j],
                size=amount,
                pnl=gross,
                common=flows[:, 6].sum(),
                fees=fees,
                borrow=loan,
                turnover=volume,
                net=gross - fees - loan,
            )
        )
    trades = pd.DataFrame(rows)
    changes = cash[:, 0] - cash[:, 1] - cash[:, 2]
    nav = 10000 + changes.cumsum()
    check(nav.min() > 0 and cash[-1, 4] == 0 and count.max() <= 20, "Account failure")
    np.testing.assert_allclose(trades.net.sum(), nav[-1] - 10000, atol=1e-9)
    daily = pd.DataFrame(
        dict(
            date=dates,
            ret=changes / np.r_[10000.0, nav[:-1]],
            gross=cash[:, 4] / nav,
            signed=cash[:, 5] / nav,
            nav=nav,
            positions=count,
        )
    )
    dd = nav / np.maximum.accumulate(np.r_[10000.0, nav])[1:] - 1
    summary = dict(
        method=method,
        case=case,
        trades=len(trades),
        total=nav[-1] / 10000 - 1,
        annual_mean=daily.ret.sum() / 20,
        drawdown=dd.min(),
        turnover=trades.turnover.sum() / 10000,
        fees=trades.fees.sum(),
        borrow=trades.borrow.sum(),
        pnl=trades.pnl.sum(),
        common=trades.common.sum(),
        spread=trades.pnl.sum() - trades.common.sum(),
        exposure=daily.gross.mean(),
        abs_net=abs(daily.signed).mean(),
        peak_net=abs(daily.signed).max(),
    )
    return daily, trades, summary


def replay(t, path, states, ols, ledger, original):
    stats, days, trades = [], [], []
    for group in ("rank", "cross"):
        base = original[original.group == group]
        dates = pd.DatetimeIndex(base.date)
        check(
            len(dates) == 5033 and dates.is_unique and dates.is_monotonic_increasing,
            "Calendar drift",
        )
        schedules = ledger[ledger.group == group]
        check(
            schedules.groupby("eid").case.nunique().eq(2).all(),
            "Unmatched stress schedules",
        )
        ref = t[t.eid.isin(schedules.eid)]
        check((ref.book == group).all() and ref.primary.all(), "Book mismatch")
        for case in ("standard", "joint"):
            schedule = schedules[schedules.case == case]
            for method in METHODS:
                d, fills, s = account(
                    dates, schedule, t, path, states, ols, case, method
                )
                if method == "equal":
                    np.testing.assert_allclose(
                        fills[["size", "net"]],
                        schedule[["size", "net"]],
                        rtol=0,
                        atol=1e-9,
                    )
                    np.testing.assert_allclose(d.ret, base[case], rtol=0, atol=1e-13)
                    np.testing.assert_allclose(
                        d.gross, base[case + "_gross"], rtol=0, atol=1e-13
                    )
                stats.append(dict(group=group, **s))
                days.append(d.assign(group=group, method=method, case=case))
                trades.append(fills.assign(group=group, method=method, case=case))
    return (
        pd.DataFrame(stats),
        pd.concat(days, ignore_index=True),
        pd.concat(trades, ignore_index=True),
    )
