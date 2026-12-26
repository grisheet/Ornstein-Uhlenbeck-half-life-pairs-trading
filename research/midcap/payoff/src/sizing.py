"""Execution sensitivity. Use only the marked account and prices known at commitment."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd

from policy import IN, OUT, GZIP
from accounts import books
from short import additional
from engine import Fills, OPTIONS

SPLIT = ("upper", "lower")


def quantity(target, signal, whole):
    # A zero in either leg invalidates both. A fractional dollar order commits
    # notional here and leaves the broker to assign shares at execution.
    if not whole:
        return np.repeat(target / 2, 2)
    shares = np.floor((target / 2) / signal)
    return shares if shares.min() >= 1 else np.zeros(2)


def account(book, quotes, case, mode, initial, extra=0):
    whole = mode == "whole"
    op = OPTIONS[case]
    f = book.signals
    if book.name in SPLIT:
        b = replace(book, timed=True, signals=f.assign(deadline=4))
    elif case == "joint":
        b = replace(book, signals=f.assign(deadline=f.late_deadline))
    else:
        b = book
    fills = Fills(b, op.entry, op.exit)
    baseline = fills.schedule(op.fee, op.borrow)
    # All 610 approved signals have complete live paths in both scenarios.
    # Abort on missing marks rather than silently change the decision set.
    assert baseline.stats["trades"] == b.active.sum()
    assert not any(
        baseline.stats[k] for k in ("missing_entry", "missing_exit", "capacity_skip", "midpoint")
    )
    days = len(b.days)
    changes, gross, pending = np.zeros((3, days))
    booked = np.zeros(days, dtype=int)
    orders = []
    for k in np.flatnonzero(b.active):
        row = f.iloc[k]
        ref = quotes.loc[row.eid]
        legs = (row.id_a, row.id_b) if row.gap < 0 else (row.id_b, row.id_a)
        assert (
            legs == (ref.long, ref.short) and row.signal == ref.signal and book.name == ref.group
        )
        current = b.at[k]
        price = np.array([ref.long_price, ref.short_price])
        assert np.isfinite(price).all() and price.min() > 0
        equity = initial + changes[: current + 1].sum()
        reserve = equity - gross[current] - pending[current]
        target = max(0, min(equity * 0.05, reserve)) if booked[current] < 20 else 0
        units = quantity(target, price, whole)
        record = dict(
            group=book.name,
            eid=row.eid,
            signal=row.signal,
            account_capital=initial,
            equity=equity,
            target=target,
            qty_long=units[0] if whole else np.nan,
            qty_short=units[1] if whole else np.nan,
        )
        orders.append(record)
        if units.min() == 0:
            record["status"] = "rounding" if target else "capacity"
            continue
        # No subsequent price or exit time is used to compute the requested order.
        i, j = fills.in_dates[k], fills.out_dates[k]
        pending[current:i] += target
        booked[current:j] += 1
        path = b.paths[k].astype(float)
        px = path[op.entry - 1, 2:]
        assert px.min() > 0
        entry = units * px if whole else units
        implied = price * (1 + path[: op.entry, :2]).prod(axis=0)
        deviation = abs(px / implied - 1).max()
        moves = path[op.entry : fills.end[k], :2]
        assert len(moves) == j - i and (moves > -1).all() and np.isfinite(moves).all()
        marks = np.vstack([entry, entry * (1 + moves).cumprod(axis=0)])
        gross[i:j] += marks[:-1].sum(axis=1)
        fee_in, fee_out = marks[[0, -1]].sum(axis=1) * op.fee / 10000
        carry = marks[:-1, 1] * op.borrow / 25200
        changes[i] -= fee_in + 2 * extra
        changes[i + 1 : j + 1] += np.diff(marks[:, 0] - marks[:, 1]) - carry
        changes[j] -= fee_out + 2 * extra
        ret = marks[-1] / entry - 1
        paired = entry.sum() * (ret[0] - ret[1]) / 2
        tilt = (entry[0] - entry[1]) * ret.sum() / 2
        gain = marks[-1, 0] - marks[-1, 1] - entry[0] + entry[1]
        assert abs(gain - paired - tilt) < 1e-8
        net = gain - fee_in - fee_out - carry.sum() - 4 * extra
        record.update(
            status="filled",
            entry=b.days[i],
            exit=b.days[j],
            reason=fills.reason[k],
            entry_long=entry[0],
            entry_short=entry[1],
            entry_fraction=entry.sum() / equity,
            mismatch=abs(entry[0] - entry[1]) / entry.sum(),
            price_difference=deviation,
            balanced=paired,
            tilt=tilt,
            gross=gain,
            variable=fee_in + fee_out,
            borrow=carry.sum(),
            commission=4 * extra,
            net=net,
        )
        if not whole:
            # Check the fixed-dollar P&L against the original engine on this exact notional.
            reference = (
                fills.gross[k] - op.fee * fills.fees[k] - op.borrow * fills.carry[k]
            ).sum() * target
            assert abs(net - reference) < 1e-8
    t = pd.DataFrame(orders)
    assert booked.max() <= 20 and booked[-1] == 0 and gross[-1] == pending[-1] == 0
    assert abs(t.net.sum() - changes.sum()) < 1e-7
    return dict(
        orders=t,
        cash=initial + changes.cumsum(),
        gross=gross,
        reference=initial * np.prod(1 + baseline.daily),
        initial=initial,
    )


def stats(states):
    orders = pd.concat([x["orders"] for x in states], ignore_index=True)
    equity = sum(x["cash"] for x in states)
    marked = sum(x["gross"] for x in states)
    capital = sum(x["initial"] for x in states)
    levels = np.r_[capital, equity]
    full = orders[orders.status == "filled"]
    assert len(full) > 0 and equity.min() > 0
    assert abs(orders.net.sum() - (equity[-1] - capital)) < 1e-7
    return dict(
        start=capital,
        approved=len(orders),
        trades=len(full),
        rounding=(orders.status == "rounding").sum(),
        capacity=(orders.status == "capacity").sum(),
        ending=equity[-1],
        total=equity[-1] / capital - 1,
        original=sum(x["reference"] for x in states) / capital - 1,
        drawdown=(levels / np.maximum.accumulate(levels)).min() - 1,
        mean_exposure=(marked / equity).mean(),
        peak_exposure=(marked / equity).max(),
        largest_open=full.entry_fraction.max(),
        mean_imbalance=full.mismatch.mean(),
        price_flags=(full.price_difference > 0.10).sum(),
        paired=full.balanced.sum(),
        tilt=full.tilt.sum(),
        fees=full.variable.sum(),
        borrow=full.borrow.sum(),
        commission=full.commission.sum(),
        net=full.net.sum(),
    )


def run():
    source = {b.name: b for b in books() if b.name in ("rank", "cross")}
    models = json.loads((OUT / "models.json").read_text())
    source.update({b.name: b for b in additional(models, source["rank"].days)})
    prices = pd.read_csv(
        IN / "signal_prices.csv",
        parse_dates=["signal"],
        dtype={"long": str, "short": str},
        float_precision="round_trip",
    ).set_index("eid")
    assert prices.index.is_unique and set(prices.index) == {
        i for b in source.values() for i in b.signals.loc[b.active, "eid"]
    }
    rows, orders = [], []
    for capital in (10000, 100000):
        for case, mode, extra in (
            ("standard", "dollars", 0),
            ("standard", "whole", 0),
            ("standard", "whole", 1),
            ("joint", "dollars", 0),
            ("joint", "whole", 0),
        ):
            args = dict(capital=capital, case=case, mode=mode, extra=extra)
            states = {}
            for group, b in source.items():
                initial = capital / 2 if group in SPLIT else capital
                state = account(b, prices, case, mode, initial, extra)
                orders.append(state["orders"].assign(**args))
                states[group] = state
                rows.append(dict(group=group, **args, **stats([state])))
            rows.append(dict(group="combined", **args, **stats([states[k] for k in SPLIT])))
    totals = pd.DataFrame(rows)
    t = pd.concat(orders, ignore_index=True)
    totals.to_csv(OUT / "sizing.csv", index=False)
    t.to_csv(OUT / "sizing_orders.csv.gz", index=False, compression=GZIP)
    print("Checked", len(t), "sizing decisions and", len(totals), "summaries")
    print(
        totals[totals.group.eq("combined")][
            ["capital", "case", "mode", "extra", "trades", "total", "commission", "price_flags"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
