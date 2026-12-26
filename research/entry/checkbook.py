"""Cross-check daily equity using a chronological cash account and signed legs."""

import numpy as np
from source import require


def reconcile(d, ledger, t, path, case, adverse=0.30, holding=4):
    lag = 2 if case in ("joint", "late") else 1
    cost = 0.002 if case in ("joint", "double") else 0.001
    cash = 100000.0
    waiting = {}
    live = {}
    trace = []
    inputs = iter(ledger.itertuples())
    order = next(inputs, None)
    for i, date in enumerate(d.date):
        for k, (row, due, legs, flow) in list(live.items()):
            mark = path[k, lag + holding - (due - i)]
            borrow = -legs[1] * cost * 20 / 252
            ok = (
                np.isfinite(mark[:2])
                & np.isfinite(mark[2:])
                & (mark[2:] > 0)
                & (mark[:2] > -1)
            )
            legs *= 1 + np.where(ok, mark[:2], [-adverse, adverse])
            flow -= borrow
            cash -= borrow
            if i == due or not ok.all():
                settlement = legs.sum() - abs(legs).sum() * cost
                cash += settlement
                require(
                    row.end == date and abs(flow + settlement - row.net) < 1e-7,
                    "Wrong exit cash flow",
                )
                del live[k]
            else:
                live[k] = (row, due, legs, flow)
        for k, (row, due) in list(waiting.items()):
            if i != due:
                continue
            del waiting[k]
            mark = path[k, lag]
            if not (
                np.isfinite(mark).all()
                and (mark[:2] > -1).all()
                and (mark[2:] > 0).all()
            ):
                require(row.status == "canceled", "Missing fill")
                continue
            legs = np.array([row.qty_long, -row.qty_short]) * mark[2:]
            debit = legs.sum() + abs(legs).sum() * cost
            cash -= debit
            live[k] = (row, i + holding, legs, -debit)
        net = sum(a.sum() for _, _, a, _ in live.values())
        nav = cash + net
        while order is not None and order.review == date:
            require(abs(nav - order.equity) < 1.0e-6, "Decision equity mismatch")
            if order.qty_long:
                require(
                    order.index not in live and order.index not in waiting,
                    "Order overlap",
                )
                waiting[order.index] = (order, i + lag)
            order = next(inputs, None)
        gross = sum(abs(a).sum() for _, _, a, _ in live.values())
        beta = sum(
            a[0] * t.at[k, "beta_long"] + a[1] * t.at[k, "beta_short"]
            for k, (_, _, a, _) in live.items()
        )
        held = sum(
            o.price_long * o.qty_long + o.price_short * o.qty_short
            for o, _ in waiting.values()
        )
        trace.append(
            (
                nav,
                gross / nav,
                net / nav,
                beta / nav,
                held / nav,
                len(waiting) + len(live),
            )
        )
    require(not live and not waiting and order is None, "Unsettled orders")
    np.testing.assert_allclose(
        trace, d[["nav", "gross", "net", "beta", "pending", "slots"]], atol=1e-7, rtol=0
    )
