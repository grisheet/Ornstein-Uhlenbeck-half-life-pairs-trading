"""Independent daily book in units of two total-return indices plus cash."""

import numpy as np
import pandas as pd
from audit import check


def slopes(r, method):
    # Information-form recursion, computed separately from models.update.
    if method == "equal":
        return np.ones(23)
    n = 252 if method == "ols" else 63
    y, x = r[:n].T
    slope = float(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
    if method == "ols":
        return np.full(23, np.clip(slope, 0.25, 2))
    variance = max(np.mean((y - x * slope) ** 2), 1e-12)
    precision = (x @ x) / variance
    trail = []
    for i, (y, x) in enumerate(r[n:], start=n + 1):
        prior = 1 / (1 / precision + 0.15**2 / 252)
        precision = prior + x * x / variance
        slope = (prior * slope + x * y / variance) / precision
        if i >= 252:
            trail.append(min(2.0, max(0.25, slope)))
    return np.asarray(trail) if method == "rolling" else np.full(23, trail[0])


def reconcile(t, hist, path, trades, daily):
    index = pd.Index(t.eid)
    for key, orders in trades.groupby(["group", "case", "method"], sort=False):
        group, case, method = key
        ref = daily[
            (daily.group == group) & (daily.case == case) & (daily.method == method)
        ]
        lag = 1 if case == "standard" else 2
        bps = 0.001 * lag
        opening = {}
        for o in orders.itertuples():
            k = index.get_loc(o.eid)
            series = path[k, :, :2]
            trail = slopes(np.vstack([hist[k].astype(float), series]), method)
            px = np.cumprod(1 + series, axis=0)[lag - 1 :]
            opening.setdefault(o.entry, []).append((o, px, trail, series[lag:]))
        cash = 10000.0
        live = {}
        trace = []
        for date in ref.date:
            gross = value = 0.0
            for eid, (o, px, trail, r, i, units, spread, flow) in list(live.items()):
                prev = px[i] * units
                spread += abs(prev).sum() * (r[i, 0] - r[i, 1]) * 0.5
                loan = -prev[1] * lag * 0.02 / 252
                i += 1
                mark = units * px[i]
                target = mark.copy()
                if o.exit == date:
                    target[:] = 0.0
                elif method == "rolling":
                    long = abs(mark).sum() / (1 + trail[i])
                    target = np.array([long, -long * trail[i]])
                order = target - mark
                payment = order.sum() + abs(order).sum() * bps + loan
                cash -= payment
                flow -= payment
                if o.exit == date:
                    del live[eid]
                    check(
                        abs(spread - (o.pnl - o.common)) < 1e-8
                        and abs(flow - o.net) < 1e-8,
                        "Attribution or cash mismatch",
                    )
                else:
                    live[eid] = (o, px, trail, r, i, target / px[i], spread, flow)
                    value += target.sum()
                    gross += abs(target).sum()
            for o, px, trail, r in opening.get(date, []):
                size = min(0.05 * (cash + value), cash + value - gross)
                check(abs(o.size - size) < 1.0e-8 and len(live) < 20, "Sizing mismatch")
                entry = np.array([1.0, -trail[0]]) * size / (1 + trail[0])
                cost = entry.sum() + size * bps
                cash -= cost
                value += entry.sum()
                gross += size
                live[o.eid] = (o, px, trail, r, 0, entry / px[0], 0.0, -cost)
            nav = cash + value
            trace.append((nav, gross / nav, value / nav, len(live)))
        check(not live, "Positions left open")
        np.testing.assert_allclose(
            trace, ref[["nav", "gross", "signed", "positions"]], atol=1.0e-8, rtol=0
        )
