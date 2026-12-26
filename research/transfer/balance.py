"""Optional secondary objective for otherwise tied integer orders."""

import numpy as np
from core import require


def tighten(qty, price, beta, absolute, state):
    """Hold gross exactly fixed. Among feasible lots, minimize dollar mismatch."""
    if qty[0] == 0:
        return qty
    price = np.asarray(price, float)
    # Prices in the archive are binary32. Gross and the following binary64
    # arithmetic are exact for the ordinary integer lot sizes in this study.
    gross = np.dot(qty, price)
    mismatch = abs(qty[0] * price[0] - qty[1] * price[1])
    if mismatch == 0:
        return qty
    step = np.arange(
        int(np.floor(0.495 * gross / price[0])),
        int(np.ceil(0.505 * gross / price[0])) + 1,
    )
    long = step * price[0]
    num = np.rint((gross - long) / price[1]).astype(int)
    short = num * price[1]
    net = long - short
    candidate = (long + short == gross) & (step > 0) & (num > 0) & (abs(net) < mismatch)
    if not candidate.any():
        return qty
    difference = long * beta[0] - short * beta[1]
    for proposed, current, summed, cap in [
        (net, state.net, absolute[0], 0.005),
        (difference, state.beta, absolute[1], 0.01),
    ]:
        candidate &= (
            abs(proposed + current * 0.5) + summed * 0.5 <= cap * state.equity + 1e-8
        )
    if not candidate.any():
        return qty
    chosen = np.argmin(np.where(candidate, abs(net), np.inf))
    require(abs(net[chosen]) < mismatch, "No improvement")
    return int(step[chosen]), int(num[chosen])
