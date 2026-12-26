"""Deterministic order simulation and accounting under finite buying power."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from source import require
from forecast import SCENARIOS, valid

CAPITAL = 100000.0
POLICIES = ("all", "simple", "full", "uncapped", "selected")
BOOKS = ("combined", "rank", "cross", "upper", "lower", "fund", "recent")


def eligible(t, policy):
    require(policy in POLICIES, "Unknown policy")
    if policy == "all":
        return t.eligible
    if policy == "simple":
        return t.eligible & (t.simple > 0)
    keep = t.eligible & (t.full > 0)
    return keep if policy == "full" else keep & ~t.break_flag & ~t.stress


def candidates(t, policy):
    t = t[eligible(t, policy)].copy()
    t["priority"] = (
        0.0 if policy == "all" else t["simple" if policy == "simple" else "full"]
    )
    return t.sort_values(["review", "priority", "eid"], ascending=[True, False, True])


@dataclass(frozen=True)
class State:
    equity: float
    gross: float
    net: float
    beta: float
    count: int


def limit(interval, a, b, cap):
    """Intersect integer range with |a+b*n| <= cap."""
    lo, hi = interval
    if b == 0:
        return np.where(abs(a) <= cap, lo, hi + 1), hi
    left, right = (-cap - a) / b, (cap - a) / b
    low, high = np.minimum(left, right), np.maximum(left, right)
    return np.maximum(lo, np.ceil(low - 1e-10)), np.minimum(hi, np.floor(high + 1e-10))


def envelope(total, absolute, cap):
    """Range of possible prior exposure over every subset of intact pairs.
    Midpoint is half the signed sum. Radius is half the absolute sum.
    """
    require(
        np.isfinite([total, absolute, cap]).all()
        and absolute + 1e-7 >= abs(total)
        and cap >= 0,
        "Invalid exposure envelope",
    )
    center = total * 0.5
    remaining = cap - absolute * 0.5
    return center, remaining


def size(state, price, betas, risk, capped=True, reserve=0.0, absolute=None):
    """Maximize whole-share gross within pre-trade constraints using one-dimensional search."""
    nav = state.equity
    require(0 <= reserve < 1, "Invalid margin")
    risk_nav = nav * (1 - reserve)
    require(
        nav > 0
        and np.isfinite([*price, *betas, risk]).all()
        and min(price) > 0
        and risk >= 0,
        "Invalid sizing input",
    )
    budget = min(0.05 * nav, 0.5 * nav - state.gross, 0.001 * nav / max(risk, 1e-10))
    if budget <= 0 or state.count >= 10:
        return (0, 0), "capacity"
    # Enumerate the more expensive leg. Solve the exact interval for its counterpart.
    j = int(price[1] > price[0])
    k = 1 - j
    n = np.arange(1, int(np.floor(0.505 * budget / price[j])) + 1)
    amount = price[j] * n
    low = np.maximum(1, np.ceil(amount * (0.99 / 1.01) / price[k] - 1.0e-10))
    high = np.floor(
        np.minimum(budget - amount, amount * (1.01 / 0.99)) / price[k] + 1.0e-10
    )
    if not (high >= low).any():
        return (0, 0), "rounding"
    if capped:
        net, net_cap = state.net, 0.01 * risk_nav
        beta, beta_cap = state.beta, 0.02 * risk_nav
        if absolute is not None:
            net, net_cap = envelope(net, absolute[0], net_cap)
            beta, beta_cap = envelope(beta, absolute[1], beta_cap)
            if abs(net) > net_cap + 1e-9 or abs(beta) > beta_cap + 1e-9:
                return (0, 0), "existing_risk"
        sign = 1 - 2 * j
        low, high = limit((low, high), net + sign * amount, -sign * price[k], net_cap)
        if not np.any(high >= low):
            return (0, 0), "net_limit"
        low, high = limit(
            (low, high),
            beta + sign * amount * betas[j],
            -sign * price[k] * betas[k],
            beta_cap,
        )
        if not np.any(high >= low):
            return (0, 0), "beta_limit"
    dollars = np.where(high >= low, amount + price[k] * high, -np.inf)
    i = np.argmax(dollars)
    q = [0, 0]
    q[j], q[k] = int(n[i]), int(high[i])
    return tuple(q), "accepted"


def exposures(pos, betas):
    long, short = pos
    return np.array([long + short, long - short, long * betas[0] - short * betas[1]])


def execute(path, qty, betas, case, adverse=0.30, holding=4):
    """One scheduled round trip. Rows start at review. Columns are P&L, fee,
    borrow, common P&L, live gross/net/beta, reserved gross/net/beta and slots."""
    lag, fee, rate = SCENARIOS[case]
    require(path.shape == (7, 4) and valid(path[0]), "Invalid review")
    require(1 <= holding <= 4 and 0 <= adverse <= 1, "Invalid scenario")
    a = np.zeros((lag + holding + 1, 11))
    reserve = path[0, 2:] * qty
    a[:lag, 7:10] = exposures(reserve, betas)
    a[:lag, 10] = 1
    if not valid(path[lag]):
        return a, "canceled", lag, 0.0, False
    pos = path[lag, 2:] * qty
    entry = pos.sum()
    # Splits, dividends or other price basis changes can invalidate pre-sized lots.
    implied = path[0, 2:] * (1 + path[1 : lag + 1, :2]).prod(0)
    flag = bool(
        not np.isfinite(implied).all()
        or (implied <= 0).any()
        or (abs(path[lag, 2:] / implied - 1) > 0.10).any()
    )
    a[lag, 1] = fee * entry
    a[lag, 4:7] = exposures(pos, betas)
    a[lag, 10] = 1
    for day in range(lag + 1, lag + holding + 1):
        row = path[day]
        ok = (
            np.isfinite(row[:2]) & (row[:2] > -1) & np.isfinite(row[2:]) & (row[2:] > 0)
        )
        r = np.where(ok, row[:2], [-adverse, adverse])
        a[day, 0] = pos[0] * r[0] - pos[1] * r[1]
        a[day, 2] = rate * pos[1] / 252
        a[day, 3] = (pos[0] - pos[1]) * r.mean()
        pos = pos * (1 + r)
        if not ok.all() or day == lag + holding:
            a[day, 1] = fee * pos.sum()
            return a, "filled" if ok.all() else "gap", day, entry, flag
        a[day, 4:7] = exposures(pos, betas)
        a[day, 10] = 1
    raise RuntimeError("Exit missing")


def select_book(t, calendars, group):
    d = calendars.get(group, calendars["rank"])
    d = d[d.year >= 2005]
    q = (
        t[t.book.isin(["upper", "lower"])]
        if group == "combined"
        else t[t.book == group]
    )
    require(
        len(q) > 0 and d.is_unique and d.is_monotonic_increasing,
        "Empty or unsorted calendar",
    )
    return q, d


def account(
    q, dates, p, policy, case, adverse=0.30, holding=4, reserve=0.0, guard=False
):
    chosen = candidates(q, policy)
    start = dates.get_indexer(chosen.review)
    require((start >= 0).all(), "Unknown review day")
    cash = np.zeros((len(dates), 11))
    reserved = {}
    absolute = np.zeros((len(dates), 2))
    require(not guard or policy != "uncapped", "Guard requires risk limits")
    rows = []
    equity = CAPITAL
    last = 0
    for at, row in zip(start, chosen.itertuples(), strict=True):
        # Future bookings are unreadable here. Only the prefix through review is used.
        pnl, fees, carry = cash[last : at + 1, :3].sum(0)
        equity += pnl - fees - carry
        last = at + 1
        u = cash[at]
        state = State(equity, *(u[4:7] + u[7:10]), int(u[10]))
        betas = (row.beta_long, row.beta_short)
        price = (row.price_long, row.price_short)
        ids = (row.id_a, row.id_b)
        qty, reason = size(
            state,
            price,
            betas,
            row.risk,
            policy != "uncapped",
            reserve,
            absolute[at] if guard else None,
        )
        if any(reserved.get(key, -1) > at for key in ids):
            qty, reason = (0, 0), "shared_name"
        info = dict(
            eid=row.eid,
            review=row.review,
            price_long=price[0],
            price_short=price[1],
            qty_long=qty[0],
            qty_short=qty[1],
            equity=equity,
            score=row.priority,
            status=reason,
            index=row.Index,
        )
        if not qty[0]:
            rows.append(info)
            continue
        require(
            at + SCENARIOS[case][0] + holding < len(dates), "Calendar ends before exit"
        )
        post = np.array([state.gross, state.net, state.beta]) + exposures(
            np.multiply(price, qty), betas
        )
        require(
            post[0] <= 0.5 * equity + 1e-7
            and (
                policy == "uncapped"
                or (
                    abs(post[1]) <= 0.01 * equity * (1 - reserve) + 1e-7
                    and abs(post[2]) <= 0.02 * equity * (1 - reserve) + 1e-7
                )
            ),
            "Hard limit exceeded",
        )
        if guard:
            # Worst signed exposure if previously booked pairs exit or fail to fill.
            new = exposures(np.multiply(price, qty), betas)[1:]
            prior = np.array([state.net, state.beta])
            high = (absolute[at] + prior) / 2 + np.maximum(0, new)
            low = (prior - absolute[at]) / 2 + np.minimum(0, new)
            require(
                (
                    np.maximum(high, -low)
                    <= np.array([0.01, 0.02]) * equity * (1 - reserve) + 1e-7
                ).all(),
                "Exposure envelope exceeded",
            )
        a, status, end, opened, flag = execute(
            p[row.Index], qty, betas, case, adverse, holding
        )
        for key in ids:
            reserved[key] = at + end
        cash[at : at + len(a)] += a
        if guard:
            absolute[at : at + len(a)] += abs(a[:, 5:7] + a[:, 8:10])
        gross, fee, loan, common = a[:, :4].sum(0)
        info.update(
            status=status,
            fill_date=dates[at + SCENARIOS[case][0]],
            end=dates[at + end],
            opening=opened,
            fee=fee,
            borrow=loan,
            pnl=gross,
            common=common,
            spread=gross - common,
            net=gross - fee - loan,
            discontinuity=flag,
        )
        rows.append(info)
    ledger = pd.DataFrame(
        rows,
        columns=[
            "eid",
            "review",
            "price_long",
            "price_short",
            "qty_long",
            "qty_short",
            "equity",
            "score",
            "status",
            "index",
            "fill_date",
            "end",
            "opening",
            "fee",
            "borrow",
            "pnl",
            "common",
            "spread",
            "net",
            "discontinuity",
        ],
    )
    change = cash[:, 0] - cash[:, 1] - cash[:, 2]
    nav = CAPITAL + change.cumsum()
    daily = pd.DataFrame(
        dict(
            date=dates,
            ret=change / np.r_[CAPITAL, nav[:-1]],
            nav=nav,
            gross=cash[:, 4] / nav,
            net=cash[:, 5] / nav,
            beta=cash[:, 6] / nav,
            pending=cash[:, 7] / nav,
            slots=cash[:, 10].astype(int),
        )
    )
    require(
        nav.min() > 0 and daily.slots.max() <= 10 and daily.slots.iloc[-1] == 0,
        "Bad calendar",
    )
    np.testing.assert_allclose(nav[-1] - CAPITAL, ledger.net.sum(), atol=1e-7)
    return daily, ledger


def summary(d, orders):
    ok = orders[orders.status.isin(["filled", "gap"])]
    r = d.ret
    nav = np.r_[CAPITAL, d.nav]
    count = len(ok)
    return dict(
        candidates=len(orders),
        trades=count,
        declined=(orders.qty_long == 0).sum(),
        canceled=orders.status.eq("canceled").sum(),
        gaps=orders.status.eq("gap").sum(),
        basis_flags=ok.discontinuity.eq(True).sum(),
        wins=ok.net.gt(0).sum(),
        total=nav[-1] / CAPITAL - 1,
        annual_mean=r.mean() * 252,
        sharpe=r.mean() * np.sqrt(252) / r.std() if r.std() > 0 else np.nan,
        drawdown=(nav / np.maximum.accumulate(nav) - 1).min(),
        exposure=d.gross.mean(),
        peak=d.gross.max(),
        peak_net=abs(d.net).max(),
        peak_beta=abs(d.beta).max(),
        net_drift=(abs(d.net) > 0.01).sum(),
        beta_drift=(abs(d.beta) > 0.02).sum(),
        gross_drift=(d.gross > 0.5).sum(),
        spread=ok.spread.sum(),
        common=ok.common.sum(),
        fees=ok.fee.sum(),
        borrow=ok.borrow.sum(),
        profit=ok.net.sum(),
        active=(d.gross > 0).sum(),
        win_rate=ok.net.gt(0).mean() if count else np.nan,
    )
