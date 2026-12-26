"""Streaming cash ledger. Each observation is read only on its effective date."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from core import require, account
from portfolio import State, size
from balance import tighten


@dataclass(frozen=True)
class Costs:
    lag: int = 1
    bps: float = 10.0
    loan: float = 0.02
    ticket: float = 0.0

    def charge(self, legs):
        return abs(legs).sum() * self.bps / 10000 + 2 * self.ticket


CASES = {
    "normal": Costs(),
    "double": Costs(1, 20, 0.04),
    "late": Costs(2),
    "joint": Costs(2, 20, 0.04),
    "friction": Costs(1, 25, 0.10, 1),
}


def exposure(legs, beta):
    return np.array([abs(legs).sum(), legs.sum(), legs @ beta])


def stream(
    q, dates, p, case="normal", holding=1, all_pairs=False, prefer_balance=False
):
    costs = CASES[case]
    require(
        holding in [1, 4] and dates.is_monotonic_increasing and dates.is_unique,
        "Bad calendar",
    )
    use = q[q.eligible] if all_pairs else q[q.eligible & q.full.gt(0)]
    ordered = use.sort_values(
        ["signal", "eid"] if all_pairs else ["signal", "full", "eid"],
        ascending=[True, True] if all_pairs else [True, False, True],
    )
    queue = {}
    for ix, row in zip(
        dates.get_indexer(ordered.signal), ordered.itertuples(), strict=True
    ):
        require(
            ix >= 0 and ix + holding + costs.lag < len(dates), "Signal outside window"
        )
        queue.setdefault(ix, []).append(row)
    live = {}
    waiting = {}
    decisions = []
    cash = 100000.0
    tape = np.zeros((len(dates), 6))
    for i, date in enumerate(dates):
        for k, (r, beta, legs, open_day, info) in list(live.items()):
            mark = p[k, i - open_day + costs.lag]
            ok = (
                np.isfinite(mark[:2])
                & (mark[:2] > -1)
                & (mark[2:] > 0)
                & np.isfinite(mark[2:])
            )
            ret = np.where(ok, mark[:2], [-0.30, 0.30])
            borrow = -legs[1] * costs.loan / 252
            cash -= borrow
            info["borrow"] += borrow
            info["common"] += legs.sum() * ret.mean()
            info["pnl"] += legs @ ret
            legs *= 1 + ret
            if i >= open_day + holding or not ok.all():
                fee = costs.charge(legs)
                cash += legs.sum() - fee
                info["fee"] += fee
                info.update(
                    status="filled" if ok.all() else "gap",
                    end=date,
                    spread=info["pnl"] - info["common"],
                    net=info["pnl"] - info["fee"] - info["borrow"],
                    turnover=info["opening"] + abs(legs).sum(),
                )
                del live[k]
        for k, (r, beta, planned, due, info) in list(waiting.items()):
            if i != due:
                continue
            del waiting[k]
            mark = p[k, costs.lag]
            info["fill_date"] = date
            if not (
                np.isfinite(mark).all()
                and (mark[2:] > 0).all()
                and (mark[:2] > -1).all()
            ):
                info.update(
                    status="canceled",
                    end=date,
                    opening=0.0,
                    net=0.0,
                    fee=0.0,
                    borrow=0.0,
                    pnl=0.0,
                    spread=0.0,
                    common=0.0,
                    discontinuity=False,
                    turnover=0.0,
                )
                continue
            legs = np.array([info["qty_long"], -info["qty_short"]]) * mark[2:]
            fee = costs.charge(legs)
            cash -= legs.sum() + fee
            expected = planned * np.prod(1 + p[k, 1 : costs.lag + 1, :2], axis=0)
            basis = (
                not np.isfinite(expected).all()
                or (abs(expected) < 1.0e-12).any()
                or (abs(legs / expected - 1) > 0.10).any()
            )
            info.update(
                opening=abs(legs).sum(),
                fee=fee,
                pnl=0.0,
                borrow=0.0,
                common=0.0,
                discontinuity=bool(basis),
            )
            live[k] = (r, beta, legs, i, info)
        held = np.zeros(3)
        planned = np.zeros(3)
        absolute = np.zeros(2)
        names = set()
        for book, total in ((live, held), (waiting, planned)):
            for r, beta, legs, _, _ in book.values():
                e = exposure(legs, beta)
                total += e
                absolute += abs(e[1:])
                names.update([r.id_a, r.id_b])
        nav = cash + held[1]
        require(nav > 0, "Account exhausted")
        for r in queue.get(i, []):
            state = State(nav, *(held + planned), len(live) + len(waiting))
            beta = np.array([r.beta_long, r.beta_short])
            price = np.array([r.price_long, r.price_short])
            qty, status = size(
                state, price, beta, r.risk, reserve=0.5, absolute=absolute
            )
            if r.id_a in names or r.id_b in names:
                qty, status = (0, 0), "shared_name"
            improved = tighten(qty, price, beta, absolute, state)
            can_improve = improved != qty
            if prefer_balance:
                qty = improved
            info = dict(
                eid=r.eid,
                can_improve=can_improve,
                index=r.Index,
                review=date,
                price_long=price[0],
                price_short=price[1],
                qty_long=qty[0],
                qty_short=qty[1],
                equity=nav,
                status=status,
            )
            decisions.append(info)
            if qty[0]:
                legs = price * [qty[0], -qty[1]]
                exp = exposure(legs, beta)
                waiting[r.Index] = (r, beta, legs, i + costs.lag, info)
                names.update([r.id_a, r.id_b])
                planned += exp
                absolute += abs(exp[1:])
                require(
                    (
                        (absolute + abs((held + planned)[1:])) / 2
                        <= nav * np.array([0.005, 0.01]) + 1e-7
                    ).all(),
                    "Budget breached",
                )
        tape[i] = [nav, *(held / nav), planned[0] / nav, len(live) + len(waiting)]
    require(not live and not waiting and tape[:, -1].max() <= 10, "Unsettled trades")
    columns = [
        "eid",
        "index",
        "review",
        "price_long",
        "price_short",
        "qty_long",
        "can_improve",
        "qty_short",
        "equity",
        "status",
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
        "turnover",
    ]
    ledger = pd.DataFrame(decisions, columns=columns)
    d = pd.DataFrame(tape, columns=["nav", "gross", "net", "beta", "pending", "slots"])
    d["date"] = dates
    d["ret"] = d.nav / np.r_[100000.0, d.nav.to_numpy()[:-1]] - 1
    np.testing.assert_allclose(ledger.net.sum(), cash - 100000, atol=1.0e-7)
    return d, ledger


def compare(q, dates, p, d, ledger, case, holding, all_pairs):
    legacy, ref = account(
        q,
        dates,
        p,
        "all" if all_pairs else "full",
        case,
        holding=holding,
        reserve=0.5,
        guard=True,
    )
    cols = ["nav", "gross", "net", "beta", "pending", "slots", "ret"]
    np.testing.assert_allclose(d[cols], legacy[cols], atol=1e-7, rtol=0)
    for col in ["eid", "status", "qty_long", "qty_short"]:
        np.testing.assert_array_equal(ledger[col], ref[col])
    if len(ledger):
        for col in ["opening", "net", "fee", "borrow", "common", "equity"]:
            np.testing.assert_allclose(
                ledger[col].astype(float),
                ref[col].astype(float),
                atol=1e-7,
                rtol=0,
                equal_nan=True,
            )
