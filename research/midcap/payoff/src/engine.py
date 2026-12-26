"""Fixed-unit two-stock fills with separate entry and exit delays.

Only this module converts future paths to valuations. The decision calendar does
not depend on them. Every array is indexed by signal then by following session.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Book:
    name: str
    days: pd.DatetimeIndex
    signals: pd.DataFrame
    paths: np.ndarray
    triggers: pd.Series
    timed: bool = False

    def __post_init__(self):
        ix = self.days
        s = self.signals
        assert ix.is_monotonic_increasing and ix.is_unique
        assert s.signal.is_monotonic_increasing and s.index.equals(pd.RangeIndex(len(s)))
        self.at = ix.get_indexer(s.signal)
        assert (self.at >= 0).all() and (self.at + 22 < len(ix)).all()
        assert (ix[self.at + 22] == s.mature).all()
        assert (s.signal.dt.to_period("Q") == s.mature.dt.to_period("Q")).all()
        self.quarters = pd.DatetimeIndex(ix[~ix.to_period("Q").duplicated()])
        assert self.quarters.equals(self.triggers.index)
        assert self.paths.shape == (len(s), 22, 4)
        self.active = (s.signal > s.quarter.map(self.triggers)).to_numpy()
        if "direct_approval" in s:
            assert self.triggers.isna().all() and s.direct_approval.dtype == bool
            self.active = s.direct_approval.to_numpy().copy()
        assert s.gap.ne(0).all() and s.deadline.isin([4] if self.timed else [5, 10, 20]).all()

    def restrict(self, name, first, last):
        days = self.days[self.days.year.astype(int) >= first]
        days = days[days.year <= last]
        use = self.signals.signal.dt.year.between(first, last)
        return Book(
            name,
            days,
            self.signals[use].reset_index(drop=True),
            self.paths[use],
            self.triggers[self.triggers.index.year.astype(int) >= first].loc[: str(last)],
            self.timed,
        )


@dataclass(frozen=True)
class Option:
    entry: int = 1
    exit: int = 1
    fee: float = 10.0
    borrow: float = 2.0
    cancel: bool = False


OPTIONS = {
    "standard": Option(),
    "gross": Option(fee=0, borrow=0),
    "double": Option(fee=20, borrow=4),
    "entry": Option(entry=2),
    "exit": Option(exit=2),
    "late": Option(2, 2),
    "joint": Option(2, 2, 20, 4),
    "cancel": Option(2, 2, cancel=True),
    "cancel_joint": Option(2, 2, 20, 4, True),
}


class Fills:
    def __init__(self, book, entry=1, exit=1):
        assert entry in (1, 2) and exit in (1, 2)
        self.book = book
        self.entry = entry
        self.exit = exit
        f = book.signals
        r = book.paths[:, :, :2]
        px = book.paths[:, :, 2:]
        n = len(f)
        k = np.arange(n)
        u = np.arange(1, 23)[None, :]
        ok = np.isfinite(r) & (r > -1) & np.isfinite(px) & (px != 0)
        both = ok.all(axis=2)
        unavailable = np.where(~both, u, 23).min(axis=1)
        self.filled = unavailable > entry
        move = np.cumsum(np.log1p(np.where(ok, r, 0.0)), axis=1)
        distance = abs(f.gap.to_numpy())[:, None]
        left = 1 - (move[:, :, 0] - move[:, :, 1]) / distance
        # A cancellation at t+1 may only see the first closing prices.
        self.stale = np.where(
            ~both[:, 0],
            "no_quote",
            np.where(left[:, 0] <= 0.5, "target", np.where(left[:, 0] >= 1.5, "stop", "open")),
        )
        hit = (left <= 0.5) | (left >= 1.5)
        if book.timed:
            assert entry == exit
            hit.fill(False)
        first = np.where(hit & (u >= entry), u, 23).min(axis=1)
        limit = f.deadline.to_numpy()
        stop = np.minimum(limit, first)
        intended = stop + exit
        self.end = np.where(self.filled, np.minimum(intended, unavailable), entry)
        self.reason = np.select(
            [~self.filled, unavailable <= intended, first > limit, left[k, stop - 1] <= 0.5],
            ["no_fill", "gap", "timeout", "target"],
            default="stop",
        )
        self.trigger_day = stop
        rel = np.cumprod(np.where((u > entry)[:, :, None] & ok, 1 + r, 1.0), axis=1)
        shock = (u == unavailable[:, None]) & (u > entry)
        rel[:, :, 0] *= np.where(shock & ~ok[:, :, 0], 0.70, 1.0)
        rel[:, :, 1] *= np.where(shock & ~ok[:, :, 1], 1.30, 1.0)
        live = self.filled[:, None] & (u >= entry) & (u <= self.end[:, None])
        gross = (rel[:, :, 0] - rel[:, :, 1]) / 2
        self.gross = np.diff(gross, axis=1, prepend=0.0) * live
        value = rel.mean(axis=2)
        self.fees = ((u == entry).astype(float) + value * (u == self.end[:, None])) * live * 0.0001
        self.carry = np.roll(rel[:, :, 1], 1, axis=1) * 0.5 * (u > entry) * live / 25200
        self.exposure = value * (live & (u < self.end[:, None]))
        self.midpoint = ((px < 0).any(axis=2) & live).any(axis=1)
        self.in_dates = book.at + entry
        self.out_dates = book.at + self.end
        assert (self.end <= 22).all()
        np.testing.assert_allclose(
            self.gross.sum(axis=1), gross[k, self.end - 1] * self.filled, atol=1.0e-12
        )

    def schedule(self, fee=10.0, borrow=2.0, cancel=False, allow=None, fast=False):
        f = self.book
        enabled = f.active if allow is None else np.asarray(allow, bool)
        assert enabled.shape == (len(f.signals),) and (not cancel or self.entry == 2)
        canceled = enabled & np.isin(self.stale, ["target", "stop"]) & cancel
        take = enabled & ~canceled & self.filled
        delta = self.gross - fee * self.fees - borrow * self.carry
        count = len(f.days)
        change = np.zeros(count)
        exposure = np.zeros(count)
        opened = np.zeros(count, int)
        amount = np.zeros(len(take))
        # Rolling equity includes the day's marks and charges on earlier orders.
        equity = 1.0
        last = 0
        for j in np.flatnonzero(take):
            d = self.in_dates[j]
            if d > last:
                equity += change[last + 1 : d + 1].sum()
                last = d
            size = min(0.05 * equity, equity - exposure[d])
            if size < 1.0e-10 or opened[d] >= 20:
                continue
            amount[j] = size
            end = self.out_dates[j]
            z = slice(f.at[j] + 1, f.at[j] + 23)
            change[z] += size * delta[j]
            equity += size * delta[j, self.entry - 1]
            exposure[z] += size * self.exposure[j]
            opened[d:end] += 1
        if fast:
            return change.sum()
        balance = 1 + np.cumsum(change)
        ret = change / np.r_[1.0, balance[:-1]]
        assert balance.min() > 0 and opened.max() <= 20 and exposure[-1] == 0
        gross = exposure / balance
        ok = amount > 0
        net = delta.sum(axis=1)
        np.testing.assert_allclose(net @ amount, change.sum(), atol=1.0e-12)
        np.testing.assert_allclose((1 + ret).cumprod(), balance, atol=1.0e-12)
        v = np.r_[1.0, balance]
        summary = dict(
            signals=len(take),
            eligible=int(enabled.sum()),
            cancel_target=int((canceled & (self.stale == "target")).sum()),
            cancel_stop=int((canceled & (self.stale == "stop")).sum()),
            missing_entry=int((enabled & ~canceled & ~self.filled).sum()),
            capacity_skip=int((take & ~ok).sum()),
            trades=int(ok.sum()),
            wins=int(((net > 0) & ok).sum()),
            missing_exit=int(((self.reason == "gap") & ok).sum()),
            midpoint=int((self.midpoint & ok).sum()),
            gross_profit=self.gross.sum(axis=1) @ amount,
            fees=fee * self.fees.sum(axis=1) @ amount,
            borrow=borrow * self.carry.sum(axis=1) @ amount,
            total=balance[-1] - 1,
            mean_exposure=gross.mean(),
            peak_exposure=gross.max(),
            initiated=amount.sum(),
            relative_net=change.sum() / amount.sum() if ok.any() else np.nan,
            drawdown=(v / np.maximum.accumulate(v)).min() - 1,
            invested_closes=int((gross > 0).sum()),
            annual=252 * ret.mean(),
            annual_sd=ret.std(ddof=1) * np.sqrt(252),
            active_quarters=int(f.signals.loc[ok, "quarter"].nunique()),
        )
        assert (
            abs(summary["gross_profit"] - summary["fees"] - summary["borrow"] - summary["total"])
            < 1.0e-10
        )
        assert (
            sum(
                summary[k]
                for k in [
                    "trades",
                    "cancel_target",
                    "cancel_stop",
                    "missing_entry",
                    "capacity_skip",
                ]
            )
            == summary["eligible"]
        )
        return Account(summary, amount, net, ret, gross, change, canceled, fee, borrow, self)


@dataclass
class Account:
    stats: dict
    sizes: np.ndarray
    net: np.ndarray
    daily: np.ndarray
    gross: np.ndarray
    change: np.ndarray
    cancelled: np.ndarray
    fee: float
    borrow: float
    fills: Fills

    def orders(self):
        m = self.fills
        f = m.book
        t = f.signals[["eid", "quarter", "signal", "rank", "id_a", "id_b", "deadline"]].copy()
        t["activation"] = t.quarter.map(f.triggers)
        t["long"] = np.where(f.signals.gap < 0, t.id_a, t.id_b)
        t["short"] = np.where(f.signals.gap < 0, t.id_b, t.id_a)
        t["first_close"] = m.stale
        t["entry"] = f.days[m.in_dates]
        t["exit"] = f.days[m.out_dates]
        t["reason"] = m.reason
        t["days"] = m.end - m.entry
        t["size"] = self.sizes * 10000
        t["gross_pnl"] = m.gross.sum(axis=1) * t["size"]
        t["fees"] = self.fee * m.fees.sum(axis=1) * t["size"]
        t["borrow"] = self.borrow * m.carry.sum(axis=1) * t["size"]
        t["net"] = self.net * t["size"]
        return t.loc[self.sizes > 0].copy()
