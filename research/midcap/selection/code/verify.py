"""Independent transaction and daily-account reconstruction from the two legs."""

import math

import numpy as np
import pandas as pd
from accounts import cohort, open_data
from bands import IN, OUT


def valid(ret, px):
    return math.isfinite(ret) and ret > -1 and math.isfinite(px) and px != 0


def ledger_check():
    events, calendar, paths = open_data()
    prices = events.set_index("eid").gap.abs().to_dict()
    accounts = pd.read_csv(
        OUT / "daily.csv.gz", parse_dates=["date"], float_precision="round_trip"
    )
    perf = pd.read_csv(OUT / "performance.csv").set_index(["group", "kind", "rule"])
    orders = pd.read_csv(
        OUT / "orders.csv.gz",
        dtype={"id_a": str, "id_b": str, "long": str, "short": str},
        parse_dates=["signal", "entry", "exit"],
        float_precision="round_trip",
    )
    rows = []
    for (group, kind), t in orders.groupby(["group", "kind"]):
        f, ix = cohort(events, calendar, group, kind)
        r = accounts[(accounts.group == group) & (accounts.kind == kind)]
        assert pd.DatetimeIndex(r.date).equals(ix)
        dates = dict(zip(ix, range(len(ix))))
        for rule, g in t.groupby("rule"):
            lag = 2 if rule == "late" else 1
            fee, borrow = {"gross": (0.0, 0.0), "double": (0.002, 0.04)}.get(rule, (0.001, 0.02))
            shock = {"gap0": 0.0, "gap100": 1.0}.get(rule, 0.30)
            cash = np.zeros(len(ix))
            gross = np.zeros(len(ix))
            concurrent = np.zeros(len(ix))
            worst = 0.0
            allowed = (
                f.chosen
                if rule not in ("all", "old")
                else (f.accept if rule == "old" else np.ones(len(f), bool))
            )
            eligible = f.loc[allowed]
            a = perf.loc[group, kind, rule]
            assert len(eligible) == a.approved
            expected = 0
            unpriced = 0
            limited = 0
            sequence = list(g.itertuples())
            for s in eligible.itertuples():
                day = dates[s.signal]
                entry = day + lag
                path = paths[s.eid]
                if any(not valid(v[0], v[2]) or not valid(v[1], v[3]) for v in path[:lag]):
                    unpriced += 1
                    continue
                balance = 1 + cash[: entry + 1].sum()
                size = min(0.05 * balance, balance - gross[entry])
                if size < 1e-10 or concurrent[entry] >= 20:
                    limited += 1
                    continue
                trow = sequence[expected]
                assert (
                    trow.eid == s.eid
                    and dates[trow.entry] == entry
                    and trow.deadline == s.deadline
                )
                assert trow.long == (s.id_a if s.gap < 0 else s.id_b) and trow.short == (
                    s.id_b if s.gap < 0 else s.id_a
                )
                assert (
                    abs(trow.notional - size) < 1.0e-10
                    and abs(trow.account_before_order - balance) < 1.0e-10
                )
                expected += 1
                charge = size * fee
                carry = 0.0
                cash[entry] -= charge
                dist = ref = prices[s.eid]
                close = 100
                left = right = size / 2
                for step, (rl, rs, pl, ps) in enumerate(path, 1):
                    pos = day + step
                    vl, vs = valid(rl, pl), valid(rs, ps)
                    if vl and vs:
                        dist += math.log1p(rs) - math.log1p(rl)
                    if step < lag:
                        continue
                    if step > lag:
                        c = borrow * right / 252
                        carry += c
                        dl = left * (rl if vl else -shock)
                        ds = right * (rs if vs else shock)
                        left += dl
                        right += ds
                        cash[pos] += dl - ds - c
                    if not (vl and vs):
                        close = step
                        why = "gap"
                    elif close == 100:
                        if dist <= ref / 2:
                            close = step + lag
                            why = "target"
                        elif dist >= 1.5 * ref:
                            close = step + lag
                            why = "stop"
                        elif step >= s.deadline:
                            close = step + lag
                            why = "timeout"
                    if step == close:
                        assert dates[trow.exit] == pos and trow.reason == why
                        cash[pos] -= (left + right) * fee
                        charge += (left + right) * fee
                        worst = max(
                            worst,
                            abs(charge - trow.fees_dollars),
                            abs(carry - trow.borrow_dollars),
                            abs(left - right - charge - carry - trow.net_dollars),
                        )
                        break
                    gross[pos] += left + right
                    concurrent[pos] += 1
                else:
                    raise AssertionError("Trade not closed")
            assert (
                expected == len(g) == a.trades
                and limited == a.denied_cap
                and unpriced == a.unfilled
            )
            actual = np.cumprod(1 + r[rule].to_numpy())
            err = max(abs(1 + np.cumsum(cash) - actual))
            assert err < 1.0e-10 and worst < 1.0e-10 and abs(actual[-1] - 1 - a.total) < 1e-10
            assert concurrent.max() == a.max_open <= 20 and gross[-1] == 0
            rows.append(
                dict(
                    group=group,
                    kind=kind,
                    rule=rule,
                    checked=expected,
                    unpriced=unpriced,
                    limited=limited,
                    max_trade_error=worst,
                    max_balance_error=err,
                )
            )
    check = pd.DataFrame(rows)
    assert len(check) == 90 and check.checked.sum() == len(orders)
    print(
        "Independently reconciled",
        check.checked.sum(),
        "ledger rows across",
        len(check),
        "accounts.",
    )
    print("Maximum daily account error", check.max_balance_error.max())
    check.to_csv(OUT / "reconciliation.csv", index=False)


def time_check():
    events = pd.read_csv(
        IN / "events.csv.gz",
        parse_dates=["quarter", "signal", "mature"],
        dtype={"id_a": str, "id_b": str},
    )
    cal = pd.read_csv(IN / "calendar.csv.gz", parse_dates=["date"])
    for name, u in events.groupby("book"):
        ix = pd.DatetimeIndex(cal[cal.book == name].date)
        assert ix.is_unique and ix.is_monotonic_increasing
        loc = ix.get_indexer(u.signal)
        assert np.all(loc >= 0) and (ix[loc + 22] == u.mature).all()
        assert (u.quarter.dt.to_period("Q") == u.mature.dt.to_period("Q")).all()
        signal = u.assign(location=loc).sort_values("location")
        elapsed = signal.groupby(["quarter", "id_a", "id_b", "kind"]).location.diff().dropna()
        assert (elapsed >= 22).all()
    primary = events[events.primary]
    for _, t in primary.groupby(["book", "quarter"]):
        v = t[["id_a", "id_b"]].drop_duplicates()
        assert len(v) <= 80 and len(set(v.id_a) | set(v.id_b)) == 2 * len(v)
    t = pd.read_csv(OUT / "training.csv")
    assert (t.last_mature < t.before).all() and (t.before <= t.first_test).all()
    assert (t.last_mature < "2025-01-01").all()
    print(
        "Verified dates and pair disjointness for",
        len(primary),
        "primary events plus",
        len(events) - len(primary),
        "extra training events.",
    )


if __name__ == "__main__":
    time_check()
    ledger_check()
