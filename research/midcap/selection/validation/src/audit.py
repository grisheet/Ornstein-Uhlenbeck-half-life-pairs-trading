"""Independent scalar ledger, including cancellation timing and unavailable leg stresses."""

from math import isfinite, log1p
import numpy as np
import pandas as pd
from study import OUT, load, OPTIONS
from evaluate import windows


def quote(row, j):
    return isfinite(row[j]) and row[j] > -1 and isfinite(row[j + 2]) and row[j + 2] != 0


def ledger(b, option, take_all=False, shock=0.3):
    # Reconstruct fixed quantities directly from each asset's daily total return.
    # Unlike the batch engine, settle one pair at a time and book its changes
    # against a calendar of reserved capital and occupied slots.
    days = b.days
    pnl = np.zeros(len(days))
    invested = np.zeros(len(days))
    slots = np.zeros(len(days), int)
    line = []
    book = b.signals
    at = dict(zip(days, range(len(days)), strict=True))
    counts = dict(eligible=0, missing_entry=0, capacity_skip=0, cancel_stop=0, cancel_target=0)
    for stamp in b.quarters:
        d = b.triggers.loc[stamp]
        triggered = None if pd.isna(d) else at[d]
        for i in book.index[book.quarter == stamp]:
            s = book.iloc[i]
            pos = at[s.signal]
            approved = (
                bool(s.direct_approval)
                if "direct_approval" in book
                else triggered is not None and pos > triggered
            )
            if not take_all and not approved:
                continue
            counts["eligible"] += 1
            path = b.paths[i]
            failed = False
            dist = abs(s.gap)
            boundary = dist
            for h in range(option.entry):
                row = path[h]
                if not (quote(row, 0) and quote(row, 1)):
                    counts["missing_entry"] += 1
                    failed = True
                    break
                boundary += log1p(row[1]) - log1p(row[0])
                if option.cancel and h == 0 and not 0.5 * dist < boundary < 1.5 * dist:
                    counts["cancel_target" if boundary <= 0.5 * dist else "cancel_stop"] += 1
                    failed = True
                    break
            if failed:
                continue
            start = pos + option.entry
            equity = 1 + pnl[: start + 1].sum()
            stake = min(equity / 20, equity - invested[start])
            if stake < 1.0e-10 or slots[start] >= 20:
                counts["capacity_skip"] += 1
                continue
            long = short = stake / 2
            charge = option.fee * 1.0e-4 * stake
            borrow = 0.0
            pnl[start] -= charge
            target = None
            reason = None
            for j in range(option.entry, 23):
                day = pos + j
                if j > option.entry:
                    row = path[j - 1]
                    ox, oy = long, short
                    ok_a, ok_b = quote(row, 0), quote(row, 1)
                    long *= 1 + (row[0] if ok_a else -shock)
                    short *= 1 + (row[1] if ok_b else shock)
                    fee = oy * option.borrow / 25200
                    borrow += fee
                    pnl[day] += long - ox + oy - short - fee
                    if not (ok_a and ok_b):
                        reason = "gap"
                        target = j
                    else:
                        boundary += log1p(row[1]) - log1p(row[0])
                if target is None:
                    if boundary <= 0.5 * dist:
                        reason = "target"
                    elif boundary >= 1.5 * dist:
                        reason = "stop"
                    elif j >= s.deadline:
                        reason = "timeout"
                    if reason is not None:
                        target = j + option.exit
                if target == j:
                    fee = option.fee * 1.0e-4 * (long + short)
                    charge += fee
                    pnl[day] -= fee
                    line.append((s.eid, start, day, reason, stake, long - short - charge - borrow))
                    break
                invested[day] += long + short
                slots[day] += 1
            else:
                raise AssertionError("missing close")
    equity = 1 + pnl.cumsum()
    assert slots.max() <= 20 and invested[-1] == 0 and equity.min() > 0
    assert abs(sum(v[-1] for v in line) - pnl.sum()) < 1.0e-10
    return equity, invested / equity, line, counts


def verify():
    bookset = load()
    q = pd.read_csv(OUT / "accounts.csv")
    daily = pd.read_csv(OUT / "daily.csv.gz", parse_dates=["date"], float_precision="round_trip")
    orders = pd.read_csv(
        OUT / "ledger.csv.gz", parse_dates=["entry", "exit"], float_precision="round_trip"
    )
    logs = []
    missing = []
    for name, b in windows(bookset).items():
        block = daily[daily.group == name]
        assert b.days.equals(pd.DatetimeIndex(block.date))
        for key, op in dict(OPTIONS, all=OPTIONS["standard"]).items():
            equity, risk, items, counters = ledger(b, op, key == "all")
            ref = q[(q.group == name) & (q.case == key)].iloc[0]
            base = (1 + block[key].to_numpy()).cumprod()
            err = abs(equity - base).max()
            assert err < 1.0e-10 and abs(equity[-1] - 1 - ref.total) < 1.0e-10, (name, key, err)
            assert len(items) == ref.trades and abs(risk.mean() - ref.mean_exposure) < 1.0e-10
            assert all(ref[k] == v for k, v in counters.items())
            if key + "_gross" in block:
                np.testing.assert_allclose(risk, block[key + "_gross"], atol=1.0e-11)
            held = orders[(orders.group == name) & (orders.case == key)]
            if name in bookset and key in (
                "standard",
                "all",
                "late",
                "entry",
                "exit",
                "joint",
                "cancel_joint",
            ):
                for t, r in zip(held.itertuples(), items, strict=True):
                    event, i, j, reason, size, net = r
                    assert (event, b.days[i], b.days[j], reason) == (
                        t.eid,
                        t.entry,
                        t.exit,
                        t.reason,
                    )
                    assert (
                        abs(size * 1.0e4 - t.size) < 1.0e-7 and abs(net * 1.0e4 - t.net) < 1.0e-7
                    )
            logs.append(
                dict(
                    group=name,
                    case=key,
                    positions=len(items),
                    individually_matched=len(held),
                    max_balance_difference=err,
                )
            )
            if name in bookset and key in ("standard", "joint", "all"):
                limits = [ledger(b, op, key == "all", u)[0][-1] - 1 for u in [0.0, 1.0]]
                missing.append(
                    dict(
                        group=name,
                        case=key,
                        affected=int(ref.missing_exit),
                        zero=limits[0],
                        standard=ref.total,
                        full=limits[1],
                    )
                )
        print("Checked", name, flush=True)
    s = pd.DataFrame(logs)
    assert len(s) == len(q) and s.individually_matched.sum() == len(orders)
    print(
        "Daily balances checked",
        len(s),
        "accounts,",
        s.positions.sum(),
        "scenario positions. Maximum difference",
        s.max_balance_difference.max(),
    )
    s.to_csv(OUT / "audit.csv", index=False)
    pd.DataFrame(missing).to_csv(OUT / "missing.csv", index=False)


if __name__ == "__main__":
    verify()
