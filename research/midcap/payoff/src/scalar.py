"""Independent scalar ledger, including cancellation timing and unavailable leg stresses."""

from math import isfinite, log1p
import numpy as np
import pandas as pd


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
                    if not b.timed and boundary <= 0.5 * dist:
                        reason = "target"
                    elif not b.timed and boundary >= 1.5 * dist:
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
