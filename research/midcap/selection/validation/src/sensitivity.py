"""Leave-out checks and fee break-even for the separate mid-cap experiment."""

import numpy as np
import pandas as pd
from engine import Book, Fills, OPTIONS
from study import IN, OUT
from evaluate import break_even


def books():
    data = pd.read_csv(
        OUT / "direct_events.csv.gz",
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    idx = pd.Index(pd.read_csv(IN / "direct.csv.gz", usecols=["eid"]).eid)
    cal = pd.read_csv(IN / "direct_calendar.csv.gz", parse_dates=["date"])
    with np.load(IN / "direct.npz") as z:
        path = z["path"]
    for name, t in data.groupby("book"):
        f = t.sort_values(["signal", "rank"]).reset_index(drop=True)
        ix = pd.DatetimeIndex(cal.loc[cal.book.eq(name) & cal.date.dt.year.ge(2005), "date"])
        q = ix[~ix.to_period("Q").duplicated()]
        pos = idx.get_indexer(f.eid)
        assert pos.min() >= 0
        yield Book(name, ix, f, path[pos], pd.Series(pd.NaT, index=q, dtype="datetime64[ns]"))


def examine(b, case):
    op = OPTIONS[case]
    fill = Fills(b, op.entry, op.exit)
    a = fill.schedule(op.fee, op.borrow)
    f = b.signals
    held = a.sizes > 0
    line = a.net * a.sizes

    def exclude(mask):
        return fill.schedule(op.fee, op.borrow, allow=b.active & ~mask, fast=True)

    summary = dict(
        group=b.name,
        case=case,
        trades=int(held.sum()),
        dates=f.signal[held].nunique(),
        total=a.stats["total"],
        wins=a.stats["wins"],
    )
    # The root always holds borrow at 2% even in the delayed account.
    summary["zero_fee"], summary["break_even_at_2pct_borrow"], summary["status"] = break_even(fill)
    for what, key in [
        ("trade", f.eid),
        ("date", f.signal),
        ("quarter", f.quarter),
        ("year", f.signal.dt.year),
    ]:
        gains = pd.Series(line[held]).groupby(key[held].to_numpy()).sum()
        best = gains.idxmax()
        summary["best_" + what] = best
        summary["without_" + what] = exclude(key.eq(best).to_numpy())
    ids = sorted(set(f.id_a[held]) | set(f.id_b[held]))
    remove = []
    left, right = f.id_a.to_numpy(), f.id_b.to_numpy()
    for name in ids:
        omit = (left == name) | (right == name)
        remove.append(
            dict(
                group=b.name,
                case=case,
                security=name,
                affected=(held & omit).sum(),
                remaining=exclude(omit),
            )
        )
    summary["securities"] = len(ids)
    worst = min(remove, key=lambda x: x["remaining"])
    summary["min_excluding_one"] = worst["remaining"]
    summary["omitted_security"] = worst["security"]
    return summary, remove


def run():
    rows, names, annual = [], [], []
    for book in books():
        for key in ("standard", "joint"):
            s, r = examine(book, key)
            rows.append(s)
            names.extend(r)
            op = OPTIONS[key]
            a = Fills(book, op.entry, op.exit).schedule(op.fee, op.borrow)
            for yr in book.days.year.unique():
                mask = (book.signals.signal.dt.year == yr).to_numpy() & (a.sizes > 0)
                annual.append(
                    dict(
                        group=book.name,
                        case=key,
                        year=int(yr),
                        trades=mask.sum(),
                        total=(1 + a.daily[book.days.year == yr]).prod() - 1,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "direct_influence.csv", index=False)
    pd.DataFrame(names).to_csv(OUT / "direct_omit_security.csv", index=False)
    pd.DataFrame(annual).to_csv(OUT / "direct_years.csv", index=False)


if __name__ == "__main__":
    run()
