"""Aligned paired inference and descriptive diagnostics. No rule selection."""

import numpy as np
import pandas as pd
from source import require

ENDPOINTS = [
    "vs_constant",
    "vs_simple",
    "annual_net",
    "vs_no_veto",
    "vs_matched",
    "annual_stress",
]
PRIMARY = ["combined", "rank", "cross"]


def error(t, name):
    return (t[name] - t.outcome) ** 2


def forecasts(t, group):
    use = t.eligible
    for name, mask in [
        ("eligible", use),
        ("break", use & t.break_flag),
        ("stress", use & t.stress),
        ("stable", use & ~t.break_flag & ~t.stress),
        ("positive", use & (t.full > 0)),
        ("selected", use & (t.full > 0) & ~t.break_flag & ~t.stress),
        ("vetoed", use & (t.full > 0) & (t.break_flag | t.stress)),
    ]:
        f = t[mask]
        yield dict(
            group=group,
            sample=name,
            signals=len(t),
            invalid=(~t.valid).sum(),
            target_before=(t.valid & (t.progress >= 0.5)).sum(),
            stop_before=(t.valid & (t.progress <= -0.5)).sum(),
            count=len(f),
            predicted=f.full.mean(),
            observed=f.outcome.mean(),
            positive=f.outcome.gt(0).mean(),
            constant_mse=error(f, "constant").mean(),
            simple_mse=error(f, "simple").mean(),
            full_mse=error(f, "full").mean(),
        )


def quarters(t, books):
    f = t[t.eligible]
    model = error(f, "full")
    loss = pd.DataFrame(
        dict(
            constant=error(f, "constant") - model,
            simple=error(f, "simple") - model,
            count=1,
        )
    )
    cols = loss.groupby(f.review.dt.to_period("Q")).sum()
    chosen = books["selected", "normal"]
    all_orders = books["all", "normal"]
    day = pd.DataFrame(
        dict(
            chosen=chosen.ret,
            no_veto=books["full", "normal"].ret,
            stress=books["selected", "joint"].ret,
            all_orders=all_orders.ret,
            actual_gross=chosen.gross,
            all_gross=all_orders.gross,
        )
    )
    d = day.groupby(chosen.date.dt.to_period("Q")).sum()
    require(
        len(d) == 80 and d.index.equals(pd.period_range("2005Q1", "2024Q4", freq="Q")),
        "Expected 80 quarters",
    )
    return np.column_stack([cols.reindex(d.index, fill_value=0), d])


def metrics(sums):
    const, simple, n, net, free, stress, all_ret, gross, base = sums.T
    require((base > 0).all() and (n > 0).all(), "No comparison data")
    return np.column_stack(
        [
            const / n,
            simple / n,
            net / 20,
            (net - free) / 20,
            (net - all_ret * gross / base) / 20,
            stress / 20,
        ]
    )


def intervals(t, books, group, n=30000):
    q = quarters(t, books)
    estimate = metrics(q.sum(axis=0, keepdims=True))[0]
    tail = 0.05 / (2 * len(ENDPOINTS) * len(PRIMARY) * 2)
    for width in [4, 8]:
        rolls = sum(np.roll(q, -i, axis=0) for i in range(width))
        ix = np.random.default_rng(709 + width).integers(80, size=(n, 80 // width))
        values = metrics(rolls[ix].sum(1))
        low, high = np.quantile(values, [tail, 1 - tail], axis=0)
        for i, k in enumerate(ENDPOINTS):
            yield dict(
                group=group,
                block=width,
                draws=n,
                endpoint=k,
                estimate=estimate[i],
                low=low[i],
                high=high[i],
                pass_positive=low[i] > 0,
            )


def compounded(x):
    return np.prod(1 + np.asarray(x)) - 1


def comparisons(books, old, group):
    d = books["selected", "normal"]
    r = books["all", "normal"]
    scale = d.gross.mean() / r.gross.mean() if r.gross.mean() > 0 else 0.0
    ref = old[old.group.eq(group)]
    if len(ref):
        np.testing.assert_array_equal(d.date, ref.date)
    row = dict(
        group=group,
        matched=compounded(r.ret * scale),
        scale=scale,
        previous=compounded(ref.standard) if len(ref) else np.nan,
        previous_stress=compounded(ref.joint) if len(ref) else np.nan,
        previous_exposure=ref.standard_x.mean(),
    )
    for (strategy, case), a in books.items():
        row[strategy if case == "normal" else case] = compounded(a.ret)
    return row


def periods(books, group):
    d = books["selected", "normal"]
    mask = d.date.dt.year
    for year in sorted(mask.unique()):
        inside = mask == year
        yield dict(
            group=group,
            year=year,
            total=compounded(d.ret[inside]),
            stress=compounded(books["selected", "joint"].ret[inside]),
            omit=compounded(d.ret[~inside]),
            exposure=d.gross[inside].mean(),
            days=inside.sum(),
        )


def influence(ledger, group):
    v = ledger[ledger.status.isin(["filled", "gap"])].net
    return dict(
        group=group,
        trades=len(v),
        net=v.sum(),
        best=v.max(),
        worst=v.min(),
        without_best=v.sum() - v.max(),
        without_worst=v.sum() - v.min(),
        gross_dollars=ledger.opening.sum(),
        win_dollars=v[v > 0].sum(),
        loss_dollars=v[v < 0].sum(),
        breakeven_bps=10 * (v.sum() + ledger.fee.sum()) / ledger.fee.sum()
        if ledger.fee.sum()
        else np.nan,
    )
