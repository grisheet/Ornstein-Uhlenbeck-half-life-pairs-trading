"""Calendar block comparisons, recorded year omissions and execution sensitivity."""

import numpy as np
import pandas as pd
from core import require

ENDPOINTS = ("annual_net", "annual_stress", "vs_matched", "loss_reduction")


def growth(series):
    return np.prod(1 + np.asarray(series, dtype=float)) - 1


def quarterly(f, books):
    basis = books["base"]
    all_rows = books["all"]
    table = pd.DataFrame(
        dict(
            net=basis.ret,
            stress=books["joint"].ret,
            reference=all_rows.ret,
            gross=basis.gross,
            benchmark=all_rows.gross,
        )
    )
    q = table.groupby(basis.date.dt.to_period("Q")).sum()
    require(len(q) == 80, "Incomplete calendar")
    g = f[f.eligible]
    delta = (g.outcome - g.constant) ** 2 - (g.outcome - g.full) ** 2
    scores = delta.groupby(g.signal.dt.to_period("Q")).agg(["sum", "size"])
    return np.column_stack([q, scores.reindex(q.index, fill_value=0)])


def values(x):
    net, stress, ref, gross, benchmark, total, n = x.T
    with np.errstate(divide="ignore", invalid="ignore"):
        adj = np.where(benchmark > 0, net - ref * gross / benchmark, np.nan)
        loss = np.where(n > 0, total / n, np.nan)
    return np.column_stack([net / 20, stress / 20, adj / 20, loss])


def intervals(group, start, q, trades, draws=30000):
    tail = 0.05 / (2 * 2 * 2 * 2 * len(ENDPOINTS))
    estimate = values(q.sum(0, keepdims=True))[0]
    for width in [4, 8]:
        block = sum(np.roll(q, -i, axis=0) for i in range(width))
        sample = np.random.default_rng(860 + width).integers(
            0, 80, (draws, 80 // width)
        )
        distribution = values(block[sample].sum(1))
        for j, k in enumerate(ENDPOINTS):
            good = np.isfinite(distribution[:, j])
            valid = good.all() and np.isfinite(estimate[j])
            lo, hi = (
                np.quantile(distribution[:, j], [tail, 1 - tail])
                if valid
                else (np.nan, np.nan)
            )
            yield dict(
                group=group,
                start=start,
                endpoint=k,
                block=width,
                draws=draws,
                invalid=(~good).sum(),
                estimate=estimate[j],
                low=lo,
                high=hi,
                interpretable=bool(valid and trades >= 30),
                passed=bool(valid and trades >= 30 and lo > 0),
            )


def years(group, start, books):
    d = books["base"]
    for yr in range(start, start + 20):
        in_year = d.date.dt.year.eq(yr)
        yield dict(
            group=group,
            start=start,
            year=yr,
            total=growth(d.ret[in_year]),
            stress=growth(books["joint"].ret[in_year]),
            omit=growth(d.ret[~in_year]),
            sessions=in_year.sum(),
            active=d.gross[in_year].gt(0).sum(),
            exposure=d.gross[in_year].mean(),
        )


def unavailable(ledger, seed):
    tr = ledger[ledger.status.isin(["filled", "gap"])]
    pnl = tr.groupby("fill_date").net.sum().to_numpy(float)
    draw = np.random.default_rng(seed)
    profits = (draw.random((5000, len(pnl))) >= 0.2) @ pnl
    return dict(
        fill_days=len(pnl),
        reserved_profit=pnl.sum(),
        mean=profits.mean(),
        low=np.quantile(profits, 0.05),
        high=np.quantile(profits, 0.95),
        profitable=(profits > 0).mean(),
    )


def sensitivity(group, start, ledger, books):
    x = books["base"]
    alt = books["all"]
    r = x.gross.mean() / alt.gross.mean() if alt.gross.mean() > 0 else np.nan
    idx = x.ret.idxmax()
    profit = ledger.net.sum()
    turnover = ledger.turnover.sum()
    return dict(
        group=group,
        start=start,
        scale=r,
        matched=growth(r * alt.ret),
        top_day=x.date[idx],
        top_day_return=x.ret[idx],
        omit_top=growth(x.ret.drop(idx)),
        omit_2008=growth(x.ret[x.date.dt.year.ne(2008)]) if start == 2005 else np.nan,
        breakeven_bps=1e4 * (profit + ledger.fee.sum()) / turnover
        if turnover > 0
        else np.nan,
        **unavailable(ledger, seed=8400 + start),
    )
