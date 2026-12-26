"""Exploratory after-the-fact decomposition. Never used to select trades."""

import numpy as np
import pandas as pd
from forecast import valid
from source import IN, require


def independent(path, entry):
    """Four sessions of exposure, one dollar equally split at the fill."""
    require(entry in (0, 1), "Unexpected fill lag")
    good = valid(path[:, entry : entry + 5]).all(1)
    legs = 0.5 * np.cumprod(
        1 + np.where(good[:, None, None], path[:, entry + 1 : entry + 5, :2], 0), axis=1
    )
    before = np.column_stack([np.full(len(path), 0.5), legs[:, :-1, 1]])
    gross = legs[:, -1, 0] - legs[:, -1, 1]
    fees = 0.001 * (1 + legs[:, -1].sum(1))
    borrow = 0.02 / 252 * before.sum(1)
    return np.where(good, gross - fees - borrow, np.nan)


def timing(t, path):
    prior = pd.read_csv(IN / "prior.csv.gz", float_precision="round_trip")
    frame = t[t.book.isin(["rank", "cross", "upper", "lower"])].copy()
    p = path[frame.index]
    frame["old"] = frame.eid.isin(prior.eid)
    frame["new"] = frame.eligible & (frame.full > 0) & ~frame.break_flag & ~frame.stress
    frame["early"] = independent(p, 0)
    frame["delayed"] = independent(p, 1)
    frame["first_move"] = 0.5 * (p[:, 1, 0] - p[:, 1, 1])
    frame["last_move"] = 0.5 * (p[:, 5, 0] - p[:, 5, 1])
    x = frame.set_index("eid").loc[prior.eid]
    np.testing.assert_array_equal(x.book, prior.group)
    np.testing.assert_allclose(
        x.early.to_numpy() * prior["size"], prior.net, atol=1.0e-9, rtol=0
    )
    matched = frame[["early", "delayed"]].notna().all(1)
    np.testing.assert_allclose(
        frame.delayed[matched], frame.outcome[matched], atol=1e-12
    )
    rows = []
    for group in ["combined", "rank", "cross", "upper", "lower"]:
        take = (
            frame.book.isin(["upper", "lower"])
            if group == "combined"
            else frame.book.eq(group)
        )
        for label, mask in [
            ("prior", frame.old),
            ("current", frame.new),
            ("overlap", frame.new & frame.old),
            ("prior_only", frame.old & ~frame.new),
            ("current_only", frame.new & ~frame.old),
        ]:
            f = frame[take & mask & matched]
            rows.append(
                dict(
                    group=group,
                    sample=label,
                    candidates=(take & mask).sum(),
                    complete=len(f),
                    early=f.early.mean(),
                    delayed=f.delayed.mean(),
                    change=(f.delayed - f.early).mean(),
                    foregone=f.first_move.mean(),
                    added=f.last_move.mean(),
                )
            )
    return pd.DataFrame(rows)


def cost_sensitivity(ledger):
    rows = []
    normal = ledger[
        (ledger.policy == "selected")
        & (ledger.case == "normal")
        & ledger.status.isin(["filled", "gap"])
    ]
    for group, o in normal.groupby("group"):
        for bps in (0, 5, 10, 15, 20, 30):
            for loan in (2, 5, 10):
                net = o.pnl - bps / 10 * o.fee - loan / 2 * o.borrow
                rows.append(
                    dict(
                        group=group,
                        bps=bps,
                        loan_percent=loan,
                        orders=len(o),
                        profit=net.sum(),
                        wins=(net > 0).sum(),
                    )
                )
    return pd.DataFrame(rows)
