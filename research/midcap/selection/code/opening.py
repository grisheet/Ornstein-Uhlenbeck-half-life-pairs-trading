"""Historical attribution to the choice of fills. No change to the selected trades."""

import numpy as np
import pandas as pd
from accounts import account, cohort, open_data
from bands import BASE, IN, OUT


def fill_pnl(weights, close_rel, entry, exit_ratio, fee_bp, borrow_bp, extra_bp=0.0, forced=False):
    """Weights are signed dollars. All prices are relative to entry-day close."""
    at_open = weights / entry
    exits = at_open * close_rel[-1] * exit_ratio
    charges = (
        abs(weights).sum() * (fee_bp + extra_bp)
        + abs(exits).sum() * (fee_bp + (0 if forced else extra_bp))
    ) * 1e-4
    carry = np.maximum(-close_rel[:-1] * at_open, 0.0).sum() * borrow_bp * 1e-4 / 252
    return (exits - weights).sum() - charges - carry


def replay_case(observation, marks, tickers, weights, rel, reference_returns, forced, fee, borrow):
    result = dict(
        **observation,
        symbol1=tickers[0],
        symbol2=tickers[1],
        fee=fee,
        borrow=borrow,
        forced=forced,
    )
    plain = np.ones(2)
    result["close"] = fill_pnl(weights, rel, plain, plain, fee, borrow)
    if not all(tickers):
        return dict(**result, status="unmapped")
    opening = np.ones((2, 2))
    for i, date in enumerate([observation["entry"], observation["exit"]]):
        for j, ticker in enumerate(tickers):
            ratio, ret = marks[(ticker, date)]
            if not np.isfinite(ratio) or ratio <= 0:
                return dict(**result, status="invalid_print")
            if not np.isfinite(ret) or abs(ret - reference_returns[i, j]) > 0.001:
                return dict(**result, status="return_discrepancy")
            if not (i == 1 and forced):
                opening[i, j] = ratio
    result["status"] = "verified"
    result["entry_open"] = fill_pnl(weights, rel, opening[0], plain, fee, borrow)
    result["both_open"] = fill_pnl(weights, rel, opening[0], opening[1], fee, borrow)
    result["open_stress"] = fill_pnl(
        weights, rel, opening[0], opening[1], fee, borrow, 10.0, forced
    )
    return result


def run():
    ev, cal, paths = open_data()
    a = pd.read_csv(
        IN / "opens.csv.gz",
        parse_dates=["date"],
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
    marks = {(x.ticker, x.date): (x.ratio, x.ret) for x in a.itertuples()}
    links = pd.read_csv(
        IN / "links.csv.gz", parse_dates=["quarter"], dtype={"id": str}, keep_default_na=False
    )
    matches = links.set_index(["book", "quarter", "id"]).ticker.to_dict()
    res = []
    for group in ["decision", "fund", "recent"]:
        book = {"decision": "rank"}.get(group, group)
        for kind in ["ou", "shock"]:
            q, ix = cohort(ev, cal, group, kind)
            for rule in ["new", "old", "all"] if kind == "ou" else ["new"]:
                _, t, _, _ = account(q, ix, paths[q.eid.to_numpy()], rule)
                for row in t.itertuples():
                    prefix = dict(
                        group=group,
                        kind=kind,
                        rule=rule,
                        eid=row.eid,
                        entry=row.entry,
                        exit=row.exit,
                    )
                    if row.reason == "gap":
                        res.append(
                            dict(
                                **prefix,
                                fee=10,
                                borrow=200,
                                status="missing_leg",
                                close=row.net_dollars,
                            )
                        )
                        continue
                    symbols = [matches[book, row.quarter, s] for s in (row.long, row.short)]
                    h = paths[row.eid, : row.days + 1, :2]
                    rel = np.vstack([np.ones(2), (1 + h[1:]).cumprod(axis=0)])
                    size = row.notional * np.array([0.5, -0.5])
                    entry = replay_case(
                        prefix, marks, symbols, size, rel, h[[0, -1]], False, 10, 200
                    )
                    assert abs(entry["close"] - row.net_dollars) < 1e-11
                    res.append(entry)
    prior = BASE.parent / "inputs"
    px = pd.read_csv(
        prior / "old_prices.csv.gz", parse_dates=True, index_col=0, float_precision="round_trip"
    )
    log = pd.read_csv(
        prior / "prior_ledger.csv",
        parse_dates=["entry_date", "exit_date", "signal_date", "exit_signal_date"],
    )
    ratios = pd.read_csv(prior / "old_signals.csv")
    for i, row in enumerate(log.itertuples()):
        symbols = row.pair.split("/")
        c = px[symbols].loc[row.signal_date : row.exit_date]
        h = c.pct_change(fill_method=None).to_numpy()[[1, -1]]
        rel = c.to_numpy()[1:] / c.to_numpy()[1]
        forced = row.exit_reason == "end_of_sample"
        assert c.index[1] == row.entry_date and (c.index[-2] == row.exit_signal_date or forced)
        beta = ratios.beta.iloc[i]
        size = (
            np.array([1.0, -beta])
            * row.gross_notional
            / (1.0 + abs(beta))
            * (1 if row.direction == "long_spread" else -1)
        )
        ob = dict(
            group="prior",
            kind="legacy",
            rule="unchanged",
            eid=-1 - i,
            entry=row.entry_date,
            exit=row.exit_date,
        )
        for fee, borrow in [(5, 50), (10, 200)]:
            entry = replay_case(ob, marks, symbols, size, rel, h, forced, fee, borrow)
            if fee == 5:
                assert abs(entry["close"] - row.net_pnl) < 1e-11
            res.append(entry)
    orders = pd.DataFrame(res)
    cols = ["group", "kind", "rule", "fee", "borrow"]
    rows = []
    for key, g in orders.groupby(cols):
        ok = g[g.status.eq("verified")]
        item = dict(zip(cols, key))
        for status in ["unmapped", "invalid_print", "missing_leg", "return_discrepancy"]:
            item[status] = int((g.status == status).sum())
        assert sum(
            item[k] for k in ("unmapped", "invalid_print", "missing_leg", "return_discrepancy")
        ) + len(ok) == len(g)
        rows.append(
            dict(
                **item,
                total=len(g),
                matched=len(ok),
                original_all=g.close.sum(),
                **{
                    k: ok[k].sum(min_count=1)
                    for k in ["close", "entry_open", "both_open", "open_stress"]
                },
            )
        )
    orders.to_csv(
        OUT / "opening_orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(rows).to_csv(OUT / "opening.csv", index=False)


if __name__ == "__main__":
    run()
