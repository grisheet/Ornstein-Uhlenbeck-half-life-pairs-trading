"""Paired quarter-block inference and independent per-position ledger."""

import numpy as np
import pandas as pd
from accounts import books, variants
from scalar import ledger
from policy import OUT

MEASURES = ("annual_net", "annual_stress", "above_matched", "above_fixed", "forecast_gain")


def quarters(f, d):
    portfolio = d[["standard", "joint", "all", "standard_gross", "all_gross", "fixed"]].copy()
    portfolio["count"] = 1
    portfolio = portfolio.groupby(d.date.dt.to_period("Q")).sum()
    v = f[f.filled]
    errors = (
        pd.DataFrame(dict(loss=v.net**2 - (v.net - v.score0) ** 2, n=1))
        .groupby(v.signal.dt.to_period("Q"))
        .sum()
    )
    assert len(portfolio) == 80 and errors.index.isin(portfolio.index).all()
    return portfolio.join(errors, how="left").fillna(0.0)


def measures(blocks):
    daily, stress, control, gross, full, fixed, count, gain, n = blocks.T
    assert n.min() > 0 and count.min() > 0 and full.min() > 0
    return np.column_stack(
        [
            daily * 252 / count,
            stress * 252 / count,
            (daily - control * gross / full) * 252 / count,
            (daily - fixed) * 252 / count,
            gain / n,
        ]
    )


def evidence(data, draws=30000):
    assert data["rank"].index.equals(data["cross"].index)
    results = []
    for length in (4, 8):
        rng = np.random.default_rng(72048 + length)
        starts = rng.integers(0, 80, size=(draws, 80 // length))
        for key, table in data.items():
            q = table.to_numpy()
            points = measures(q.sum(axis=0, keepdims=True))[0]
            circ = sum(np.roll(q, -i, axis=0) for i in range(length))
            tested = measures(circ[starts].sum(axis=1))
            for i, metric in enumerate(MEASURES):
                lo, hi, low, high = np.quantile(tested[:, i], [0.025, 0.975, 0.0025, 0.9975])
                results.append(
                    dict(
                        group=key,
                        measure=metric,
                        block=length,
                        draws=draws,
                        estimate=points[i],
                        low=lo,
                        high=hi,
                        adjusted_low=low,
                        adjusted_high=high,
                    )
                )
    return pd.DataFrame(results)


def checks():
    d = pd.read_csv(OUT / "daily.csv.gz", parse_dates=["date"], float_precision="round_trip")
    stats = pd.read_csv(OUT / "accounts.csv", float_precision="round_trip").set_index(
        ["group", "case"]
    )
    t = pd.read_csv(
        OUT / "ledger.csv.gz", parse_dates=["entry", "exit"], float_precision="round_trip"
    )
    results, missing, portfolios = [], [], {}
    for b in books():
        name = b.name
        dates = d[d.group == name]
        if name in ("rank", "cross"):
            portfolios[name] = quarters(b.signals, dates)
        assert b.days.equals(pd.DatetimeIndex(dates.date))
        for case, book, op in variants(b):
            equity, risk, items, counts = ledger(book, op)
            summary = stats.loc[name, case]
            ref = t[(t.group == name) & (t.case == case)]
            err = abs(equity - (1 + dates[case].to_numpy()).cumprod()).max()
            assert err < 1e-10 and abs(equity[-1] - 1 - summary.total) < 1e-10
            assert len(ref) == len(items) == summary.trades
            np.testing.assert_allclose(risk, dates[case + "_gross"], atol=1e-12)
            assert all(summary[k] == v for k, v in counts.items() if k in summary)
            for item, line in zip(items, ref.itertuples(), strict=True):
                eid, i, j, reason, size, net = item
                assert (eid, b.days[i], b.days[j], reason) == (
                    line.eid,
                    line.entry,
                    line.exit,
                    line.reason,
                )
                assert abs(size * 10000 - line.size) < 1e-7 and abs(net * 10000 - line.net) < 1e-7
            results.append(dict(group=name, case=case, positions=len(ref), max_balance_error=err))
            if case in ("standard", "joint", "all"):
                endpoints = [
                    ledger(book, op, shock=a)[0][-1] - 1 if summary.missing_exit else summary.total
                    for a in (0.0, 1.0)
                ]
                missing.append(
                    dict(
                        group=name,
                        case=case,
                        affected=int(summary.missing_exit),
                        none=endpoints[0],
                        standard=summary.total,
                        full=endpoints[1],
                    )
                )
        print("Reconciled", name, flush=True)
    q = pd.DataFrame(results)
    assert len(q) == len(stats) and q.positions.sum() == len(t)
    q.to_csv(OUT / "audit.csv", index=False)
    pd.DataFrame(missing).to_csv(OUT / "missing.csv", index=False)
    print(
        "All accounts",
        len(stats),
        "scenario positions",
        len(t),
        "maximum balance error",
        q.max_balance_error.max(),
    )
    return portfolios


def run():
    v = evidence(checks())
    v.to_csv(OUT / "intervals.csv", index=False)
    z = (
        v.groupby(["group", "measure"])
        .agg(
            estimate=("estimate", "first"),
            lower=("adjusted_low", "min"),
            upper=("adjusted_high", "max"),
        )
        .reset_index()
    )
    z["finding"] = np.select(
        [z.lower > 0, z.upper < 0], ["positive", "negative"], default="uncertain"
    )
    z.to_csv(OUT / "decisions.csv", index=False)


if __name__ == "__main__":
    run()
