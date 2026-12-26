"""Estimate average execution and timeout errors without changing a single trading decision."""

import numpy as np
import pandas as pd
from direct import H, CATEGORIES, training
from engine import Book, Fills
from study import IN, OUT


def ideal(gap, h):
    gross = np.abs(gap)[:, None] * np.array([0.25, -0.25, 0.0])
    return gross - 0.002 - 0.01 * h / 252


def fixed(data, sessions, paths):
    # Simulate every horizon for training only. Trade selection plays no role in the label.
    ret = np.full((len(data), 3), np.nan)
    label = np.full((len(data), 3), -1, int)
    for group, g in data.groupby("book"):
        ix = pd.DatetimeIndex(sessions[sessions.book == group].date)
        q = ix[~ix.to_period("Q").duplicated()]
        t = g.sort_values(["signal", "rank"])
        days = pd.Series(pd.NaT, index=q, dtype="datetime64[ns]")
        for j, h in enumerate(H):
            f = t.assign(deadline=h).reset_index(drop=True)
            book = Book(group, ix, f, paths[t.index], days)
            a = Fills(book).schedule()
            # a.net is an independent one-dollar mark per pair before portfolio sizing.
            which = (
                pd.Series(a.fills.reason)
                .map(dict(target=0, stop=1, timeout=2))
                .fillna(-1)
                .astype(int)
                .to_numpy()
            )
            label[t.index, j] = which
            ret[t.index, j] = np.where(which >= 0, a.net, np.nan)
    return ret, label


def estimate(train, ret, labels, gaps):
    residuals, totals, frequency = [], [], []
    for j, h in enumerate(H):
        outcome, net = labels[train, j], ret[train, j]
        v = ideal(gaps[train], h)
        n, avg = [], []
        for k in range(3):
            use = outcome == k
            assert use.sum() > 0 and np.isfinite(net[use]).all()
            avg.append((net[use] - v[use, k]).mean())
            n.append(use.sum())
        residuals.append(avg)
        totals.append(np.nanmean(net))
        frequency.append(n)
    return np.asarray(residuals), np.asarray(totals), np.asarray(frequency)


def apply_adjustment(z, adjust, avg, ret, label):
    out = z[["book", "eid", "quarter", "signal", "direct_approval", "deadline"]].copy()
    for j, h in enumerate(H):
        t = z[z.deadline == h]
        if t.empty:
            continue
        p = t[["model_" + k + str(h) for k in CATEGORIES]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
        base = t["score" + str(h)]
        np.testing.assert_allclose(base, (p * ideal(t.gap.to_numpy(), h)).sum(axis=1), atol=1e-12)
        out.loc[t.index, "raw"] = base
        out.loc[t.index, "corrected"] = base + p @ adjust[j]
        out.loc[t.index, "historical"] = avg[j]
        out.loc[t.index, "observed"] = ret[t.index, j]
        out.loc[t.index, "category"] = label[t.index, j]
    out["zero"] = 0.0
    return out


def bridge(z, orders):
    merged = orders.merge(z, on=["eid", "signal", "quarter", "deadline"], validate="one_to_one")
    assert len(merged) == len(orders) and (merged.group == merged.book).all()
    gap = (
        pd.read_csv(IN / "direct.csv.gz", usecols=["eid", "gap"], float_precision="round_trip")
        .set_index("eid")
        .gap
    )
    merged["ideal_gross"] = (
        0.25
        * gap.loc[merged.eid].abs().to_numpy()
        * merged["size"]
        * merged.reason.map(dict(target=1, stop=-1, timeout=0, gap=0))
    )
    ok = merged.reason != "gap"
    assert np.array_equal(ok, merged.observed.notna())
    np.testing.assert_allclose(
        merged.loc[ok, "observed"] * merged.loc[ok, "size"], merged.loc[ok, "net"], atol=1e-10
    )
    merged["assumed_cost"] = (0.002 + 0.01 * merged.deadline / 252) * merged["size"]
    merged["forecast"] = merged.raw * merged["size"]
    merged["revised"] = merged.corrected * merged["size"]
    merged["event_difference"] = merged.ideal_gross - merged.assumed_cost - merged.forecast
    merged["price_difference"] = merged.gross_pnl - merged.ideal_gross
    merged["charge_difference"] = merged.assumed_cost - merged.fees - merged.borrow
    fields = ["forecast", "event_difference", "price_difference", "charge_difference"]
    np.testing.assert_allclose(merged[fields].sum(axis=1), merged.net, atol=1e-10)
    merged["trades"] = 1
    return (
        merged.groupby(["group", "reason"])[
            ["trades", *fields, "ideal_gross", "gross_pnl", "fees", "borrow", "net", "revised"]
        ]
        .sum()
        .reset_index()
    )


def intervals(table, n=30000):
    opportunities = table[table.book == "rank"]
    ix = opportunities.quarter.dt.to_period("Q").drop_duplicates().sort_values()
    assert len(ix) == 80
    blocks = []
    for subset in [opportunities, opportunities[opportunities.direct_approval]]:
        s = subset.dropna(subset=["observed"])
        g = pd.DataFrame(
            {
                "n": 1,
                "raw": (s.raw - s.observed) ** 2,
                "zero": s.observed**2,
                "adjusted": (s.corrected - s.observed) ** 2,
            }
        )
        blocks.append(
            g.groupby(s.quarter.dt.to_period("Q")).sum().reindex(ix, fill_value=0).to_numpy()
        )
    q = np.column_stack(blocks)
    for k in [4, 8]:
        rng = np.random.default_rng(589628 + k)
        circ = sum(np.roll(q, -i, axis=0) for i in range(k))
        sample = circ[rng.integers(0, 80, size=(n, 80 // k))].sum(axis=1)
        for offset, group in [(0, "all"), (4, "approved")]:
            count, x, y, c = sample[:, offset : offset + 4].T
            assert count.min() > 0
            for j, (base, loss) in enumerate([("raw", x), ("zero", y)], start=1):
                sums = q.sum(axis=0)
                point = (sums[offset + j] - sums[offset + 3]) / sums[offset]
                lo, hi = np.quantile((loss - c) / count, [0.025 / 4, 1 - 0.025 / 4])
                yield dict(
                    selection=group,
                    baseline=base,
                    block=k,
                    draws=n,
                    improvement=point,
                    adjusted_low=lo,
                    adjusted_high=hi,
                )


def run():
    dtype = dict(id_a=str, id_b=str)
    kwargs = dict(
        parse_dates=["signal", "quarter", "mature"], float_precision="round_trip", dtype=dtype
    )
    data = pd.read_csv(IN / "direct.csv.gz", **kwargs)
    cal = pd.read_csv(IN / "direct_calendar.csv.gz", parse_dates=["date"])
    ix = pd.DatetimeIndex(cal.loc[cal.book == "rank", "date"])
    with np.load(IN / "direct.npz") as f:
        ret, labels = fixed(data, cal, f["path"])
    results = pd.read_csv(OUT / "direct_events.csv.gz", **kwargs)
    results.index = pd.Index(data.eid).get_indexer(results.eid)
    assert results.index.min() >= 0 and results.index.is_unique
    fitted, forecasts, scores = [], [], []
    for yr, z in results.groupby(results.signal.dt.year):
        train, cut = training(data, ix, yr)
        assert data.mature[train].max() < cut < z.signal.min()
        adjust, avg, n = estimate(train, ret, labels, data.gap.to_numpy())
        for j, h in enumerate(H):
            fitted.append(
                dict(
                    year=yr,
                    deadline=h,
                    cutoff=cut,
                    signals=train.sum(),
                    used=n[j].sum(),
                    historical=avg[j],
                    **dict(zip(CATEGORIES, adjust[j], strict=True)),
                    **{"n_" + key: v for key, v in zip(CATEGORIES, n[j], strict=True)},
                )
            )
        forecasts.append(apply_adjustment(z, adjust, avg, ret, labels))
    z = pd.concat(forecasts)
    for name, d in z.groupby("book"):
        for key, subset in [("all", d), ("approved", d[d.direct_approval])]:
            t = subset.dropna(subset=["observed"])
            for k in ["raw", "corrected", "historical", "zero"]:
                scores.append(
                    dict(
                        group=name,
                        selection=key,
                        method=k,
                        signals=len(subset),
                        scored=len(t),
                        predicted=t[k].mean(),
                        observed=t.observed.mean(),
                        error=((t[k] - t.observed) ** 2).mean(),
                    )
                )
    held = pd.read_csv(
        OUT / "direct_trades.csv", parse_dates=["signal", "quarter"], float_precision="round_trip"
    )
    bridge(z, held).to_csv(OUT / "payoff_bridge.csv", index=False)
    pd.DataFrame(intervals(z)).to_csv(OUT / "payoff_intervals.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "payoff_scores.csv", index=False)
    pd.DataFrame(fitted).to_csv(OUT / "payoff_history.csv", index=False)
    z.to_csv(
        OUT / "payoff_forecasts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
