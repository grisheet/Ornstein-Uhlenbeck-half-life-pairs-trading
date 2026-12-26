"""Retrospective first-passage forecasts. No investment decisions depend on the output."""

from dataclasses import replace
import numpy as np
import pandas as pd
from study import OUT, IN, Fills, load

H = (5, 10, 20)
PAIRS = [
    ("touch", "ou", "learned"),
    ("touch", "learned", "student"),
    ("touch", "normal", "student"),
    ("touch", "ou", "student"),
    ("first", "ou", "student"),
    ("first", "normal", "student"),
]


def labels(paths, distance):
    r, p = paths[:, :20, :2], paths[:, :20, 2:]
    valid = np.isfinite(r) & (r > -1) & np.isfinite(p) & (p != 0)
    complete = valid.all(axis=(1, 2))
    inc = np.log1p(np.where(valid, r, 0.0))
    progress = (inc[:, :, 0] - inc[:, :, 1]).cumsum(axis=1)
    days = np.arange(1, 21)
    cut = distance[:, None] / 2
    hit = np.where(progress >= cut, days, 21).min(axis=1)
    stop = np.where(progress <= -cut, days, 21).min(axis=1)
    touch = hit[:, None] <= np.asarray(H)
    before = touch & (hit < stop)[:, None]
    return complete, touch, before


def ou(distance, speed, n=4096):
    """Use the original OU transition with discrete barriers at each session close."""
    assert n % 2 == 0 and (distance > 0).all() and (speed > 0).all()
    rng = np.random.default_rng(34178)
    noise = rng.normal(size=(20, n // 2))
    eps = np.column_stack([noise, -noise])
    touch = np.zeros((len(distance), 3))
    before = touch.copy()
    for i in range(0, len(distance), 64):
        sl = slice(i, i + 64)
        v, k = distance[sl, None], speed[sl, None]
        amp = np.sqrt(-np.expm1(-2 * k) / (2 * k))
        phi = np.exp(-k)
        gap = np.broadcast_to(v, (len(v), n)).copy()
        hit = np.zeros_like(gap, bool)
        first = hit.copy()
        stopped = hit.copy()
        for j, a in enumerate(eps, 1):
            gap *= phi
            gap += amp * a
            hit |= gap <= 0.5 * v
            first |= hit & ~stopped
            stopped |= gap >= 1.5 * v
            if j in H:
                touch[sl, H.index(j)] = hit.mean(axis=1)
                before[sl, H.index(j)] = first.mean(axis=1)
    return touch, before


def walk(distance, ratio, seed=20261224, n=65536):
    """Simulate a path and its reflection. Exactly one reaches the target first if either exits."""
    assert n > 0 and n % 2 == 0 and (distance > 0).all() and (ratio >= 0).all()
    rng = np.random.default_rng(seed)
    shock = rng.standard_t(5, (20, n // 2)) * np.sqrt(3 / 5)
    decay = 0.5 ** (np.arange(20) / 20)
    sd = np.sqrt(1 + 0.5 * (ratio[:, None] ** 2 - 1) * decay)
    cut = distance / 2
    hits = np.empty((len(cut), 3))
    first = hits.copy()
    for i in range(0, len(cut), 16):
        sl = slice(i, i + 16)
        a = np.zeros((len(sd[sl]), n // 2))
        high, low, buf = a.copy(), a.copy(), a.copy()
        for j in range(20):
            np.multiply(sd[sl, j, None], shock[j], out=buf)
            a += buf
            np.maximum(high, a, out=high)
            np.minimum(low, a, out=low)
            if j + 1 in H:
                positive = high >= cut[sl, None]
                negative = low <= -cut[sl, None]
                hits[sl, H.index(j + 1)] = (positive.sum(axis=1) + negative.sum(axis=1)) / n
                first[sl, H.index(j + 1)] = (positive | negative).sum(axis=1) / n
    z = rng.standard_normal((20, n // 2)).cumsum(axis=0)
    normal, compete = [], []
    for h in H:
        up, down = z[:h].max(axis=0), -z[:h].min(axis=0)
        normal.append(1 - np.searchsorted(np.sort(np.r_[up, down]), cut) / n)
        compete.append(0.5 - np.searchsorted(np.sort(np.maximum(up, down)), cut) / n)
    return (hits, first), (np.column_stack(normal), np.column_stack(compete))


def forecast(f):
    # This function has access to the signal features alone.
    v = abs(f.gap.to_numpy()) / f.innovation.to_numpy()
    t, g = walk(v, f.recent_risk.to_numpy())
    t2, g2 = walk(v, f.recent_risk.to_numpy(), 20261225)
    learned = f[["p5", "p10", "p20"]].to_numpy()
    return dict(
        learned=(learned, None),
        ou=ou(v, np.exp(f.speed.to_numpy())),
        normal=g,
        student=t,
        normal2=g2,
        student2=t2,
    )


def evaluate(b):
    f = b.signals
    pred = forecast(f)
    good, touch, first = labels(b.paths, abs(f.gap.to_numpy()))
    events = f[["eid", "book", "signal", "quarter"]].copy().assign(complete=good, active=b.active)
    for key, actual, j in [("touch", touch, 0), ("first", first, 1)]:
        for col, h in enumerate(H):
            events[key + str(h)] = np.where(good, actual[:, col], np.nan)
        for method, both in pred.items():
            p = both[j]
            if p is None:
                continue
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            assert (np.diff(p, axis=1) >= 0).all()
            if j == 1:
                assert (p <= both[0]).all()
            for col, h in enumerate(H):
                events[key + "_" + method + str(h)] = p[:, col]
    trading = []
    base = Fills(b).schedule()
    slow = Fills(b, 2, 2).schedule(20, 4)
    for method in ("learned", "normal", "student", "ou", "fixed10"):
        if method == "fixed10":
            limit = np.full(len(f), 10)
        else:
            x = pred[method][0]
            limit = np.select([x[:, 0] >= 0.4, x[:, 1] >= 0.4], [5, 10], default=20)
        if method == "learned":
            np.testing.assert_array_equal(limit, f.deadline)
        use = replace(b, signals=f.assign(deadline=limit))
        for case, acct, prev in [
            ("standard", Fills(use).schedule(), base),
            ("joint", Fills(use, 2, 2).schedule(20, 4), slow),
        ]:
            np.testing.assert_array_equal(acct.sizes > 0, prev.sizes > 0)
            if method == "learned":
                np.testing.assert_allclose(acct.daily, prev.daily, atol=1e-12)
            held = acct.sizes > 0
            trading.append(
                dict(
                    group=b.name,
                    case=case,
                    method=method,
                    trades=int(held.sum()),
                    **{"limit" + str(h): int((held & (limit == h)).sum()) for h in H},
                    mean_days=(acct.fills.end[held] - acct.fills.entry).mean(),
                    total=acct.stats["total"],
                    change=acct.stats["total"] - prev.stats["total"],
                )
            )
    exits = []
    for how in ("target", "stop", "timeout", "gap"):
        mask = (base.sizes > 0) & (base.fills.reason == how)
        exits.append(
            dict(
                group=b.name,
                reason=how,
                trades=mask.sum(),
                wins=(mask & (base.net > 0)).sum(),
                first_close=(mask & (base.fills.trigger_day == 1)).sum(),
                net_contribution=base.sizes[mask] @ base.net[mask],
                available20=(mask & good).sum(),
                touch20=(mask & good & touch[:, -1]).sum(),
            )
        )
    np.testing.assert_allclose(
        sum(r["net_contribution"] for r in exits), base.stats["total"], atol=1e-12
    )
    print("Scored", b.name, flush=True)
    return events, trading, exits


def errors(x, key, method):
    p = x[[key + "_" + method + str(h) for h in H]].to_numpy()
    y = x[[key + str(h) for h in H]].to_numpy()
    return (p - y) ** 2, p, y


def scores(group, data):
    x = data[data.complete]
    for key in ("touch", "first"):
        for method in ("learned", "ou", "normal", "student", "normal2", "student2"):
            if key == "first" and method == "learned":
                continue
            diff, p, y = errors(x, key, method)
            row = dict(
                group=group,
                outcome=key,
                method=method,
                signals=len(data),
                complete=len(x),
                error=diff.mean(),
            )
            for i, h in enumerate(H):
                row["error" + str(h)] = diff[:, i].mean()
                row["p" + str(h)] = p[:, i].mean()
                row["hit" + str(h)] = y[:, i].mean()
            yield row


def comparisons(bands, quarters, draws=30000):
    x = bands[bands.complete]
    losses = pd.DataFrame({"quarter": x.quarter, "n": 1})
    for j, (key, a, b) in enumerate(PAIRS):
        losses[j] = (errors(x, key, a)[0] - errors(x, key, b)[0]).mean(axis=1)
    q = losses.groupby("quarter").sum().reindex(quarters, fill_value=0).to_numpy()
    assert len(q) == 80 and q[:, 0].sum() == len(x)
    for size in (4, 8):
        blocks = sum(np.roll(q, -j, axis=0) for j in range(size))
        rng = np.random.default_rng(481215 + size)
        z = blocks[rng.integers(0, len(q), size=(draws, len(q) // size))].sum(axis=1)
        assert z[:, 0].min() > 0
        for j, (key, a, b) in enumerate(PAIRS):
            v = z[:, j + 1] / z[:, 0]
            lo, hi = np.quantile(v, [0.025 / len(PAIRS), 1 - 0.025 / len(PAIRS)])
            yield dict(
                outcome=key,
                baseline=a,
                comparison=b,
                block=size,
                draws=draws,
                advantage=losses[j].mean(),
                adjusted_low=lo,
                adjusted_high=hi,
            )


def run():
    books = load()
    events, trade, exits = [], [], []
    for b in books.values():
        e, t, s = evaluate(b)
        events.append(e)
        trade.extend(t)
        exits.extend(s)
    full = pd.concat(events, ignore_index=True)
    merged = full[full.book.isin(["band1", "band2"])]
    scoring = list(scores("combined", merged))
    for name, x in full.groupby("book"):
        scoring.extend(scores(name, x))
    summary = pd.DataFrame(scoring)
    baseline = pd.read_csv(IN / "benchmark_timing.csv")
    for window, name in [("1985-2004", "prior"), ("2005-2024", "reference")]:
        ref = baseline[baseline.window == window].set_index("method")
        columns = ref.columns[2:]
        z = summary[(summary.group == name) & (summary.outcome == "touch")].set_index("method")
        np.testing.assert_allclose(z.loc[ref.index, columns], ref[columns], atol=1e-11, rtol=1e-11)
    tests = pd.DataFrame(comparisons(merged, books["band1"].quarters))
    full.to_csv(OUT / "passage.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(OUT / "timing.csv", index=False)
    tests.to_csv(OUT / "timing_intervals.csv", index=False)
    pd.DataFrame(trade).to_csv(OUT / "deadlines.csv", index=False)
    pd.DataFrame(exits).to_csv(OUT / "exits.csv", index=False)
    print("Confirmed the earlier estimates. Complete new events", int(merged.complete.sum()))


if __name__ == "__main__":
    run()
