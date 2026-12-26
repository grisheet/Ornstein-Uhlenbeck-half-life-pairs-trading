"""Simulate half-gap first-passage probabilities using information known at signal close."""

import numpy as np
import pandas as pd
from accounts import account
from bands import OUT
from forecast import simul
from inference import sums
from replication import windows, reference
from trades import labels

HORIZONS = (5, 10, 20)
METHODS = ["learned", "ou", "walk", "normal", "student", "repeat"]
N = 65536


def chances(distance, ratio, seed=20261224, n=N, normal=True):
    # One set of common standardized shocks. For each path also count its negative.
    assert n > 0 and n % 2 == 0 and len(distance) == len(ratio)
    assert np.isfinite(distance).all() and (distance > 0).all()
    assert np.isfinite(ratio).all() and (ratio >= 0).all()
    rng = np.random.default_rng(seed)
    shock = rng.standard_t(5, (20, n // 2)) * np.sqrt(3 / 5)
    boundary = distance[:, None] * 0.5
    # At day 1 volatility is a fixed blend of recent and long-run variance.
    decay = 0.5 ** (np.arange(20) / 20)
    stdev = np.sqrt(1 + 0.5 * (ratio[:, None] ** 2 - 1) * decay)
    out = np.empty((len(distance), 3))
    for i in range(0, len(distance), 16):
        scale = stdev[i : i + 16]
        cut = boundary[i : i + 16]
        shape = (len(scale), n // 2)
        amount = np.zeros(shape)
        high = amount.copy()
        low = amount.copy()
        tmp = amount.copy()
        for j in range(20):
            np.multiply(scale[:, j, None], shock[j], out=tmp)
            amount += tmp
            np.maximum(high, amount, out=high)
            np.minimum(low, amount, out=low)
            if j + 1 in HORIZONS:
                counts = (high >= cut).sum(axis=1) + (low <= -cut).sum(axis=1)
                out[i : i + len(scale), HORIZONS.index(j + 1)] = counts / n
    assert (np.diff(out, axis=1) >= 0).all()
    if not normal:
        return out
    walk = np.cumsum(rng.standard_normal((20, n // 2)), axis=0)
    norm = []
    for h in HORIZONS:
        high = np.sort(np.r_[walk[:h].max(axis=0), -walk[:h].min(axis=0)])
        norm.append(1 - np.searchsorted(high, distance * 0.5) / n)
    return out, np.column_stack(norm)


def interval(f, ix, loss):
    z = pd.DataFrame(
        dict(
            signal=f.signal,
            n=1,
            learned=loss["learned"] - loss["student"],
            normal=loss["normal"] - loss["student"],
        )
    )
    m = z.groupby("signal").sum().reindex(ix, fill_value=0).to_numpy()
    rows = []
    for k in (63, 126, 252):
        s = sums(m, k, np.random.default_rng(99521 + k), n=30000)
        for j, baseline in enumerate(["learned", "normal"], start=1):
            assert s[:, 0].min() > 0
            effect = s[:, j] / s[:, 0]
            lo, hi = np.quantile(effect, [0.0125, 0.9875])
            rows.append(
                dict(
                    baseline=baseline,
                    block=k,
                    point=m[:, j].sum() / m[:, 0].sum(),
                    adjusted_low=lo,
                    adjusted_high=hi,
                )
            )
    return rows


def run():
    scores = []
    trading = []
    events = []
    for window, book, f, ix, path in windows():
        spec = dict(window=window, group=book)
        true = labels(f, path)
        assert np.array_equal(true.eid, f.eid)
        outcome = true[["hit" + str(h) for h in HORIZONS]].to_numpy()
        use = true.observed20.to_numpy()
        assert np.isfinite(outcome[use]).all()
        distance = abs(f.gap.to_numpy()) / f.innovation.to_numpy()
        ratio = f.recent_risk.to_numpy()
        old = simul(distance, np.exp(f.speed.to_numpy()))
        t, w = chances(distance, ratio)
        predictions = dict(
            learned=f[["p" + str(h) for h in HORIZONS]].to_numpy(),
            ou=old[["ou" + str(h) for h in HORIZONS]].to_numpy(),
            walk=old[["walk" + str(h) for h in HORIZONS]].to_numpy(),
            normal=w,
            student=t,
            repeat=chances(distance, ratio, seed=20261225, normal=False),
        )
        assert list(predictions) == METHODS
        saved = (
            f[["eid", "signal", "id_a", "id_b", "chosen", "deadline"]]
            .copy()
            .assign(**spec, complete=use)
        )
        for j, h in enumerate(HORIZONS):
            saved["hit" + str(h)] = outcome[:, j]
        loss = {}
        for key, p in predictions.items():
            assert np.isfinite(p).all() and (np.diff(p, axis=1) >= -1.0e-12).all()
            diff = (p[use] - outcome[use]) ** 2
            loss[key] = diff.mean(axis=1)
            row = dict(
                **spec,
                method=key,
                signals=len(f),
                complete=int(use.sum()),
                error=loss[key].mean(),
            )
            for j, h in enumerate(HORIZONS):
                saved[key + str(h)] = p[:, j]
                row["error" + str(h)] = diff[:, j].mean()
                row["p" + str(h)] = p[use, j].mean()
                row["hit" + str(h)] = outcome[use, j].mean()
            scores.append(row)
        events.append(saved)
        if book == "rank" and window == "2005-2024":
            pd.DataFrame(interval(f[use], ix, loss)).to_csv(
                OUT / "touch_intervals.csv", index=False
            )
        original, _ = reference(window, book)
        base_ids = None
        for key in ["learned", "student", "normal", "ou", "fixed10"]:
            horizon = (
                np.full(len(f), 10)
                if key == "fixed10"
                else np.select(
                    [predictions[key][:, 0] >= 0.4, predictions[key][:, 1] >= 0.4],
                    [5, 10],
                    default=20,
                )
            )
            if key == "learned":
                np.testing.assert_array_equal(horizon, f.deadline)
            trial = f.assign(deadline=horizon)
            _, orders, stats, _ = account(trial, ix, path, "new")
            if key == "learned":
                np.testing.assert_allclose(stats["total"], original, atol=1.0e-10)
                base_ids = set(orders.eid)
            trading.append(
                dict(
                    **spec,
                    method=key,
                    approvals=stats["approved"],
                    trades=stats["trades"],
                    entry_difference=len(set(orders.eid) ^ base_ids),
                    changed_deadlines=int(((f.deadline != horizon) & f.chosen).sum()),
                    total=stats["total"],
                    difference=stats["total"] - original,
                    drawdown=stats["drawdown"],
                )
            )
        print("Scored", window, book, len(f), flush=True)
    pd.DataFrame(scores).to_csv(OUT / "touch_forecasts.csv", index=False)
    pd.DataFrame(trading).to_csv(OUT / "touch_accounts.csv", index=False)
    pd.concat(events).to_csv(
        OUT / "touch_events.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
