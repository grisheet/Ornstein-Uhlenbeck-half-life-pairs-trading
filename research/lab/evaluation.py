"""Chronological estimation and paired inference with aligned quarter draws."""

import numpy as np
import pandas as pd
from audit import check
from models import HORIZONS, fit, predict, earlier, observed, outcomes, regimes
from prepare import FEATURES

LABELS = ("target", "stop", "unresolved")
ENDPOINTS = (
    "hedge_vs_ols",
    "timing_vs_frequency",
    "timing_vs_earlier",
    "annual_net",
    "annual_vs_equal",
    "annual_stress",
)


def split(t, calendar, year):
    start = pd.Timestamp(year, 1, 1)
    cutoff = calendar[calendar < start][-5]
    train = (
        t.book.eq("rank")
        & t.signal.ge(pd.Timestamp(year - 15, 1, 1))
        & t.mature.lt(cutoff)
    )
    test = t.primary & t.signal.dt.year.eq(year)
    check(
        not (test & train).any() and t.mature[train].max() < t.signal[test].min(),
        "Overlap",
    )
    return train.to_numpy(), test.to_numpy(), cutoff


def forecast(t, calendar, hist, path, ols, state, old, previous):
    risk, events, labels = outcomes(path, t.gap.to_numpy())
    drop, stress = regimes(hist)
    beta = np.clip(state[0], 0.25, 2)
    x = np.column_stack([t[FEATURES].to_numpy(), drop, stress, beta])
    check(np.isfinite(x).all(), "Incomplete features")
    original = t[old["features"]].to_numpy()
    frames, folds, models = [], [], {}
    for year in range(2005, 2025):
        train, test, cut = split(t, calendar, year)
        model = fit(x[train], risk[train], events[train])
        models[year] = {k: v.tolist() for k, v in model.items()}
        folds.append(
            dict(
                year=year,
                train=train.sum(),
                last_mature=t.mature[train].max(),
                embargo=cut,
                first_test=t.signal[test].min(),
                tested=test.sum(),
                days_observed=risk[train].sum(),
            )
        )
        learned, freq = predict(model, x[test])
        direct = earlier(old["years"][str(year)], original[test])
        f = t.loc[test, ["eid", "book", "signal", "quarter"]].copy()
        f["drop"] = drop[test]
        f["stress"] = stress[test]
        f["ols"] = ols[test]
        f["kalman"] = beta[test]
        scored = observed(path[test, :2]).all(1)
        y, x2 = path[test, 1, :2].T
        for key, b in [("equal", 1.0), ("ols", ols[test]), ("kalman", beta[test])]:
            f[key + "_mse"] = np.where(scored, (y - b * x2) ** 2, np.nan)
        truth = labels[test]
        for key, p in [
            ("observed", truth),
            ("hazard", learned),
            ("frequency", freq),
            ("earlier", direct),
        ]:
            if key != "observed":
                check(
                    np.isfinite(p).all()
                    and (p >= -1e-12).all()
                    and (np.diff(p[:, :, :2], axis=1) >= -1e-12).all(),
                    "Invalid incidence",
                )
                np.testing.assert_allclose(p.sum(2), 1, atol=1e-12)
                loss = np.square(truth - p).sum(2)
                f[key + "_loss"] = loss.mean(1)
                for i, h in enumerate(HORIZONS):
                    f[key + "_loss" + str(h)] = loss[:, i]
            for i, h in enumerate(HORIZONS):
                for j, label in enumerate(LABELS):
                    f[key + "_" + label + str(h)] = p[:, i, j]
        frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    check(len(f) == 2034 and f.eid.is_unique, "Incomplete testing")
    # Compare every previously scored rank forecast. Earlier study discarded all
    # incomplete 20-day paths, even when the first barrier was already observed.
    old_score = f.set_index("eid").loc[previous.eid]
    for col in previous.columns[1:]:
        use = previous[col].notna().to_numpy()
        np.testing.assert_allclose(
            old_score[col.replace("model", "earlier")][use],
            previous[col][use],
            atol=1e-11,
            rtol=0,
        )
    return f, pd.DataFrame(folds), models


def diagnostics(f):
    rows, cal = [], []
    for group, t in f.groupby("book"):
        for name, use in [
            ("all", np.ones(len(t), bool)),
            ("drop", t["drop"]),
            ("stress", t.stress),
            ("neither", ~(t["drop"] | t.stress)),
        ]:
            d = t[use]
            cols = [
                "equal_mse",
                "ols_mse",
                "kalman_mse",
                "frequency_loss",
                "earlier_loss",
                "hazard_loss",
            ]
            rows.append(
                dict(
                    group=group,
                    slice=name,
                    signals=len(d),
                    hedge_count=d.ols_mse.count(),
                    timing_count=d.hazard_loss.count(),
                    **d[cols].mean().to_dict(),
                )
            )
        for h in map(str, HORIZONS):
            ok = t[t["hazard_loss" + h].notna()]
            for method in ["frequency", "earlier", "hazard"]:
                row = dict(
                    group=group,
                    horizon=h,
                    method=method,
                    known=len(ok),
                    loss=ok[method + "_loss" + h].mean(),
                )
                for label in LABELS:
                    row[label] = ok["observed_" + label + h].mean()
                    row["predicted_" + label] = ok[method + "_" + label + h].mean()
                cal.append(row)
    return pd.DataFrame(rows), pd.DataFrame(cal)


def blocks(length, n=30000):
    rng = np.random.default_rng(2601 + length)
    starts = rng.integers(0, 80, size=(n, 80 // length))
    return ((starts[:, :, None] + np.arange(length)) % 80).reshape(n, 80)


def quarterly(g, days):
    periods = pd.period_range("2005Q1", "2024Q4", freq="Q")
    diffs = pd.DataFrame(
        dict(
            hedge=g.ols_mse - g.kalman_mse,
            frequency=g.frequency_loss - g.hazard_loss,
            earlier=g.earlier_loss - g.hazard_loss,
        )
    )
    grouped = diffs.groupby(g.signal.dt.to_period("Q"))
    daily = days.pivot(index="date", columns=["case", "method"], values="ret")
    check(not daily.isna().any().any(), "Missing daily return")
    q = daily.groupby(daily.index.to_period("Q")).sum().loc[periods]
    net = q["standard", "rolling"]
    nums = np.column_stack(
        [
            grouped.sum().reindex(periods, fill_value=0),
            net,
            net - q["standard", "equal"],
            q["joint", "rolling"],
        ]
    )
    den = np.column_stack(
        [grouped.count().reindex(periods, fill_value=0), np.full((80, 3), 0.25)]
    )
    return nums, den


def intervals(f, days):
    rows = []
    tail = 0.05 / (2 * len(ENDPOINTS) * 2 * 2)
    for length in (4, 8):
        draw = blocks(length)
        for name, g in f.groupby("book"):
            num, den = quarterly(g, days[days.group == name])
            obs = num.sum(0) / den.sum(0)
            sample = num[draw].sum(1) / den[draw].sum(1)
            check(np.isfinite(sample).all(), "Empty draw")
            lo, hi = np.quantile(sample, [tail, 1 - tail], axis=0)
            for j, metric in enumerate(ENDPOINTS):
                rows.append(
                    dict(
                        group=name,
                        quarters=length,
                        metric=metric,
                        estimate=obs[j],
                        low=lo[j],
                        high=hi[j],
                        positive=lo[j] > 0,
                    )
                )
    return pd.DataFrame(rows)
