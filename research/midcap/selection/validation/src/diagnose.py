"""Additional descriptive checks from DIAGNOSTICS.md, separate from the four tests."""

import numpy as np
import pandas as pd
from study import IN, OUT, load, Fills

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]


def hac(y, x, lags=63):
    """Least squares with intercept and a Bartlett sandwich on ordered daily scores."""
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    k = design.shape[1]
    assert n > k and n > lags and np.isfinite(design).all() and np.isfinite(y).all()
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    assert rank == k
    resid = y - design @ beta
    score = design * resid[:, None]
    meat = score.T @ score
    for j in range(1, lags + 1):
        off = score[j:].T @ score[:-j]
        meat += (1 - j / (lags + 1)) * (off + off.T)
    inv = np.linalg.inv(design.T @ design)
    cov = n / (n - k) * (inv @ meat @ inv)
    return beta, cov, 1.0 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


def exposures(name, case, ret, gross, factors):
    assert ret.index.equals(gross.index)
    # Shift across the whole trading calendar, before joining on published factor dates.
    prior = gross.shift(fill_value=0.0)
    dates = ret.index.intersection(factors.index)
    assert dates.equals(ret.index[ret.index <= factors.index.max()])
    y = ret.loc[dates].to_numpy()
    raw = factors.loc[dates, FACTORS].to_numpy()
    for method in ["unconditional", "prior_exposure"]:
        x = raw if method == "unconditional" else raw * prior.loc[dates].to_numpy()[:, None]
        beta, cov, r2 = hac(y, x)
        alpha, se = beta[0] * 252, np.sqrt(cov[0, 0]) * 252
        yield dict(
            group=name,
            case=case,
            method=method,
            first=dates[0],
            last=dates[-1],
            included=len(dates),
            omitted=len(ret) - len(dates),
            annual=y.mean() * 252,
            annual_alpha=alpha,
            annual_se=se,
            low=alpha - 1.95996398454 * se,
            high=alpha + 1.95996398454 * se,
            r_squared=r2,
            **dict(zip(FACTORS, beta[1:], strict=True)),
        )


def season(book, seed, n=10000):
    # No other sample qualifies for this whole-year control.
    q = book.quarters
    assert len(q) == 80 and q[0].quarter == 1 and q[-1].quarter == 4
    days = book.days
    marks = book.triggers
    timing = days.get_indexer(marks) - days.get_indexer(q)
    timing[marks.isna()] = 999
    rng = np.random.default_rng(seed)
    rows = np.zeros((n, len(q)), dtype=int)
    for first in range(0, len(q), 20):
        for i in range(4):
            idx = np.arange(first + i, first + 20, 4)
            assert (q[idx].quarter == i + 1).all()
            rows[:, idx] = timing[idx][np.argsort(rng.random((n, len(idx))), axis=1)]
    rotations = np.stack([np.roll(timing, j) for j in range(0, len(q), 4)])
    f = Fills(book).schedule()
    offset = book.at - days.get_indexer(book.signals.quarter)
    actual = book.active & f.fills.filled
    observed = f.net[actual].mean()
    for kind, perm in [("year_rotation", rotations), ("same_quarter", rows)]:
        assert np.all(np.sort(perm, axis=1) == np.sort(timing))
        value = np.zeros(len(perm))
        count = np.zeros(len(perm), int)
        for i, date in enumerate(q):
            select = book.signals.quarter.eq(date).to_numpy() & f.fills.filled
            take = offset[select][None, :] > perm[:, i, None]
            value += take @ f.net[select]
            count += take.sum(axis=1)
        assert count.min() > 0
        mean = value / count
        if kind == "year_rotation":
            assert abs(mean[0] - observed) < 1e-12 and count[0] == actual.sum()
        beat = (mean >= observed - 1.0e-14).sum()
        yield dict(
            group=book.name,
            method=kind,
            draws=len(perm),
            observed=observed,
            observed_trades=actual.sum(),
            mean=mean.mean(),
            mean_count=count.mean(),
            low=np.quantile(mean, 0.025),
            high=np.quantile(mean, 0.975),
            matches=beat,
            equal_or_better=beat / len(perm),
        )


def run():
    factors = pd.read_csv(IN / "factors.csv.gz", index_col="date", parse_dates=["date"])
    assert factors.index.is_unique and factors.index.is_monotonic_increasing
    daily = pd.read_csv(OUT / "daily.csv.gz", index_col="date", parse_dates=["date"])
    combined = pd.read_csv(OUT / "combined.csv.gz", index_col="date", parse_dates=["date"])
    bets, rotations = [], []
    for i, (name, b) in enumerate(load().items()):
        d = daily[daily.group == name]
        assert d.index.equals(b.days)
        for case in ("standard", "joint"):
            bets.extend(exposures(name, case, d[case], d[case + "_gross"], factors))
        if name in ("prior", "reference", "band1", "band2"):
            rotations.extend(season(b, 781391 + i))
    for case in ("standard", "joint"):
        bets.extend(
            exposures("combined", case, combined[case + "_r"], combined[case + "_x"], factors)
        )
    pd.DataFrame(bets).to_csv(OUT / "exposures.csv", index=False)
    pd.DataFrame(rotations).to_csv(OUT / "season.csv", index=False)
    print("Factor fits", len(bets), "calendar controls", len(rotations))


if __name__ == "__main__":
    run()
