"""Only review-time data enter diagnostics. Keep forward cash flows separate."""

import numpy as np
import pandas as pd
from source import require

BASE = ["distance", "speed", "deviation", "risk", "progress", "direction"]
FULL = BASE + [
    "correlation",
    "corr_change",
    "vol_ratio",
    "market_stress",
    "common",
    "sensitivity",
    "slope_change",
    "break_flag",
    "stress",
]
SCENARIOS = {
    "normal": (1, 0.001, 0.02),
    "double": (1, 0.002, 0.04),
    "late": (2, 0.001, 0.02),
    "joint": (2, 0.002, 0.04),
}


def valid(mark):
    return (
        np.isfinite(mark).all(-1)
        & (mark[..., :2] > -1).all(-1)
        & (mark[..., 2:] > 0).all(-1)
    )


def calibrate(x, y):
    """Slope, ordinary regression standard error and Pearson correlation."""
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    xx = np.maximum(np.sum(a * a, 1), 1e-15)
    yy = np.maximum(np.sum(b * b, 1), 1e-15)
    xy = np.sum(a * b, 1)
    beta = xy / xx
    se2 = np.maximum(yy - xy * beta, 0) / ((x.shape[1] - 2) * xx)
    return beta, se2, xy / np.sqrt(xx * yy)


def review(hist, market, first, at_signal=False):
    """252 sessions through signal, 252 market observations through review, review mark only."""
    n = len(hist)
    require(
        hist.shape == (n, 252, 2)
        and market.shape == (n, 252)
        and first.shape == (n, 4),
        "Review input shape",
    )
    require(
        np.isfinite(hist).all() and (hist > -1).all() and np.isfinite(market).all(),
        "Bad review history",
    )
    log = np.log1p(hist)
    delta = log[:, :, 0] - log[:, :, 1]
    level = delta.cumsum(1)
    b, _, _ = calibrate(level[:, :-1], delta[:, 1:])
    theta = -b
    require((theta > 0).all(), "No reversion")
    lag = level[:, :-1]
    residual = delta[:, 1:] + theta[:, None] * lag
    noise = np.maximum(residual.std(1, ddof=2), 1e-10)
    gap = residual.mean(1) / theta - level[:, -1]
    require((gap > 0).all(), "Expected laggard first")
    good = valid(first)
    close = np.log1p(np.where(good[:, None], first[:, :2], 0))
    progress = (close[:, 0] - close[:, 1]) / gap
    r = np.concatenate([log[:, 1:], close[:, None, :]], axis=1)
    if at_signal:
        np.testing.assert_array_equal(hist[:, -1], first[:, :2])
        r = log
        progress = np.zeros(n)
    y, x = r.transpose(2, 0, 1)
    _, _, short = calibrate(x[:, -63:], y[:, -63:])
    _, _, old = calibrate(x[:, :-63], y[:, :-63])
    slope, var, _ = calibrate(x[:, -21:], y[:, -21:])
    earlier, old_var, _ = calibrate(x[:, :-21], y[:, :-21])
    shift = (slope - earlier) / np.sqrt(np.maximum(var + old_var, 1.0e-12))
    broken = (short - old <= -0.25) | (abs(shift) > 3)
    ratio = np.sqrt(
        np.mean(r[:, -21:] ** 2, (1, 2))
        / np.maximum(np.mean(r[:, :-21] ** 2, (1, 2)), 1e-14)
    )
    by = calibrate(market[:, -126:], y[:, -126:])[0]
    bx = calibrate(market[:, -126:], x[:, -126:])[0]
    vol = (y[:, -63:] - x[:, -63:]).std(1, ddof=1) / 2
    f = pd.DataFrame(
        dict(
            gap=gap,
            distance=np.log(gap / noise),
            speed=np.log(theta),
            deviation=gap * np.sqrt(2 * theta) / noise,
            risk=vol,
            progress=progress,
            jump=-delta[:, -1] / noise,
            direction=-delta[:, -5:].sum(1) / (np.sqrt(5) * noise),
            correlation=short,
            corr_change=short - old,
            vol_ratio=ratio,
            market_stress=market[:, -21:].std(1)
            / np.maximum(market[:, :-21].std(1), 1e-8),
            common=close.mean(1),
            sensitivity=by - bx,
            slope_change=shift,
            break_flag=broken,
            stress=ratio >= 1.5,
            beta_long=by,
            beta_short=bx,
            price_long=first[:, 2],
            price_short=first[:, 3],
            valid=good,
            eligible=good & (abs(progress) < 0.5),
        )
    )
    require(np.isfinite(f[FULL].to_numpy(float)).all(), "Nonfinite features")
    return f


def label(path, holding=4):
    """Net on one dollar at entry. Missing entry cancels, missing held leg is penalized."""
    lag, fee, rate = SCENARIOS["normal"]
    filled = valid(path[:, lag])
    pos = np.full((len(path), 2), 0.5)
    active = filled.copy()
    net = -filled.astype(float) * fee
    for i in range(lag + 1, lag + holding + 1):
        row = path[:, i]
        good = (
            np.isfinite(row[:, :2])
            & (row[:, :2] > -1)
            & np.isfinite(row[:, 2:])
            & (row[:, 2:] > 0)
        )
        move = np.where(good, row[:, :2], [-0.30, 0.30]) * pos
        net += active * (move[:, 0] - move[:, 1] - pos[:, 1] * rate / 252)
        pos += move * active[:, None]
        leave = active & ((i == lag + holding) | ~good.all(1))
        net -= fee * pos.sum(1) * leave
        active[leave] = False
    return net


def fit(f, y, days, columns):
    x = f[columns].to_numpy(float)
    weight = 1 / np.sqrt(days.groupby(days).transform("size").to_numpy())
    weight /= weight.sum()
    mu = weight @ x
    sd = np.sqrt(np.maximum(weight @ ((x - mu) ** 2), 1e-12))
    z = np.column_stack([np.ones(len(x)), np.clip((x - mu) / sd, -5, 5)])
    A = z.T * weight
    w = np.linalg.solve(
        A @ z + np.diag([0] + [0.5] * len(columns)), A @ np.clip(y, -0.10, 0.10)
    )
    return dict(inputs=columns, center=mu.tolist(), scale=sd.tolist(), coef=w.tolist())


def score(model, f):
    x = f[model["inputs"]].to_numpy(float)
    z = np.clip((x - model["center"]) / model["scale"], -5, 5)
    return model["coef"][0] + z @ model["coef"][1:]


def split(t, d, year):
    yr = min(year, 2025)
    cutoff = d[d < pd.Timestamp(yr, 1, 1)][-5]
    train = (
        t.book.eq("rank")
        & t.signal.ge(pd.Timestamp(yr - 15, 1, 1))
        & t.mature.lt(cutoff)
        & t.eligible
    )
    test = t.primary & t.signal.dt.year.eq(year)
    require(
        train.sum() >= 250
        and test.any()
        and t.mature[train].max() < t.signal[test].min(),
        "Invalid chronological split",
    )
    return train, test, cutoff


def walk(f, h, m, p, d):
    feat = review(h, m, p[:, 0])
    np.testing.assert_allclose(feat.gap, abs(f.gap), atol=1e-10)
    np.testing.assert_allclose(feat.deviation, f.abs_z, atol=1e-10)
    np.testing.assert_allclose(feat.speed, f.speed, atol=1e-10)
    t = pd.concat([f.drop(columns=["gap", "abs_z", "speed"]), feat], axis=1)
    y = label(p)
    models, folds = {}, []
    for year in range(2005, 2027):
        train, test, cut = split(t, d, year)
        models[year] = {}
        for name, fields in [("constant", []), ("simple", BASE), ("full", FULL)]:
            model = fit(t[train], y[train], t.signal[train], fields)
            t.loc[test, name] = score(model, t[test])
            models[year][name] = model
        folds.append(
            dict(
                year=year,
                training=train.sum(),
                first=t.signal[train].min(),
                mature=t.mature[train].max(),
                cutoff=cut,
                first_test=t.signal[test].min(),
                signals=test.sum(),
                eligible=t.eligible[test].sum(),
            )
        )
    require(models[2025] == models[2026], "Frozen coefficients changed")
    test = t.primary & t.signal.dt.year.ge(2005)
    require(
        t.loc[test, "full"].notna().all() and test.sum() == 4545, "Missing predictions"
    )
    t["outcome"] = y
    return t[test], models, pd.DataFrame(folds)
