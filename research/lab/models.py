"""Causal return hedge and discrete competing-risk forecasts."""

import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
from audit import check

BINS = np.array([1, 5, 10, 20])
WIDTH = np.diff(np.r_[0, BINS])
HORIZONS = BINS[1:]
Q = 0.15**2 / 252


def ols(r):
    y, x = r.transpose(2, 0, 1)
    xx = (x * x).sum(1)
    check((xx > 0).all(), "Zero hedge variation")
    slope = (x * y).sum(1) / xx
    mse = np.maximum(((y - slope[:, None] * x) ** 2).mean(1), 1.0e-12)
    return slope, mse / xx, mse


def update(state, obs):
    b, p, v = state
    y, x = obs.T
    pred = p + Q
    gain = pred * x / (x * x * pred + v)
    return b + gain * (y - b * x), (1 - gain * x) ** 2 * pred + v * gain**2, v


def estimate(history):
    r = history.astype(float)
    check(
        r.shape[1:] == (252, 2) and np.isfinite(r).all() and (r > -1).all(),
        "Bad return data",
    )
    state = ols(r[:, :63])
    for row in r[:, 63:].transpose(1, 0, 2):
        state = update(state, row)
    return np.clip(ols(r)[0], 0.25, 2), state


def regimes(history):
    def corr(r):
        a, b = (r - r.mean(1, keepdims=True)).transpose(2, 0, 1)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        check((den > 0).all(), "Undefined correlation")
        return (a * b).sum(1) / den

    def rms(r):
        return np.sqrt(np.mean(r * r, axis=(1, 2)))

    r = history.astype(float)
    return corr(r[:, -63:]) - corr(r[:, :-63]) <= -0.25, rms(r[:, -21:]) >= 1.5 * rms(
        r[:, :-21]
    )


def observed(path):
    return (
        np.isfinite(path).all(2)
        & (path[:, :, :2] > -1).all(2)
        & (path[:, :, 2:] != 0).all(2)
    )


def outcomes(path, gap):
    """At-risk days by bin, first-event indicators and observable labels by horizon."""
    valid = np.logical_and.accumulate(observed(path[:, :20]), axis=1)
    log = np.log1p(np.where(valid[:, :, None], path[:, :20, :2], 0))
    move = np.cumsum(log[:, :, 0] - log[:, :, 1], axis=1) / np.abs(gap[:, None])
    hit = valid & (np.abs(move) >= 0.5)
    day = np.arange(1, 21)
    before = valid & (day <= np.where(hit, day, 21).min(1)[:, None])
    win = before & hit & (move > 0)
    lose = before & hit & (move < 0)

    def counts(values):
        return np.add.reduceat(values.astype(float), np.r_[0, BINS[:-1]], axis=1)

    risk = counts(before)
    events = np.stack([counts(win), counts(lose)], axis=2)
    first = events.cumsum(1)[:, 1:]
    labels = np.dstack([first, 1 - first.sum(2)])
    known = valid[:, HORIZONS - 1] | (first.sum(2) > 0)
    labels[~known] = np.nan
    return risk, events, labels


def objective(flat, x, risk, event):
    """Negative per-session penalized log likelihood and analytic gradient."""
    w = flat.reshape(-1, 2)
    logit = w[None, :4, :] + (x @ w[4:])[:, None, :]
    norm = np.logaddexp(0, np.logaddexp(logit[:, :, 0], logit[:, :, 1]))
    n = risk.sum()
    loss = ((risk * norm).sum() - (event * logit).sum()) / n + 0.0025 * np.square(
        w[4:]
    ).sum()
    g = (risk[:, :, None] * np.exp(logit - norm[:, :, None]) - event) / n
    grad = np.vstack([g.sum(0), x.T @ g.sum(1) + 0.005 * w[4:]])
    return loss, grad.ravel()


def fit(x, risk, events):
    mean = x.mean(0)
    sd = x.std(0)
    scale = np.where(sd > 1e-12, sd, 1.0)
    z = np.clip((x - mean) / scale, -5, 5)
    count = events.sum(0)
    survived = risk.sum(0) - count.sum(1)
    check(
        (count > 0).all() and (survived > 0).all(), "Insufficient training observations"
    )
    init = np.vstack([np.log(count / survived[:, None]), np.zeros((x.shape[1], 2))])
    result = minimize(
        objective,
        init.ravel(),
        args=(z, risk, events),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-9, ftol=1e-13, maxiter=500),
    )
    check(result.success and abs(result.jac).max() < 1e-6, "Fit failed")
    return dict(
        mean=mean,
        scale=scale,
        weights=result.x.reshape(-1, 2),
        frequency=count / risk.sum(0)[:, None],
    )


def cumulative(prob):
    """Conditional event probabilities per interval to cumulative incidence."""
    alive = np.cumprod(1 - prob.sum(2), axis=1)
    start = np.column_stack([np.ones(len(prob)), alive[:, :-1]])
    return np.dstack([(prob * start[:, :, None]).cumsum(1), alive])


def daily_model(hazard):
    # Sum the geometric series over observed days within each bin.
    p = hazard.sum(2)
    multiplier = sum(np.where(i < WIDTH, (1 - p) ** i, 0) for i in range(10))
    return cumulative(hazard * multiplier[:, :, None])[:, 1:]


def probabilities(logit):
    return softmax(
        np.concatenate([logit, np.zeros_like(logit[..., :1])], axis=-1), axis=-1
    )[..., :2]


def predict(model, x):
    w = model["weights"]
    z = np.clip((x - model["mean"]) / model["scale"], -5, 5)
    hazard = probabilities(w[None, :4, :] + (z @ w[4:])[:, None, :])
    base = np.broadcast_to(model["frequency"], hazard.shape)
    return daily_model(hazard), daily_model(base)


def earlier(model, x):
    z = np.column_stack(
        [np.ones(len(x)), np.clip((x - model["mean"]) / model["scale"], -6, 6)]
    )
    return cumulative(
        probabilities(np.stack([z @ np.asarray(w) for w in model["weights"]], axis=1))
    )
