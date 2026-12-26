"""Trailing signal calculations based on the prior rank study with cross-group pairing."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

FEATURES = [
    "log_distance",
    "speed",
    "abs_z",
    "sigma",
    "recent_risk",
    "direction1",
    "direction5",
    "direction20",
    "direction63",
    "direction126",
    "jump",
    "correlation",
    "short_corr",
    "asymmetry",
    "autocorr",
    "slope_ratio",
    "range_position",
]


def corr(x, y):
    a = x - x.mean()
    b = y - y.mean()
    return float((a @ b) / np.sqrt(max(1.0e-35, a @ a * (b @ b))))


def pairs(ret, price, names, upper=None):
    assert len(ret) == len(price) == 252
    keep = (
        ((price > 0).mean(axis=0) >= 0.95)
        & (price[-1] >= 5)
        & np.isfinite(ret).all(axis=0)
        & (ret > -1).all(axis=0)
    )
    good = np.where(keep)[0]
    if len(good) < 2:
        return [], len(good), 0
    r = np.log1p(ret[:, good].astype(float))

    def covariance(x):
        x = x - x.mean(axis=0)
        cv = x.T @ x / (len(x) - 1)
        sd = np.sqrt(np.maximum(cv.diagonal(), 1.0e-18))
        return cv / (sd[:, None] * sd), cv

    weak = np.minimum(covariance(r[:126])[0], covariance(r[126:])[0])
    _, cov = covariance(r)
    var = cov.diagonal()
    slope = cov / np.maximum(var, 1.0e-18)
    spread_var = var[:, None] + var - 2 * cov
    i, j = np.where(
        np.triu((weak >= 0.35) & (slope >= 0.5) & (slope <= 2.0) & (spread_var >= 0.002**2), k=1)
    )
    out = []
    used = set()
    for n in np.lexsort((names[good[j]], names[good[i]], -weak[i, j])):
        a = good[i[n]]
        b = good[j[n]]
        if upper is not None and ((names[a] in upper) == (names[b] in upper)):
            continue
        if a in used or b in used:
            continue
        out.append((a, b, float(weak[i[n], j[n]])))
        used.update((a, b))
        if len(out) == 80:
            break
    return out, len(good), len(i)


def rolling(spread):
    x = sliding_window_view(spread, 252, axis=0)
    lag = x[..., :-1]
    delta = np.diff(x, axis=-1)
    c = lag.mean(axis=-1)
    d = delta.mean(axis=-1)
    u = lag - c[..., None]
    v = delta - d[..., None]
    theta = -(u * v).sum(axis=-1) / np.maximum((u * u).sum(axis=-1), 1e-18)
    sigma = np.sqrt(np.sum((v + theta[..., None] * u) ** 2, axis=-1) / 249)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = c + d / theta
        z = (x[..., -1] - mu) * np.sqrt(2 * theta) / sigma
        hl = np.log(2) / theta
    return mu, sigma, theta, z, hl


def features(a, b, theta, sigma, z, gap, beta=1.0):
    # a, b are the trailing daily log returns of each leg. The historical signal can use its own hedge.
    v = a - beta * b
    sign = np.sign(gap)
    x = np.cumsum(v)
    rng = max(x.max() - x.min(), 1.0e-10)
    s1 = a.std()
    s2 = abs(beta) * b.std()
    f = dict(
        log_distance=np.log(abs(gap) / sigma),
        speed=np.log(theta),
        abs_z=abs(z),
        sigma=np.log(sigma),
        recent_risk=v[-20:].std() / sigma,
        jump=np.max(abs(v[-10:])) / sigma,
        correlation=corr(a, b),
        short_corr=corr(a[-42:], b[-42:]),
        asymmetry=sign * (s1 - s2) / max(s1 + s2, 1e-10),
        autocorr=corr(v[1:], v[:-1]),
        slope_ratio=v[-126:].std() / max(v.std(), 1e-12),
        range_position=sign * ((x[-1] - x.min()) / rng - 0.5),
    )
    for h in (1, 5, 20, 63, 126):
        f["direction" + str(h)] = sign * v[-h:].sum() / (sigma * np.sqrt(h))
    return f


CONTEXT = [
    "momentum",
    "path_efficiency",
    "one_day_share",
    "jump5",
    "trend_strength",
    "resid1",
    "resid5",
    "resid21",
    "peer_agreement",
    "peer_vol",
    "market_vol",
    "market_change",
    "market_stress",
    "basket_dispersion",
    "downside",
    "vol_balance",
    "weak_corr",
]


def all_edges(r, p, names, upper=None):
    """Use quarter-start peers and disjoint candidate pairs."""
    selected, count, _ = pairs(r[:252], p[:252], names, upper)
    first = len(selected)
    valid = (
        ((p[:252] > 0).mean(axis=0) >= 0.95)
        & (p[251] >= 5)
        & np.isfinite(r[:252]).all(axis=0)
        & (r[:252] > -1).all(axis=0)
    )
    ix = np.flatnonzero(valid)
    assert len(ix) == count
    if not first:
        return [], first, None
    x = np.log1p(r[:252, ix])

    def stats(u):
        z = u - u.mean(axis=0)
        v = z.T @ z / (len(z) - 1)
        sd = np.sqrt(np.maximum(v.diagonal(), 1.0e-18))
        return v / (sd[:, None] * sd), v

    corr, cv = stats(x)
    mat = np.full((len(names), len(names)), -np.inf)
    mat[np.ix_(ix, ix)] = corr
    np.fill_diagonal(mat, -np.inf)
    peers = np.argsort(-mat, axis=1, kind="stable")[:, :11]
    assert len(ix) >= 12
    return selected, first, (peers, ix)


def extra_features(history, a, b, peers, market, breadth, gap, scale, weak):
    """Past log returns in long-minus-short orientation. Peer sets are fixed at formation."""
    long, short = (a, b) if gap < 0 else (b, a)
    lag = history[:, long]
    lead = history[:, short]
    v = lag - lead
    older = v[:-21]
    old_risk = max(1e-8, older.std())

    def basket(j, exclude):
        group = peers[j][peers[j] != exclude][:10]
        assert len(group) == 10 and j not in group and exclude not in group
        return history[:, group].mean(axis=1)

    benchmark = basket(long, short) - basket(short, long)
    residual = v - benchmark
    res_vol = max(residual.std(), 1.0e-8)
    mvol = max(market.std(), 1.0e-8)
    d5 = v[-5:]
    return dict(
        momentum=older.sum() / (np.sqrt(len(older)) * old_risk),
        path_efficiency=older.sum() / max(abs(older).sum(), 1e-8),
        one_day_share=-v[-1] / max(abs(gap), 1e-8),
        jump5=max(abs(d5)) / scale,
        trend_strength=np.mean(older > 0) - 0.5,
        resid1=residual[-1] / res_vol,
        resid5=residual[-5:].sum() / (res_vol * np.sqrt(5)),
        resid21=residual[-21:].sum() / (res_vol * np.sqrt(21)),
        peer_agreement=benchmark[-5:].sum() / (scale * np.sqrt(5)),
        peer_vol=res_vol / scale,
        market_vol=np.log(mvol),
        market_change=market[-20:].sum() / (mvol * np.sqrt(20)),
        market_stress=market[-20:].std() / mvol,
        basket_dispersion=breadth[-1] / max(breadth.mean(), 1.0e-8),
        downside=np.sqrt((np.minimum(v[-63:], 0) ** 2).mean()) / scale,
        vol_balance=np.log(max(lag.std(), 1.0e-8) / max(lead.std(), 1.0e-8)),
        weak_corr=weak,
    )


def form(dates, names, r, p, book, upper=None, through=None):
    """All features use data through t. The following path is held apart."""
    order = np.argsort(names)
    names = names[order]
    r = r[:, order].astype(float)
    p = p[:, order].astype(float)
    pairs_new, core, ctx = all_edges(r, p, names, upper)
    diag = dict(
        book=book,
        start=dates[252],
        end=dates[-1],
        members=len(names),
        core=core,
    )
    if not core:
        return [], [], diag
    peers, valid_ids = ctx
    ix, jx, weak = map(np.asarray, zip(*pairs_new))
    good = np.isfinite(r) & (r > -1)
    lr = np.log1p(np.where(good, r, 0.0))
    mkt = lr[:, valid_ids].mean(axis=1)
    dispersion = lr[:, valid_ids].std(axis=1)
    dr = lr[:, ix] - lr[:, jx]
    spread = dr.cumsum(axis=0)
    _, vol, theta, z, hl = rolling(spread)
    good[252:] &= np.isfinite(p[252:]) & (p[252:] != 0)
    ok = np.logical_and.accumulate(good[:, ix] & good[:, jx], axis=0)
    rows = []
    paths = []
    last = (
        len(dates) - 22
        if through is None
        else dates.searchsorted(pd.Timestamp(through), side="right")
    )

    if through is not None and last < 253:
        return [], [], diag
    hits = (
        (abs(z[:-1]) < 2) & (abs(z[1:]) > 2) & (abs(z[1:]) < 3.5) & (hl[1:] >= 2) & (hl[1:] <= 60)
    )
    yes = hits[: last - 252] & ok[252:last] & (p[252:last, ix] > 0) & (p[252:last, jx] > 0)
    prev = np.full(core, -1000)
    for dt, k in zip(*np.where(yes), strict=True):
        t = dt + 252
        if t - prev[k] < 22:
            continue
        prev[k] = t
        a, b = ix[k], jx[k]
        u = t - 251
        sigma = vol[u, k]
        gap = z[u, k] * sigma / np.sqrt(2 * theta[u, k])
        h = lr[t - 251 : t + 1]
        more = features(h[:, a], h[:, b], theta[u, k], sigma, z[u, k], gap)
        more.update(
            extra_features(
                h,
                a,
                b,
                peers,
                mkt[t - 251 : t + 1],
                dispersion[t - 251 : t + 1],
                gap,
                sigma,
                weak[k],
            )
        )
        row = dict(
            book=book,
            quarter=dates[252],
            signal=dates[t],
            rank=k + 1,
            primary=True,
            id_a=names[a],
            id_b=names[b],
            gap=gap,
            innovation=sigma,
            mature=dates[t + 22] if t + 22 < len(dates) else pd.NaT,
            **more,
        )
        rows.append(row)
        if through is None:
            legs = [a, b] if gap < 0 else [b, a]
            paths.append(np.column_stack((r[t + 1 : t + 23, legs], p[t + 1 : t + 23, legs])))
    return rows, paths, diag
