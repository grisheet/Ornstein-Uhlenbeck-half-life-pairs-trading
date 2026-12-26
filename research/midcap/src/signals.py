"""Generate signal-close records and separate future price/quality paths."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from panels import CACHE, OUT

H = (5, 10, 20)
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


def pairs(ret, price, names):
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


def residual_returns(lr, ret, price):
    complete = (
        ((price[:252] > 0).mean(axis=0) >= 0.95)
        & (price[251] >= 5)
        & np.isfinite(ret[:252]).all(axis=0)
        & (ret[:252] > -1).all(axis=0)
    )
    valid = np.where(complete)[0]
    if len(valid) < 6:
        raise ValueError("Insufficient securities to estimate common components")
    x = lr[:, valid]
    sd = np.maximum(1e-8, x[:252].std(axis=0, ddof=1))
    v = x / sd
    z = v[:252] - v[:252].mean(axis=0)
    # Left-singular formulation limits the eigensystem to 252 x 252.
    vals, u = np.linalg.eigh(z @ z.T)
    vec = (z.T @ u[:, -5:]) / np.sqrt(vals[-5:])
    np.testing.assert_allclose(vec.T @ vec, np.eye(5), atol=1e-8)
    out = lr.copy()
    out[:, valid] = (v - (v @ vec) @ vec.T) * sd
    return out


def events(dates, names, r, p, book, adjust=False, cutoff=None):
    # Deterministic orientation before slope screening.
    order = np.argsort(names)
    names = names[order]
    r = r[:, order].astype(float)
    p = p[:, order].astype(float)
    selected, nvalid, possible = pairs(r[:252], p[:252], names)
    diag = dict(
        book=book,
        start=dates[252],
        end=dates[-1],
        members=len(names),
        eligible=nvalid,
        related=possible,
        pairs=len(selected),
    )
    if not selected:
        return [], [], [], diag
    left, right, weak = map(np.asarray, zip(*selected))
    valid = np.isfinite(r) & (r > -1)
    lr = np.log1p(np.where(valid, r, 0.0))
    if adjust:
        # Missing peer returns are zero in the factor proxy. Leg prices still need to exist for execution.
        lr = residual_returns(np.where(np.isfinite(p) & (p != 0), lr, 0.0), r, p)
    spread = (lr[:, left] - lr[:, right]).cumsum(axis=0)
    mu, vol, theta, z, hl = rolling(spread)
    ok = np.logical_and.accumulate((valid[:, left] & valid[:, right]), axis=0)
    # An absent quote during the trading quarter disables further signals.
    # The earlier formation sample has its own 95% positive-print requirement.
    posted = np.isfinite(p[252:]) & (p[252:] != 0)
    ok[252:] &= np.logical_and.accumulate(posted[:, left] & posted[:, right], axis=0)
    records = []
    paths = []
    pair_rows = []
    for j, (a, b, score) in enumerate(selected):
        if adjust and np.std(lr[:252, a] - lr[:252, b], ddof=1) < 0.002:
            continue
        no_earlier_than = 252
        pair_rows.append(
            dict(
                book=book,
                start=dates[252],
                rank=j + 1,
                id_a=names[a],
                id_b=names[b],
                corr_floor=score,
            )
        )
        last = (
            len(dates) - 22
            if cutoff is None
            else dates.searchsorted(pd.Timestamp(cutoff), side="right")
        )
        for t in range(252, last):
            u = t - 251
            if not ok[t, j]:
                break
            if t < no_earlier_than or not (p[t, a] > 0 and p[t, b] > 0):
                continue
            if not (abs(z[u - 1, j]) < 2 and 2 < abs(z[u, j]) < 3.5 and 2 <= hl[u, j] <= 60):
                continue
            gap = spread[t, j] - mu[u, j]
            g = features(
                lr[t - 251 : t + 1, a],
                lr[t - 251 : t + 1, b],
                theta[u, j],
                vol[u, j],
                z[u, j],
                gap,
            )
            row = dict(
                book=book,
                quarter=dates[252],
                rank=j + 1,
                id_a=names[a],
                id_b=names[b],
                signal=dates[t],
                first_fill=dates[t + 1] if t + 1 < len(dates) else pd.NaT,
                mature=dates[t + 22] if t + 22 < len(dates) else pd.NaT,
                z=z[u, j],
                gap=gap,
                theta=theta[u, j],
                innovation=vol[u, j],
                half_life=hl[u, j],
                **g,
            )
            # These 22 rows are used for later scoring and settlement only.
            ids = [a, b] if gap < 0 else [b, a]
            path = np.column_stack((r[t + 1 : t + 23, ids], p[t + 1 : t + 23, ids]))
            if adjust:
                residual = (spread[t + 1 : t + 23, j] - mu[u, j]) / gap
                path = np.column_stack((path, residual))
            records.append(row)
            paths.append(path)
            no_earlier_than = t + 22
    return records, paths, pair_rows, diag


def build():
    records = []
    paths = []
    selected = []
    meta = []
    calendar = []
    for book in ["rank", "fund", "recent"]:
        for path in sorted(CACHE.glob(book + "-*.npz")):
            with np.load(path) as q:
                dates = pd.DatetimeIndex(q["dates"])
                a, b, c, d = events(dates, q["names"], q["returns"], q["prices"], book)
            records += a
            paths += b
            selected += c
            meta.append(dict(**d, signals=len(a)))
            calendar.extend((book, date) for date in dates[252:])
        print(book, "cumulative signals", len(records), flush=True)
    df = pd.DataFrame(records)
    df.insert(0, "eid", np.arange(len(df)))
    assert (
        not df.duplicated(["book", "signal", "id_a", "id_b"]).any()
        and np.isfinite(df[FEATURES]).all().all()
    )
    df.to_csv(OUT / "signals.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(CACHE / "future.npz", v=np.stack(paths))
    pd.DataFrame(selected).to_csv(
        OUT / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(meta).to_csv(OUT / "formations.csv", index=False)
    pd.DataFrame(calendar, columns=["book", "date"]).to_csv(OUT / "calendar.csv", index=False)


def load():
    return pd.read_csv(
        OUT / "signals.csv.gz",
        parse_dates=["quarter", "signal", "first_fill", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )


if __name__ == "__main__":
    build()
