"""Create new opportunities and training examples with strictly trailing covariates."""

import json

import numpy as np
import pandas as pd
from bands import BASE, CACHE, IN, WORK
from forecast import predict
from signals import FEATURES, features, pairs, rolling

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
EXTRAS = ["p5", "p10", "p20", "cost_units", "deadline"]
DESCRIPTORS = FEATURES + CONTEXT + EXTRAS


def all_edges(r, p, names, extra):
    """Initialize with the original pairs, then fill bounded-degree training edges."""
    selected, count, n = pairs(r[:252], p[:252], names)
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
    if extra:
        weak = np.minimum(stats(x[:126])[0], stats(x[126:])[0])
        var = cv.diagonal()
        slope = cv / np.maximum(var, 1.0e-18)
        i, j = np.where(
            np.triu(
                (weak >= 0.35)
                & (slope >= 0.5)
                & (slope <= 2.0)
                & (var[:, None] + var - 2 * cv >= 0.002**2),
                k=1,
            )
        )
        assert len(i) == n
        have = {(a, b) for a, b, _ in selected}
        degree = np.zeros(len(names), int)
        for a, b in have:
            degree[[a, b]] += 1
        for k in np.lexsort((names[ix[j]], names[ix[i]], -weak[i, j])):
            a, b = ix[i[k]], ix[j[k]]
            if degree[a] >= 4 or degree[b] >= 4 or (a, b) in have:
                continue
            selected.append((a, b, float(weak[i[k], j[k]])))
            degree[[a, b]] += 1
            if len(selected) == 400:
                break
        assert degree.max() <= 4 and len(set((a, b) for a, b, _ in selected)) == len(selected)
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


def shocks(spread, d):
    """The five sessions ending at t never enter their own volatility estimate."""
    from numpy.lib.stride_tricks import sliding_window_view

    prior = sliding_window_view(d, 126, axis=0).std(axis=-1, ddof=1)
    moves = spread[5:] - spread[:-5]
    scores = np.full_like(spread, np.nan)
    scores[130:] = moves[125:] / (np.maximum(prior[:-5], 1e-8) * np.sqrt(5))
    return scores


def form(dates, names, r, p, book, extend=False, through=None):
    """All features use data through t. The following path is held apart."""
    order = np.argsort(names)
    names = names[order]
    r = r[:, order].astype(float)
    p = p[:, order].astype(float)
    pairs_new, core, ctx = all_edges(r, p, names, extend)
    diag = dict(
        book=book,
        start=dates[252],
        end=dates[-1],
        members=len(names),
        core=core,
        training_edges=len(pairs_new) if extend else 0,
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
    score = shocks(spread[:, :core], dr[:, :core])
    good[252:] &= np.isfinite(p[252:]) & (p[252:] != 0)
    ok = np.logical_and.accumulate(good[:, ix] & good[:, jx], axis=0)
    rows = []
    paths = []
    last = (
        len(dates) - 22
        if through is None
        else dates.searchsorted(pd.Timestamp(through), side="right")
    )
    for family, width in [("ou", len(ix)), ("shock", core)]:
        # The second rule has no model training period.
        if family == "shock" and dates[252].year < 2005:
            continue
        if family == "ou":
            # Same stationary z-score as the original screen.
            hits = (
                (abs(z[:-1]) < 2)
                & (abs(z[1:]) > 2)
                & (abs(z[1:]) < 3.5)
                & (hl[1:] >= 2)
                & (hl[1:] <= 60)
            )
        else:
            hits = (abs(score[251:-1]) < 1.5) & (abs(score[252:]) > 1.5) & (abs(score[252:]) < 3.5)
        yes = (
            hits[: last - 252, :width]
            & ok[252:last, :width]
            & (p[252:last, ix[:width]] > 0)
            & (p[252:last, jx[:width]] > 0)
        )
        prev = np.full(width, -1000)
        for dt, k in zip(*np.where(yes)):
            t = dt + 252
            if t - prev[k] < 22:
                continue
            prev[k] = t
            a, b = ix[k], jx[k]
            if family == "ou":
                u = t - 251
                sigma = vol[u, k]
                # Invert the fitted z statistic; this is the same frozen gap.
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
                more.update(innovation=sigma, pretrend=dr[t - 251 : t - 20, k].sum())
            else:
                gap = spread[t, k] - spread[t - 5, k]
                more = dict(pretrend=dr[t - 251 : t - 20, k].sum(), shock_z=score[t, k])
            record = dict(
                book=book,
                kind=family,
                quarter=dates[252],
                signal=dates[t],
                rank=k + 1,
                primary=k < core,
                id_a=names[a],
                id_b=names[b],
                gap=gap,
                mature=dates[t + 22] if t + 22 < len(dates) else pd.NaT,
                **more,
            )
            rows.append(record)
            if through is None:
                legs = [a, b] if gap < 0 else [b, a]
                paths.append(np.column_stack((r[t + 1 : t + 23, legs], p[t + 1 : t + 23, legs])))
    return rows, paths, diag


def assign_timing(x, models):
    out = x.copy()
    main = out.kind.eq("ou")
    for yr, sl in out[main].groupby(out.signal.dt.year):
        base = predict(models[str(yr)], sl)
        for k in ("p5", "p10", "p20", "est_net", "est_ret10", "deadline", "accept"):
            out.loc[sl.index, k] = base[k].astype(float)
    out.loc[~main, "deadline"] = 10.0
    out.loc[~main, "accept"] = (out.loc[~main, "pretrend"] * out.loc[~main, "gap"] < 0).astype(
        float
    )
    out["accept"] = out.accept.astype(bool)
    out["deadline"] = out.deadline.astype(int)
    out["risk"] = np.maximum(0.005, 0.5 * out.innovation * np.sqrt(out.deadline))
    out["cost_units"] = (0.002 + 0.01 * out.deadline / 252) / out.risk
    assert np.isfinite(out.loc[main, DESCRIPTORS]).all().all()
    return out


def generate():
    history = []
    prices = []
    meta = []
    sessions = []
    for group in ["rank", "fund", "recent", "lower", "large", "small"]:
        directory = WORK if group in ["large", "small"] else CACHE
        files = sorted(directory.glob(group + "-*.npz"))
        used = 0
        for file in files:
            if file.stem.split("-")[1] < "199501":
                continue
            with np.load(file) as f:
                ds = pd.DatetimeIndex(f["dates"])
                rows, paths, diag = form(
                    ds, f["names"], f["returns"], f["prices"], group, group == "rank"
                )
            history.extend(rows)
            prices.extend(paths)
            meta.append(diag)
            sessions.extend((group, d) for d in ds[252:])
            used += 1
        print(group, "quarters", used, "cumulative events", len(history), flush=True)
        assert used == dict(rank=120, fund=19, recent=8, lower=80, large=80, small=80)[group]
    hist = pd.DataFrame(history)
    hist.insert(0, "eid", np.arange(len(hist)))
    model_path = BASE.parent / "output" / "fitted_models.json"
    table = assign_timing(hist, json.loads(model_path.read_text()))
    assert not table.duplicated(["book", "kind", "signal", "id_a", "id_b"]).any()
    assert table.mature.notna().all() and len(prices) == len(table)
    calls = table[
        table.primary & table.kind.eq("ou") & table.book.isin(["rank", "fund", "recent"])
    ]
    old = pd.read_csv(
        BASE.parent / "output/predictions.csv",
        parse_dates=["signal"],
        dtype={"id_a": str, "id_b": str},
    )
    keys = ["book", "signal", "id_a", "id_b"]
    chk = calls.merge(
        old[old.book != "old"], on=keys, how="outer", validate="one_to_one", indicator=True
    )
    assert chk._merge.eq("both").all()
    for field in ["gap", "p5", "p10", "p20", "est_net", "deadline", "accept"]:
        np.testing.assert_allclose(
            chk[field + "_x"].astype(float), chk[field + "_y"].astype(float), rtol=1e-9, atol=1e-12
        )
    future = np.stack(prices)
    with np.load(CACHE / "future.npz") as f:
        np.testing.assert_allclose(
            future[chk.eid_x], f["v"][chk.eid_y], equal_nan=True, atol=1e-11
        )
    print("Matched original entries, deadlines, forecasts and marks", len(chk))
    table.to_csv(IN / "events.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    np.savez_compressed(IN / "marks.npz", path=future)
    pd.DataFrame(meta).to_csv(IN / "coverage.csv", index=False)
    pd.DataFrame(sessions, columns=["book", "date"]).to_csv(
        IN / "calendar.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    generate()
