"""Walk-forward competing-risk forecasts for the original mid-cap signals. See DIRECT.md."""

import json
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from engine import Book, Fills, OPTIONS
from audit import ledger
from study import IN, OUT
from timing import H, walk

CATEGORIES = ("target", "stop", "unresolved")


def outcomes(paths, gap):
    """Resolve interval labels at the first hit, censor at the first missing mark."""
    r, p = paths[:, :20, :2], paths[:, :20, 2:]
    valid = (np.isfinite(r) & (r > -1) & np.isfinite(p) & (p != 0)).all(axis=2)
    good = np.logical_and.accumulate(valid, axis=1)
    steps = np.log1p(np.where(good[:, :, None], r, 0))
    progress = np.cumsum(steps[:, :, 0] - steps[:, :, 1], axis=1)
    times = np.arange(1, 21)
    target = np.where(good & (progress >= abs(gap[:, None]) / 2), times, 21).min(axis=1)
    stop = np.where(good & (progress <= -abs(gap[:, None]) / 2), times, 21).min(axis=1)
    first = np.minimum(target, stop)
    censored = np.where(~good, times, 21).min(axis=1)
    horizon = np.asarray(H)
    y = np.where(first[:, None] <= horizon, (stop < target).astype(int)[:, None], 2)
    y[(censored[:, None] <= horizon) & (y == 2)] = -1
    at_risk = (first[:, None] > np.array([0, 5, 10])) & (y >= 0)
    return y, at_risk, good[:, -1]


def objective(flat, x, y):
    w = flat.reshape(x.shape[1], 2)
    z = np.column_stack([x @ w, np.zeros(len(x))])
    norm = logsumexp(z, axis=1)
    loss = (norm - z[np.arange(len(x)), y]).mean() + 0.025 * (w[1:] ** 2).sum()
    d = np.exp(z - norm[:, None])
    d[np.arange(len(x)), y] -= 1
    grad = x.T @ d[:, :2] / len(x)
    grad[1:] += 0.05 * w[1:]
    return loss, grad.ravel()


def fit(x, y, at_risk):
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    z = np.column_stack([np.ones(len(x)), np.clip((x - mean) / scale, -6, 6)])
    count, coeff = [], []
    for j in range(3):
        select = at_risk[:, j]
        labels = y[select, j]
        n = np.bincount(labels, minlength=3)
        assert n.min() > 0
        model = minimize(
            objective,
            np.zeros(z.shape[1] * 2),
            args=(z[select], labels),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 500},
        )
        assert model.success and abs(model.jac).max() < 1e-6
        count.append(n.tolist())
        coeff.append(model.x.reshape(z.shape[1], 2).tolist())
    return dict(mean=mean.tolist(), scale=scale.tolist(), counts=count, weights=coeff)


def cumulative(hazards):
    """Convert conditional target/stop/survival to cumulative probabilities."""
    assert (hazards >= 0).all() and hazards.shape[1:] == (3, 3)
    np.testing.assert_allclose(hazards.sum(axis=2), 1.0)
    survival = np.cumprod(hazards[:, :, 2], axis=1)
    start = np.column_stack([np.ones(len(hazards)), survival[:, :-1]])
    p = np.cumsum(start[:, :, None] * hazards[:, :, :2], axis=1)
    result = np.dstack([p, survival])
    np.testing.assert_allclose(result.sum(axis=2), 1.0, atol=1e-12)
    return result


def predict(model, x):
    z = np.column_stack([np.ones(len(x)), np.clip((x - model["mean"]) / model["scale"], -6, 6)])
    probs = [
        softmax(np.column_stack([z @ np.array(w), np.zeros(len(z))]), axis=1)
        for w in model["weights"]
    ]
    n = np.asarray(model["counts"])
    base = n / n.sum(axis=1, keepdims=True)
    return cumulative(np.stack(probs, axis=1)), cumulative(np.broadcast_to(base, (len(z), 3, 3)))


def decision(probs, gap):
    scores = (
        abs(gap[:, None]) * 0.25 * (probs[:, :, 0] - probs[:, :, 1])
        - 0.002
        - 0.01 * np.array(H) / 252
    )
    return scores, np.array(H)[scores.argmax(axis=1)], scores.max(axis=1) > 0


def training(frame, calendar, yr):
    cutoff = calendar[calendar < pd.Timestamp(min(yr, 2025), 1, 1)][-5]
    eligible = (
        frame.book.eq("rank")
        & frame.signal.ge(pd.Timestamp(yr - 15, 1, 1))
        & frame.mature.lt(cutoff)
    )
    return eligible.to_numpy(), cutoff


def forecasts():
    f = pd.read_csv(
        IN / "direct.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["signal", "quarter", "mature"],
        float_precision="round_trip",
    )
    cal = pd.read_csv(IN / "direct_calendar.csv.gz", parse_dates=["date"])
    days = {k: pd.DatetimeIndex(t.date) for k, t in cal.groupby("book")}
    with np.load(IN / "direct.npz") as u:
        paths = u["path"]
    assert paths.shape == (len(f), 22, 4) and f.eid.is_unique
    for name, g in f.groupby("book"):
        ix = days[name]
        pos = ix.get_indexer(g.signal)
        assert (pos >= 0).all() and (ix[pos + 22] == g.mature).all()
    y, risk, good = outcomes(paths, f.gap.to_numpy())
    features = json.loads((IN / "timing.json").read_text())["2005"]["features"]
    x = f[features].to_numpy()
    assert x.shape[1] == 17 and np.isfinite(x).all()
    models, folds = {}, []
    learned = np.full((len(f), 3, 3), np.nan)
    prior = learned.copy()
    for yr in range(2005, 2027):
        train, cutoff = training(f, days["rank"], yr)
        test = f.signal.dt.year.eq(yr).to_numpy()
        assert not (train & test).any() and f.mature[train].max() < f.signal[test].min()
        models[yr] = fit(x[train], y[train], risk[train])
        learned[test], prior[test] = predict(models[yr], x[test])
        folds.append(
            dict(
                year=yr,
                first=f.signal[train].min(),
                last_maturity=f.mature[train].max(),
                cutoff=cutoff,
                first_test=f.signal[test].min(),
                trained=train.sum(),
                tested=test.sum(),
                **{"at_risk" + str(h): int(risk[train, j].sum()) for j, h in enumerate(H)},
            )
        )
    use = f.signal.dt.year.ge(2005).to_numpy()
    result = f.loc[use].copy()
    result["complete"] = good[use]
    scores, limit, active = decision(learned[use], result.gap.to_numpy())
    result["original_limit"] = result.deadline
    result["deadline"], result["direct_approval"] = limit, active
    a, b = walk(
        abs(result.gap.to_numpy()) / result.innovation.to_numpy(), result.recent_risk.to_numpy()
    )

    def symmetric(t):
        p = t[1]
        return np.stack([p, p, 1 - 2 * p], axis=2)

    for j, h in enumerate(H):
        result["score" + str(h)] = scores[:, j]
        result["observed" + str(h)] = y[use, j]
    for method, pred in [
        ("model", learned[use]),
        ("frequency", prior[use]),
        ("normal", symmetric(b)),
        ("student", symmetric(a)),
    ]:
        assert np.isfinite(pred).all()
        loss = np.zeros(len(result))
        for j, h in enumerate(H):
            for k, how in enumerate(CATEGORIES):
                result[method + "_" + how + str(h)] = pred[:, j, k]
                loss += (pred[:, j, k] - (y[use, j] == k)) ** 2 / 3
        result[method + "_loss"] = np.where(good[use], loss, np.nan)
    prev = pd.read_csv(
        IN / "decisions.csv.gz", dtype={"id_a": str, "id_b": str}, parse_dates=["signal"]
    )
    keys = ["book", "signal", "id_a", "id_b"]
    result["previous"] = (
        prev.set_index(keys).chosen.loc[pd.MultiIndex.from_frame(result[keys])].to_numpy()
    )
    (OUT / "direct_models.json").write_text(
        json.dumps(dict(features=features, years=models), sort_keys=True)
    )
    pd.DataFrame(folds).to_csv(OUT / "direct_folds.csv", index=False)
    result.to_csv(
        OUT / "direct_events.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    return result, days, paths


def statistics(d, f, n=30000):
    daily = d.copy()
    daily["days"] = 1
    q = daily.groupby(daily.index.to_period("Q")).sum()
    ok = f.loc[f.complete].copy()
    ok["observations"] = 1
    loss = (
        ok[["observations", "student_loss", "frequency_loss", "model_loss"]]
        .groupby(ok.signal.dt.to_period("Q"))
        .sum()
    )
    assert len(q) == 80 and loss.index.isin(q.index).all()
    z = q.join(loss).fillna(0)
    columns = [
        "days",
        "standard",
        "joint",
        "standard_gross",
        "all",
        "all_gross",
        "observations",
        "student_loss",
        "frequency_loss",
        "model_loss",
    ]
    a = z[columns].to_numpy()

    def values(draw):
        count, standard, joint, x, all_ret, y, events, student, frequency, model = draw.T
        assert min(y) > 0 and min(events) > 0
        return np.column_stack(
            [
                (student - model) / events,
                (frequency - model) / events,
                standard * 252 / count,
                joint * 252 / count,
                (standard - all_ret * x / y) * 252 / count,
            ]
        )

    observed = values(a.sum(axis=0, keepdims=True))[0]
    for size in (4, 8):
        blocks = sum(np.roll(a, -i, axis=0) for i in range(size))
        rng = np.random.default_rng(498421 + size)
        result = values(blocks[rng.integers(0, len(q), size=(n, len(q) // size))].sum(axis=1))
        for j, key in enumerate(
            ["vs_student", "vs_frequency", "annual", "joint_annual", "over_matched"]
        ):
            lo, hi = np.quantile(result[:, j], [0.005, 0.995])
            yield dict(
                measure=key,
                block=size,
                draws=n,
                estimate=observed[j],
                adjusted_low=lo,
                adjusted_high=hi,
            )


def scoring(name, f):
    z = f.loc[f.complete]
    for method in ("model", "student", "normal", "frequency"):
        for j, h in enumerate(H):
            p = z[[method + "_" + how + str(h) for how in CATEGORIES]].to_numpy()
            obs = z["observed" + str(h)].to_numpy()
            y = np.eye(3)[obs]
            row = dict(
                group=name,
                method=method,
                horizon=h,
                signals=len(f),
                complete=len(z),
                error=z[method + "_loss"].mean(),
                horizon_loss=((p - y) ** 2).sum(axis=1).mean(),
            )
            for k, how in enumerate(CATEGORIES):
                row[how] = y[:, k].mean()
                row["p_" + how] = p[:, k].mean()
            yield row


def replay(name, s, ix, paths):
    t = s.sort_values(["signal", "rank"])
    marks = paths[t.index]
    f = t.reset_index(drop=True)
    q = ix[~ix.to_period("Q").duplicated()]
    blank = pd.Series(pd.NaT, index=q, dtype="datetime64[ns]")
    b = Book(name, ix, f, marks, blank)
    old = replace(b, signals=f.assign(deadline=f.original_limit, direct_approval=f.previous))
    all_book = replace(b, signals=f.assign(direct_approval=True))
    d = pd.DataFrame(index=ix)
    accounts, rows, checked, orders = {}, [], [], []
    for key in ("standard", "gross", "double", "late", "joint", "previous", "all"):
        sample = {"previous": old, "all": all_book}.get(key, b)
        op = OPTIONS.get(key, OPTIONS["standard"])
        a = Fills(sample, op.entry, op.exit).schedule(op.fee, op.borrow)
        accounts[key] = a
        bal, gross, lines, counts = ledger(sample, op)
        np.testing.assert_allclose(bal, (1 + a.daily).cumprod(), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(gross, a.gross, atol=1e-11)
        assert all(a.stats[k] == v for k, v in counts.items())
        o = a.orders().drop(columns="activation")
        for m, r in zip(o.itertuples(), lines, strict=True):
            eid, i, j, reason, size, net = r
            assert (m.eid, m.entry, m.exit, m.reason) == (eid, ix[i], ix[j], reason)
            assert abs(m.size - 10000 * size) < 1e-7 and abs(m.net - 10000 * net) < 1e-7
        if key == "standard":
            orders.append(o.assign(group=name))
        rows.append(dict(group=name, case=key, **a.stats))
        d[key], d[key + "_gross"] = a.daily, a.gross
        checked.append(
            dict(
                group=name,
                case=key,
                trades=len(o),
                balance_error=abs(bal - (1 + a.daily).cumprod()).max(),
            )
        )
    m = (
        pd.read_csv(IN / "benchmark_direct.csv")
        .set_index("group")
        .loc["full" if name == "rank" else name]
    )
    assert m.signals == len(f) and m.trades == accounts["previous"].stats["trades"]
    np.testing.assert_allclose(m.total, accounts["previous"].stats["total"], atol=1e-12)
    tests = list(statistics(d, f)) if name == "rank" else []
    ratio = d.standard_gross.mean() / d.all_gross.mean()
    d["matched"] = d["all"] * ratio
    u = t[["score5", "score10", "score20"]].max(axis=1).to_numpy()
    taken = accounts["standard"].sizes > 0
    summary = dict(
        group=name,
        signals=len(f),
        trades=taken.sum(),
        previous=m.total,
        net=accounts["standard"].stats["total"],
        joint=accounts["joint"].stats["total"],
        multiplier=ratio,
        matched=(1 + d.matched).prod() - 1,
        mean_score=u[taken].mean() if taken.any() else np.nan,
        mean_trade=accounts["standard"].net[taken].mean() if taken.any() else np.nan,
    )
    print("Matched", name, "including the previous account", flush=True)
    return rows, checked, d.assign(group=name), tests, pd.concat(orders), summary


def run():
    f, days, paths = forecasts()
    scores, accounts, checks, daily, tests, orders, summary = [], [], [], [], [], [], []
    for name in ["rank", "fund", "recent"]:
        data = f[f.book == name]
        ix = days[name]
        ix = ix[ix.year >= 2005]
        scores.extend(scoring(name, data))
        rows, checked, d, comp, o, details = replay(name, data, ix, paths)
        accounts.extend(rows)
        checks.extend(checked)
        daily.append(d)
        tests.extend(comp)
        orders.append(o)
        summary.append(details)
    for name, table in [
        ("scores", scores),
        ("accounts", accounts),
        ("audit", checks),
        ("intervals", tests),
        ("summary", summary),
    ]:
        pd.DataFrame(table).to_csv(OUT / ("direct_" + name + ".csv"), index=False)
    pd.concat(orders).to_csv(OUT / "direct_trades.csv", index=False)
    pd.concat(daily).to_csv(
        OUT / "direct_daily.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
