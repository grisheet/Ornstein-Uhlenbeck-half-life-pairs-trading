"""Exploratory one-session test, kept separate from the main confirmation experiment."""

import json
import numpy as np
import pandas as pd
from source import ROOT, IN, OUT, REF, GZIP, require, load, digest
from forecast import review, split, label, fit, score
from portfolio import summary, select_book, account, BOOKS
from evidence import PRIMARY, compounded
from checkbook import reconcile

PREDICTORS = [
    "distance",
    "deviation",
    "speed",
    "risk",
    "jump",
    "direction",
    "common",
    "correlation",
    "corr_change",
    "vol_ratio",
    "market_stress",
    "sensitivity",
    "slope_change",
]
METRICS = ["vs_constant", "annual_net", "annual_stress", "vs_matched", "vs_prior"]


def signal_features(h, market, prices):
    """No post-signal data accepted. Use T total returns exactly once."""
    close = np.column_stack([h[:, -1], prices])
    return review(h, market, close, at_signal=True), close


def predict(f, h, m, p, d, signal):
    market = np.column_stack([signal[:, 0], m[:, :-1]])
    features, start = signal_features(h, market, signal[:, 1:])
    np.testing.assert_allclose(features.gap, abs(f.gap), atol=1e-10)
    require(features.eligible.all(), "Bad signal quote")
    t = pd.concat(
        [f.drop(columns=["gap", "speed", "abs_z", "review"]), features], axis=1
    )
    t["review"] = t.signal
    path = np.concatenate([start[:, None], p[:, :6]], axis=1)
    y = label(path, holding=1)
    models = {}
    for year in range(2005, 2027):
        train, test, _ = split(t, d, year)
        fold = {}
        for k, fields in [("full", PREDICTORS), ("constant", [])]:
            fold[k] = fit(t[train], y[train], t.signal[train], fields)
            t.loc[test, k] = score(fold[k], t[test])
        models[year] = fold
    test = t.primary & t.signal.dt.year.ge(2005)
    require(
        models[2025] == models[2026] and t.full[test].notna().all(),
        "Early fold failure",
    )
    t["outcome"] = y
    return t[test], path, models


def statistics(t, books, group):
    f = books["one"]
    q = f.date.dt.to_period("Q")
    a = books["all"]
    data = pd.DataFrame(
        dict(
            net=f.ret,
            stress=books["joint"].ret,
            gross=f.gross,
            all_orders=a.ret,
            base=a.gross,
            prior=books["prior"].ret,
        )
    )
    loss = (t.constant - t.outcome) ** 2 - (t.full - t.outcome) ** 2
    aggregate = data.groupby(q).sum()
    errors = (
        loss.groupby(t.signal.dt.to_period("Q"))
        .agg(["sum", "size"])
        .reindex(aggregate.index, fill_value=0)
    )
    x = np.column_stack([aggregate, errors])

    def values(s):
        net, stress, gross, all_ret, base, prior, err, n = s.T
        require((n > 0).all() and (base > 0).all(), "Empty resample")
        return np.column_stack(
            [
                err / n,
                net / 20,
                stress / 20,
                (net - all_ret * gross / base) / 20,
                (net - prior) / 20,
            ]
        )

    require(len(x) == 80, "Missing quarterly data")
    obs = values(x.sum(0, keepdims=True))[0]
    tail = 0.05 / (2 * 2 * len(PRIMARY) * len(METRICS))
    for width in (4, 8):
        draws = np.random.default_rng(709 + width).integers(0, 80, (30000, 80 // width))
        blocks = sum(np.roll(x, -i, axis=0) for i in range(width))
        low, high = np.quantile(values(blocks[draws].sum(1)), [tail, 1 - tail], axis=0)
        for k, name in enumerate(METRICS):
            yield dict(
                group=group,
                block=width,
                endpoint=name,
                estimate=obs[k],
                low=low[k],
                high=high[k],
                pass_positive=low[k] > 0,
            )


def run(verify=False):
    require(
        digest(ROOT / "EARLY.md") == (ROOT / "EARLY.sha256").read_text().split()[0],
        "Changed early design",
    )
    OUT.mkdir(exist_ok=True)
    f, h, m, p, days, old = load()
    with np.load(IN / "data.npz") as z:
        signal = z["signal"]
    t, path, models = predict(f, h, m, p, days["rank"], signal)
    prior = set(pd.read_csv(IN / "prior.csv.gz").eid)
    rows, ci, trade, daily, by_year = [], [], [], [], []
    for group in BOOKS:
        g, dates = select_book(t, days, group)
        configs = [
            ("one", "normal", 1),
            ("joint", "joint", 1),
            ("long_delay", "joint", 2),
            ("four", "normal", 4),
        ]
        if group not in ("recent", "fund"):
            configs.extend([("all", "normal", 1), ("prior", "normal", 1)])
        books = {}
        for name, case, hold in configs:
            q = g[g.eid.isin(prior)] if name == "prior" else g
            policy = "all" if name in ("prior", "all") else "full"
            a, orders = account(q, dates, path, policy, case, holding=hold)
            reconcile(a, orders, t, path, case, holding=hold)
            books[name] = a
            selected = q if policy == "all" else q[q.full > 0]
            stats = summary(a, orders)
            rows.append(
                dict(
                    group=group,
                    scenario=name,
                    signals=len(g),
                    mean_prediction=selected.full.mean(),
                    mean_one_day_net=selected.outcome.mean(),
                    omit_2008=compounded(a.ret[a.date.dt.year != 2008]),
                    **stats,
                )
            )
            if len(orders):
                trade.append(orders.assign(group=group, scenario=name))
            daily.append(a.assign(group=group, scenario=name))
            for year, returns in a.groupby(a.date.dt.year):
                by_year.append(
                    dict(
                        group=group,
                        scenario=name,
                        year=year,
                        total=compounded(returns.ret),
                    )
                )
        if group in PRIMARY:
            ci.extend(statistics(g, books, group))
    results = {
        "early_accounts": pd.DataFrame(rows),
        "early_intervals": pd.DataFrame(ci),
        "early_years": pd.DataFrame(by_year),
    }
    for name, x in results.items():
        key = name + ".csv"
        x.to_csv(OUT / key, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / key),
                pd.read_csv(REF / key),
                atol=1.0e-11,
                rtol=1.0e-8,
            )
    for k, x in [
        ("signals", t),
        ("daily", pd.concat(daily)),
        ("orders", pd.concat(trade)),
    ]:
        x.to_csv(OUT / f"early_{k}.csv.gz", index=False, compression=GZIP)
    (OUT / "early_models.json").write_text(json.dumps(models, sort_keys=True))
    if verify:
        ref = json.loads((REF / "early_models.json").read_text())
        for yr, v in models.items():
            for key, z in v.items():
                for field in ("center", "scale", "coef"):
                    np.testing.assert_allclose(
                        z[field], ref[str(yr)][key][field], atol=1e-10
                    )
    print(
        results["early_accounts"]
        .pivot(index="group", columns="scenario", values="total")
        .to_string()
    )
    print("Passing early intervals", results["early_intervals"].pass_positive.sum())
    if verify:
        print("Early experiment matched references.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
