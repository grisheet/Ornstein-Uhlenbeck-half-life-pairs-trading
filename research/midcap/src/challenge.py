"""Follow-up defined in FACTOR.md. Use fixed five-component ranks and the original execution ledger."""

import json

import numpy as np
import pandas as pd

from forecast import fit, predict, simul, training
from inference import err, sums
from portfolio import positions
from signals import CACHE, OUT, events
from trades import labels


def generate(adjust, bands=("rank", "lower")):
    rec = []
    paths = []
    for book in bands:
        for path in sorted(CACHE.glob(book + "-*.npz")):
            with np.load(path) as q:
                ds = pd.DatetimeIndex(q["dates"])
                rows, settle, _, _ = events(
                    ds, q["names"], q["returns"], q["prices"], book, adjust
                )
            rec += rows
            paths += settle
        print("factor", adjust, book, len(rec), flush=True)
    pa = np.stack(paths)
    df = pd.DataFrame(rec)
    df.insert(0, "eid", np.arange(len(df)))
    return df.merge(labels(df, pa), on="eid", validate="one_to_one"), pa


def panels():
    cal = pd.read_csv(OUT / "calendar.csv", parse_dates=["date"])
    cal = pd.DatetimeIndex(cal.loc[cal.book == "rank", "date"])
    idx = cal[cal.year >= 2005]
    all_perfs = []
    forecasts = []
    returns = []
    ledgers = []
    quality = []
    diff = []
    coefs = {}
    for adjust in (False, True):
        label = "residual" if adjust else "raw"
        df, path = generate(adjust)
        answers = []
        for yr in range(2005, 2025):
            train, end = training(df, cal, yr)
            valid = df[df.signal.dt.year == yr]
            assert (train.book == "rank").all() and train.mature.max() < valid.signal.min()
            model = fit(train)
            if adjust:
                coefs[yr] = model
            answers.append(pd.concat([valid, predict(model, valid)], axis=1))
        out = pd.concat(answers, ignore_index=True)
        out = pd.concat(
            [
                out,
                simul(abs(out.gap.to_numpy()) / out.innovation.to_numpy(), out.theta.to_numpy()),
            ],
            axis=1,
        )
        if not adjust:
            pred = pd.read_csv(OUT / "predictions.csv").query("sample=='main'").set_index("eid")
            keep = out[out.book == "rank"].set_index("eid").loc[pred.index]
            np.testing.assert_allclose(
                keep[["p10", "est_net"]], pred[["p10", "est_net"]], atol=1e-11
            )
        forecasts.append(out.assign(method=label))
        for group in ("rank", "lower"):
            q = out[out.book == group].sort_values(["signal", "rank"]).reset_index(drop=True)
            z = q[q.observed20]
            quality.append(
                dict(
                    method=label,
                    band=group,
                    n=len(z),
                    observed10=z.hit10.mean(),
                    forecast10=z.p10.mean(),
                    brier=err(z, "p").mean(),
                    walk=err(z, "walk").mean(),
                    ou=err(z, "ou").mean(),
                )
            )
            scenario = pd.DataFrame(dict(date=idx, band=group, method=label))
            for rule in [
                "candidate",
                "fixed",
                "timing",
                "double",
                "late",
                "gross",
                "full_gap",
                "zero_gap",
            ]:
                r, orders, table, _ = positions(q, idx, path[q.eid.to_numpy()], rule)
                scenario[rule] = r
                all_perfs.append(dict(method=label, band=group, **table))
                if rule == "candidate":
                    ledgers.append(orders.assign(method=label, band=group))
                if not adjust and group == "rank":
                    d = pd.read_csv(OUT / "daily.csv").query("sample=='main'")
                    np.testing.assert_allclose(d[rule], r, atol=1e-11)
            returns.append(scenario)
    ret = pd.concat(returns, ignore_index=True)
    for key in ("rank", "lower"):
        orig = ret[(ret.band == key) & (ret.method == "raw")].candidate.to_numpy()
        new = ret[(ret.band == key) & (ret.method == "residual")].candidate.to_numpy()
        a = np.column_stack([orig, new, new - orig])
        for k in (63, 252, 504):
            sims = sums(a, k, np.random.default_rng(9874 + k)) * 252 / len(a)
            for i, m in enumerate(["raw", "residual", "change"]):
                lo, hi = np.quantile(sims[:, i], [0.025, 0.975])
                diff.append(
                    dict(
                        band=key,
                        measure=m,
                        block=k,
                        annual_avg=a[:, i].mean() * 252,
                        lo95=lo,
                        hi95=hi,
                    )
                )
    (OUT / "factor_models.json").write_text(json.dumps(coefs, allow_nan=False))
    pd.DataFrame(diff).to_csv(OUT / "factor_intervals.csv", index=False)
    pd.DataFrame(quality).to_csv(OUT / "factor_forecasts.csv", index=False)
    ret.to_csv(OUT / "factor_daily.csv", index=False)
    pd.concat(ledgers).to_csv(OUT / "factor_orders.csv", index=False)
    pd.concat(forecasts).to_csv(
        OUT / "factor_signals.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    table = pd.DataFrame(all_perfs)
    table.to_csv(OUT / "factor_results.csv", index=False)
    print(
        table[table.rule.isin(["candidate", "double", "fixed"])][
            ["method", "band", "rule", "trades", "total", "cagr", "drawdown"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    panels()
