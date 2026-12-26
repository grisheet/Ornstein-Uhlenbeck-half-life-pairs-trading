"""Chronologically refitted, pooled forecasts for first touches, levels and net returns."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge

from old import replay
from signals import FEATURES, OUT, H, load


def ordered(probs):
    # Least-squares isotonic pooling of three cumulative probabilities.
    a, b, c = probs.T
    allavg = (a + b + c) / 3
    left = np.minimum(np.minimum(a, (a + b) / 2), allavg)
    right = np.maximum(np.maximum(c, (b + c) / 2), allavg)
    return np.column_stack((left, np.clip(b, left, right), right))


def simul(distance, speed, seed=34178, n=4096):
    assert n % 2 == 0 and (distance > 0).all() and (speed > 0).all()
    # Normalize distance by residual sigma. Draw the exact Gaussian OU transition once per close.
    rng = np.random.default_rng(seed)
    nt = len(distance)
    a = rng.normal(size=(20, n // 2))
    eps = np.concatenate([a, -a], axis=1)
    outputs = []
    for i in range(0, nt, 128):
        v = distance[i : i + 128, None]
        k = speed[i : i + 128, None]
        phi = np.exp(-k)
        vol = np.sqrt(-np.expm1(-2 * k) / (2 * k))
        ou = np.broadcast_to(v, (len(v), n)).copy()
        rw = ou.copy()
        m0 = ou.copy()
        m1 = ou.copy()
        data = {}
        for day, noise in enumerate(eps, 1):
            ou *= phi
            ou += vol * noise
            rw += noise
            np.minimum(m0, ou, out=m0)
            np.minimum(m1, rw, out=m1)
            if day in H:
                data["ou" + str(day)] = (m0 <= 0.5 * v).mean(axis=1)
                data["walk" + str(day)] = (m1 <= 0.5 * v).mean(axis=1)
        outputs.append(pd.DataFrame(data))
    return pd.concat(outputs, ignore_index=True)


def fit(train):
    x = train[FEATURES].to_numpy()
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    norm = ((x - center) / scale).clip(-6, 6)
    bundle = dict(
        mean=center.tolist(), scale=scale.tolist(), features=FEATURES, weights={}, freq={}
    )
    enough = train.observed20.to_numpy(dtype=bool)
    for target in ["hit5", "hit10", "hit20", "remaining10", "ret5", "ret10", "ret20"]:
        valid = enough if not target.startswith("ret") else np.ones(len(train), bool)
        values = train[target].to_numpy()[valid]
        assert np.isfinite(values).all()
        if target.startswith("hit"):
            model = LogisticRegression(C=200 / len(values), tol=1e-9, max_iter=1000)
            bundle["freq"][target] = float(values.mean())
        else:
            model = Ridge(alpha=0.02 * len(values))
            values = (
                np.clip(values, -3, 4) if target == "remaining10" else np.clip(values, -0.2, 0.2)
            )
        model.fit(norm[valid], values)
        bundle["weights"][target] = [
            float(model.intercept_.item()),
            *model.coef_.reshape(-1).tolist(),
        ]
    return bundle


def predict(bundle, x):
    raw = x[bundle["features"]].to_numpy()
    norm = ((raw - np.array(bundle["mean"])) / np.array(bundle["scale"])).clip(-6, 6)
    assert np.isfinite(norm).all()
    values = {}
    for target, w in bundle["weights"].items():
        score = norm @ np.array(w[1:]) + w[0]
        if target.startswith("hit"):
            values["p" + target[3:]] = expit(score)
            values["prior" + target[3:]] = np.full(len(x), bundle["freq"][target])
        else:
            values["est_" + target] = score
    key = ["p5", "p10", "p20"]
    result = pd.DataFrame(values, index=x.index)
    result[key] = ordered(result[key].to_numpy())
    d = np.select([result.p5 >= 0.4, result.p10 >= 0.4], [5, 10], default=20)
    result["deadline"] = d
    result["est_net"] = np.select(
        [d == 5, d == 10], [result.est_ret5, result.est_ret10], default=result.est_ret20
    )
    result["accept"] = result.est_net > 0
    return result


def training(df, cal, yr):
    date = pd.Timestamp(yr, 1, 1)
    # Five additional full trading days must have elapsed since the latest outcome.
    end = cal[cal < date][-5] if yr <= 2025 else pd.Timestamp("2025-01-01")
    allowed = (df.book == "rank") & (df.signal >= pd.Timestamp(yr - 15, 1, 1)) & (df.mature < end)
    return df[allowed].copy(), end


def learn():
    df = load().merge(pd.read_csv(OUT / "labels.csv.gz"), on="eid", validate="one_to_one")
    prior = replay()
    df = pd.concat([df, prior], ignore_index=True)
    cal = pd.read_csv(OUT / "calendar.csv", parse_dates=["date"])
    cal = pd.DatetimeIndex(cal.loc[cal.book == "rank", "date"])
    folds = []
    results = []
    params = {}
    for yr in range(1995, 2027):
        test = df[df.signal.dt.year == yr].copy()
        if not len(test):
            continue
        base, end = training(df, cal, yr)
        assert base.mature.max() < test.signal.min() and (base.book == "rank").all()
        b = fit(base)
        params[yr] = b
        folds.append(
            dict(
                year=yr,
                from_signal=base.signal.min(),
                mature=base.mature.max(),
                before=end,
                signals=len(base),
                complete=int(base.observed20.sum()),
                first_test=test.signal.min(),
                tested=len(test),
            )
        )
        now = predict(b, test)
        cols = [
            "eid",
            "book",
            "signal",
            "id_a",
            "id_b",
            "quarter",
            "rank",
            "gap",
            "theta",
            "half_life",
            "innovation",
            "observed20",
            "remaining10",
            "remaining20",
            "hit5",
            "hit10",
            "hit20",
            "first_hit",
        ]
        results.append(pd.concat([test[cols], now], axis=1))
    x = pd.concat(results, ignore_index=True)
    mc = simul(abs(x.gap.to_numpy()) / x.innovation.to_numpy(), x.theta.to_numpy())
    x = pd.concat([x, mc], axis=1)
    x["ou_remaining10"] = np.exp(-x.theta * 10)
    x["sample"] = np.select(
        [(x.book == "rank") & (x.signal.dt.year < 2005), x.book == "rank"],
        ["early", "main"],
        default=x.book,
    )
    assert x.eid.is_unique
    x.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "fits.csv", index=False)
    (OUT / "fitted_models.json").write_text(json.dumps(params, indent=1, allow_nan=False))
    print(
        x.groupby("sample").agg(
            n=("eid", "count"), complete=("observed20", "sum"), accept=("accept", "sum")
        )
    )


if __name__ == "__main__":
    learn()
