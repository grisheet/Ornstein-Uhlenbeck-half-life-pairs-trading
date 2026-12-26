"""Whole-date block resampling and predeclared comparisons, guarded against pooling overlapping accounts."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from portfolio import metrics
from signals import OUT, H

N = 30000
CLAIMS = [
    "touch_vs_ou",
    "touch_vs_walk",
    "touch_vs_prior",
    "level_vs_ou",
    "level_vs_flat",
    "net",
    "net_vs_fixed",
]


def err(z, kind):
    return np.mean(
        np.column_stack([(z["hit" + str(h)] - z[kind + str(h)]) ** 2 for h in H]), axis=1
    )


def sums(x, k, rng, n=N):
    size, d = x.shape
    assert k <= size
    m, tail = divmod(size, k)
    prefix = np.vstack([np.zeros((1, d)), np.cumsum(np.concatenate([x, x[:k]]), axis=0)])
    block = prefix[k : k + size] - prefix[:size]
    rest = prefix[tail : tail + size] - prefix[:size]
    out = np.empty((n, d))
    for start in range(0, n, 1000):
        ct = min(1000, n - start)
        idx = rng.integers(size, size=(ct, m + 1))
        out[start : start + ct] = block[idx[:, :-1]].sum(axis=1) + rest[idx[:, -1]]
    return out


def scores(z):
    own = err(z, "p")
    delta = pd.DataFrame({"signal": z.signal, "n": 1.0})
    for kind in ["ou", "walk", "prior"]:
        delta["touch_vs_" + kind] = err(z, kind) - own
    own = (z.remaining10 - z.est_remaining10) ** 2
    delta["level_vs_ou"] = (z.remaining10 - z.ou_remaining10) ** 2 - own
    delta["level_vs_flat"] = (z.remaining10 - 1) ** 2 - own
    return delta.groupby("signal").sum()


def uncertainty(z, day, name):
    d = scores(z).reindex(day.index, fill_value=0.0)
    assert d.n.sum() == len(z) and day.index.is_unique
    ret = [
        "net",
        "net_vs_fixed",
        "net_vs_timing",
        "net_vs_filter10",
        "timing_vs_fixed",
        "net_double",
        "net_late",
        "net_lower",
        "net_gross",
    ]
    d["net"] = day.candidate
    for k in ["fixed", "timing", "filter10"]:
        d["net_vs_" + k] = day.candidate - day[k]
    d["timing_vs_fixed"] = day.timing - day.fixed
    for k in ["double", "late", "lower", "gross"]:
        d["net_" + k] = day[k]
    result = []

    def quantities(t):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.hstack([t[:, 1:6] / t[:, 0, None], t[:, 6:] * (252 / len(d))])

    vals = quantities(d.to_numpy().sum(axis=0, keepdims=True))[0]
    assert list(d.columns)[1:] == CLAIMS[:5] + ret
    for k in [63, 252, 504]:
        if k > len(d) / 1.5:
            continue
        rng = np.random.default_rng(13047 + k)
        draws = quantities(sums(d.to_numpy(), k, rng))
        q = np.nanquantile(draws, [0.025, 0.975, 0.025 / 7, 1 - 0.025 / 7], axis=0)
        for j, field in enumerate(d.columns[1:]):
            main = name == "main" and field in CLAIMS
            result.append(
                dict(
                    sample=name,
                    measure=field,
                    block=k,
                    estimate=vals[j],
                    low95=q[0, j],
                    high95=q[1, j],
                    low_sim=q[2, j] if main else np.nan,
                    high_sim=q[3, j] if main else np.nan,
                    draws=np.isfinite(draws[:, j]).sum(),
                )
            )
    return result


def run():
    p = pd.read_csv(OUT / "predictions.csv", parse_dates=["signal"])
    d = pd.read_csv(OUT / "daily.csv", parse_dates=["date"], index_col="date")
    result = []
    intervals = []
    calib = []
    times = []
    blocks = []
    for name, a in p.groupby("sample"):
        z = a[a.observed20].copy()
        record = dict(
            sample=name,
            signals=len(a),
            complete=len(z),
            mean_gap10=z.remaining10.mean(),
            prediction10=z.est_remaining10.mean(),
            ou_gap10=z.ou_remaining10.mean(),
            rmse10=np.sqrt(((z.remaining10 - z.est_remaining10) ** 2).mean()),
            ou_rmse10=np.sqrt(((z.remaining10 - z.ou_remaining10) ** 2).mean()),
            flat_rmse10=np.sqrt(((z.remaining10 - 1) ** 2).mean()),
        )
        for method in ["p", "ou", "walk", "prior"]:
            record["brier_" + method] = err(z, method).mean()
        for h in H:
            key = str(h)
            y = z["hit" + key].to_numpy()
            row = dict(sample=name, days=h, obs=len(y), hits=int(y.sum()), observed=y.mean())
            for m in ["p", "ou", "walk", "prior"]:
                yhat = z[m + key].to_numpy()
                row[m] = yhat.mean()
                row[m + "_brier"] = np.mean((y - yhat) ** 2)
                row[m + "_auc"] = roc_auc_score(y, yhat) if len(np.unique(y)) > 1 else np.nan
            times.append(row)
            for i, v in z.groupby(
                pd.cut(z["p" + key], np.linspace(0, 1, 11), include_lowest=True), observed=True
            ):
                calib.append(
                    dict(
                        sample=name,
                        days=h,
                        bin=str(i),
                        events=len(v),
                        estimate=v["p" + key].mean(),
                        observed=v["hit" + key].mean(),
                    )
                )
        result.append(record)
        if name == "old":
            continue
        day = d[d["sample"] == name]
        intervals += uncertainty(z, day, name)
        if name == "main":
            for first in range(2005, 2025, 5):
                y = z[z.signal.dt.year.between(first, first + 4)]
                b = day[day.index.year.isin(range(first, first + 5))]
                blocks.append(
                    dict(
                        first=first,
                        last=first + 4,
                        events=len(y),
                        probability_error=err(y, "p").mean(),
                        walk_error=err(y, "walk").mean(),
                        ou_error=err(y, "ou").mean(),
                        **metrics(b.candidate),
                    )
                )
    for file, data in [
        ("forecast_quality", result),
        ("horizons", times),
        ("calibration", calib),
        ("intervals", intervals),
        ("subperiods", blocks),
    ]:
        pd.DataFrame(data).to_csv(OUT / (file + ".csv"), index=False)
    frame = pd.DataFrame(intervals).query("sample=='main'")
    out = []
    for field in CLAIMS:
        sl = frame[frame.measure == field]
        assert len(sl) == 3
        out.append(
            dict(
                claim=field,
                effect=sl.estimate.iloc[0],
                low=min(sl.low_sim),
                high=max(sl.high_sim),
                verdict="supported"
                if min(sl.low_sim) > 0
                else "opposite"
                if max(sl.high_sim) < 0
                else "uncertain",
            )
        )
    a = pd.DataFrame(out)
    a.to_csv(OUT / "decisions.csv", index=False)
    print(a.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
