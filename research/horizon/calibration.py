"""Post-study diagnostic. Only the four-session spread forecast is calibrated."""

import argparse
import json
import numpy as np
import pandas as pd
from foundation import REF, RUN, ROOT, check_plan, require, digest
from study import keys
from estimation import training_mask, historical_inputs, fund_inputs
from measurement import expected, by_quarter, PRIMARY
from uncertainty import DRAWS, LENGTHS, resample
from forecast import valid

COMPARISONS = ["raw", "zero", "prior"]
TAIL = 0.05 / (2 * len(COMPARISONS) * len(PRIMARY) * len(LENGTHS))


def check_calibration():
    check_plan()
    require(
        digest(ROOT / "CALIBRATION.md")
        == (ROOT / "CALIBRATION.sha256").read_text().split()[0],
        "Changed follow-up",
    )


def sample(t, p):
    ok = valid(p[:, 1:6]).all(1)
    outcomes = np.full(len(t), np.nan)
    gross = np.prod(1 + p[ok, 2:6, :2], axis=1)
    outcomes[ok] = np.log(gross[:, 0] / gross[:, 1])
    raw = expected(t.gap, np.exp(t.speed))[1]
    return t[["book", "signal"]].assign(raw=raw, observed=outcomes)


def multiplier(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(
        len(x) > 0 and np.isfinite(x).all() and np.isfinite(y).all(),
        "No valid calibration sample",
    )
    denom = x @ x
    return float(np.clip(x @ y / denom, 0, 1)) if denom > 0 else 0.0


def annual(t, p, dates):
    require(t.book.eq("rank").all(), "Wrong training group")
    s = sample(t, p)
    rows = []
    for yr in range(1985, 2026):
        mask, cutoff = training_mask(t, dates, yr)
        if mask.sum() < 250:
            continue
        clean = s[mask & s.observed.notna()]
        rows.append(
            dict(
                year=yr,
                embargo=cutoff,
                complete=len(clean),
                prior=clean.observed.mean(),
                factor=multiplier(clean.raw, clean.observed),
            )
        )
    return pd.DataFrame(rows)


def evaluate(sets, fits):
    s = sample(*sets)
    dates = s.signal.dt.year.clip(upper=2025)
    coefficients = fits.set_index("year")
    s["prior"] = dates.map(coefficients.prior)
    s["scaled"] = dates.map(coefficients.factor) * s.raw
    s["zero"] = 0.0
    s["segment"] = sets[0].window
    s["start"] = np.select([dates < 2005, dates < 2025], [1985, 2005], default=2025)
    s["group"] = s.book.replace({"upper": "combined", "lower": "combined"})
    s = s[s.observed.notna() & s.scaled.notna()].copy()
    s["n"] = 1
    for k in COMPARISONS + ["scaled"]:
        s["mse_" + k] = (s[k] - s.observed) ** 2
    for k in COMPARISONS:
        s["gain_" + k] = s["mse_" + k] - s.mse_scaled
    return s


def statistics(a):
    return np.divide(
        a[:, 1:], a[:, :1], out=np.full_like(a[:, 1:], np.nan), where=a[:, :1] > 0
    )


def diagnostic(table):
    rows = []
    for group in PRIMARY:
        q = table[table.group.eq(group)]
        np.testing.assert_array_equal(
            q.quarter, pd.period_range("2005Q1", "2024Q4", freq="Q").astype(str)
        )
        a = q[["n"] + ["gain_" + k for k in COMPARISONS]].to_numpy(float)
        point = statistics(a.sum(0, keepdims=True))[0]
        for width in LENGTHS:
            boot = resample(a, width, statistic=statistics)
            for i, k in enumerate(COMPARISONS):
                bad = (~np.isfinite(boot[:, i])).sum()
                lo, hi = (
                    np.quantile(boot[:, i], [TAIL, 1 - TAIL])
                    if not bad
                    else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        group=group,
                        block=width,
                        versus=k,
                        estimate=point[i],
                        low=lo,
                        high=hi,
                        invalid=bad,
                        draws=DRAWS,
                        passed=lo > 0,
                    )
                )
    return pd.DataFrame(rows)


def run(verify=False):
    check_calibration()
    if verify:
        require(
            keys() == json.loads((REF / "sources.json").read_text()),
            "Unmatched sources",
        )
    tr, archive = historical_inputs()
    fund, _, _ = fund_inputs()
    fits = annual(*tr)
    rows = pd.concat(
        [evaluate(data["ou"], fits) for data in [archive, fund]], ignore_index=True
    )
    keys_by = ["start", "segment", "group"]
    values = ["observed", "raw", "scaled", "prior", "zero"] + [
        "mse_" + k for k in COMPARISONS + ["scaled"]
    ]
    mean = rows.groupby(keys_by)[values].mean()
    mean["complete"] = rows.groupby(keys_by).size()
    mean["relative_error"] = mean.mse_scaled / mean.mse_zero - 1
    baseline = (
        pd.read_csv(REF / "scores.csv")
        .query("band=='all'")
        .set_index(keys_by)
        .loc[mean.index]
    )
    np.testing.assert_allclose(
        mean[["observed", "raw", "mse_raw", "mse_zero", "complete"]],
        baseline[["observed", "expected", "mse_ou", "mse_zero", "complete"]],
        atol=1e-12,
        rtol=0,
    )
    quarters = []
    for group in PRIMARY:
        r = rows.query("group==@group and start==2005 and segment=='standard'")
        b = by_quarter(
            r,
            "signal",
            ["n"] + ["gain_" + k for k in COMPARISONS],
            pd.period_range("2005Q1", "2024Q4", freq="Q"),
        )
        quarters.append(b.assign(group=group, quarter=b.index.astype(str)))
    blocks = pd.concat(quarters, ignore_index=True)
    summary = diagnostic(blocks)
    RUN.mkdir(exist_ok=True)
    for k, t in dict(
        scale=fits,
        calibration=mean.reset_index(),
        calibration_blocks=blocks,
        calibration_intervals=summary,
    ).items():
        name = k + ".csv"
        t.to_csv(RUN / name, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(RUN / name), pd.read_csv(REF / name), atol=1e-12, rtol=1e-9
            )
    print(mean.loc[(2005, "standard")].to_string())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
