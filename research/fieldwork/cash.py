"""Cash hurdle and internal factor attribution. See the separate CASH.md protocol."""

import argparse
from statistics import NormalDist
import numpy as np
import pandas as pd
from base import ROOT, PRIVATE, REF, require, check_inputs, digest, save
from regimes import samples, PRIMARY
from clockbook import stream

FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
LAGS = (5, 22)
Z = NormalDist().inv_cdf(1 - 0.05 / (2 * 2 * 2 * len(LAGS)))


def finance(ret, exposure, rf, drag):
    require(
        len(ret) == len(exposure) == len(rf)
        and np.isfinite([ret, exposure, rf]).all()
        and (exposure >= 0).all()
        and (exposure <= 1).all(),
        "Unexpected funding inputs",
    )
    cash = 1 - np.r_[0.0, exposure[:-1]]
    return ret + cash * (rf - drag / 1e4 / 252)


def compounded(r):
    require(np.isfinite(r).all() and (r > -1).all(), "Nonpositive terminal wealth")
    return np.expm1(np.log1p(r).sum())


def breakeven(ret, exposure, rf):
    hurdle = compounded(rf)

    def margin(bp):
        return compounded(finance(ret, exposure, rf, bp)) - hurdle

    lower, upper = -1000.0, 1000.0
    require(margin(lower) > 0 > margin(upper), "Cannot bracket cash hurdle")
    for _ in range(52):
        mid = (lower + upper) / 2
        if margin(mid) > 0:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2


def intercept(y, f, lag):
    x = np.column_stack([np.ones(len(y)), f])
    n, k = x.shape
    require(
        n > k and 0 <= lag < n and np.isfinite(y).all() and np.isfinite(x).all(),
        "Invalid regression",
    )
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    require(rank == k, "Rank-deficient factors")
    residual = y - x @ b
    # Influence of each day's residual on the fitted constant.
    weights = x @ np.linalg.solve(x.T @ x, np.eye(k)[:, 0])
    influence = weights * residual
    variance = influence @ influence
    for j in range(1, lag + 1):
        variance += 2 * (1 - j / (lag + 1)) * (influence[j:] @ influence[:-j])
    require(variance >= 0, "Negative HAC variance")
    se = np.sqrt(variance * n / (n - k))
    return b, se


def run(verify=False):
    check_inputs(verify)
    for line in (ROOT / "CASH.sha256").read_text().splitlines():
        expected, name = line.split()
        require(digest(ROOT / name) == expected, "Changed cash study")
    factors = pd.read_csv(
        PRIVATE / "factors.csv.gz",
        parse_dates=["date"],
        index_col="date",
        float_precision="round_trip",
    ).loc["2005":"2024"]
    ref = (
        pd.read_csv(REF / "execution.csv")
        .query("policy=='candidate' and start==2005")
        .set_index(["group", "case"])
    )
    costs = []
    risk = []
    for key, t, p, dates in samples(verify):
        if (
            key["start"] != 2005
            or key["segment"] != "standard"
            or key["group"] not in PRIMARY
        ):
            continue
        group = key["group"]
        require(
            factors.index.equals(dates) and dates.is_unique, "Factor session mismatch"
        )
        rf = factors.RF.to_numpy()
        hurdle = compounded(rf)
        for case in ("normal", "joint"):
            d, _ = stream(t.assign(full=t.candidate), dates, p, case, 4, False)
            ret, gross = d.ret.to_numpy(), d.gross.to_numpy()
            base = compounded(ret)
            np.testing.assert_allclose(
                base, ref.loc[(group, case), "total"], atol=1e-12, rtol=0
            )
            threshold = breakeven(ret, gross, rf)
            for drag in (0, 10, 25, 50):
                r = finance(ret, gross, rf, drag)
                total = compounded(r)
                costs.append(
                    dict(
                        group=group,
                        case=case,
                        drag_bp=drag,
                        sessions=len(r),
                        cash=hurdle,
                        uncredited=base,
                        total=total,
                        advantage=total - hurdle,
                        relative=(1 + total) / (1 + hurdle) - 1,
                        break_even_bp=threshold,
                    )
                )
            y = finance(ret, gross, rf, 0) - rf
            for lag in LAGS:
                b, se = intercept(y, factors[FACTORS].to_numpy(), lag)
                risk.append(
                    dict(
                        group=group,
                        case=case,
                        lag=lag,
                        alpha=252 * b[0],
                        se=252 * se,
                        lower=252 * (b[0] - Z * se),
                        upper=252 * (b[0] + Z * se),
                        **dict(zip(FACTORS, b[1:], strict=True)),
                    )
                )
    costs = pd.DataFrame(costs)
    risk = pd.DataFrame(risk)
    require(len(costs) == 16 and len(risk) == 8, "Incomplete cash review")
    save("cash", costs, verify)
    save("attribution", risk, verify)
    print(costs.to_string(index=False))
    print(risk.iloc[:, :7].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
