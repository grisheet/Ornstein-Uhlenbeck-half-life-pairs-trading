"""Internal replication via augmented least squares and independent terminal wealth formulas."""

import argparse
import numpy as np
import pandas as pd
from base import check_inputs, require, save
from regimes import train, forecast, scorecard, check_models
from estimation import historical_inputs, fund_inputs
from settle import unit_return


def arrays(frame):
    names = "distance deviation speed risk jump direction common correlation corr_change vol_ratio market_stress sensitivity slope_change".split()
    base = frame[names].to_numpy(float)
    # OU horizon via independently reconstructed half-life.
    half = 2 * np.log(2) * (np.exp(frame.distance) / frame.deviation) ** 2
    raw = frame.gap * (2 ** (-1 / half) - 2 ** (-5 / half))
    stress = (frame.market_stress >= 1.5).to_numpy()
    unstable = ((frame.corr_change <= -0.25) | (abs(frame.slope_change) > 3)).to_numpy()
    links = np.column_stack([raw, frame.jump, frame.risk])
    return np.column_stack(
        [
            base,
            raw,
            stress,
            unstable,
            links * stress[:, None],
            links * unstable[:, None],
        ]
    )


def targets(paths):
    pay = np.empty(len(paths))
    moves = np.full(len(paths), np.nan)
    for i, p in enumerate(paths):
        u = unit_return(p[1:6])
        pay[i] = u["net"]
        if u["status"] == "filled":
            a, b = (1 + p[2:6, :2]).prod(axis=0)
            moves[i] = np.log(a) - np.log(b)
    return pay, moves


def least_squares(x, y, days, test):
    _, idx, count = np.unique(np.asarray(days), return_inverse=True, return_counts=True)
    weights = count[idx] ** (-0.5)
    weights /= weights.sum()
    center = np.average(x, weights=weights, axis=0)
    dev = np.maximum(
        1e-6, np.sqrt(np.average((x - center) ** 2, weights=weights, axis=0))
    )

    def matrix(a):
        return np.column_stack([np.ones(len(a)), np.clip((a - center) / dev, -5, 5)])

    penalty = np.eye(x.shape[1] + 1)[1:] * np.sqrt(0.5)
    a = np.vstack([matrix(x) * np.sqrt(weights[:, None]), penalty])
    b = np.r_[np.clip(y, -0.10, 0.10) * np.sqrt(weights), np.zeros(len(penalty))]
    w, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    require(rank == a.shape[1], "Singular augmented design")
    return matrix(test) @ w


def run(verify=False):
    check_inputs(verify)
    (tr, paths, clock), sets = historical_inputs()
    models, heads = train(tr, paths, clock)
    check_models(heads)
    x = arrays(tr)
    y, change = targets(paths)
    rows = []
    for dataset, (t, p) in [("history", sets["ou"]), ("IJR", fund_inputs()[0]["ou"])]:
        q = forecast(t, models, heads)
        truth = scorecard(q, p)
        pay, moves = targets(p[q.eligible])
        np.testing.assert_allclose(truth.net, pay, rtol=0, atol=1e-12)
        np.testing.assert_allclose(truth.actual, moves, rtol=0, atol=1e-12)
        for year, sub in truth.groupby(truth.signal.dt.year):
            fit = min(year, 2025)
            cutoff = clock[clock.year < fit][-5]
            mask = (tr.signal.dt.year >= fit - 15) & (tr.mature < cutoff)
            require(
                mask.sum() >= 250 and tr.mature[mask].max() < sub.signal.min(),
                "Unqualified fit",
            )
            a = arrays(sub)
            for name, target, factor in [("candidate", y, 1), ("movement", change, 2)]:
                use = mask & np.isfinite(target)
                other = factor * least_squares(
                    x[use], target[use] / factor, tr.signal[use], a
                )
                np.testing.assert_allclose(other, sub[name], rtol=0, atol=1e-10)
                rows.append(
                    dict(
                        dataset=dataset,
                        year=year,
                        fit=fit,
                        head=name,
                        train=use.sum(),
                        forecasts=len(sub),
                        complete=sub.actual.notna().sum(),
                        decisions_changed=int(((other > 0) != (sub[name] > 0)).sum()),
                    )
                )
    out = pd.DataFrame(rows)
    require(out.decisions_changed.sum() == 0, "Disagreement on sign")
    save("refits", out, verify)
    print(
        out.groupby(["dataset", "head"])[
            ["forecasts", "complete", "decisions_changed"]
        ].sum()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
