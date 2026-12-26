"""Reconstruct signal-time inputs from 252 returns and the market series."""

import numpy as np
from audit import check


def inputs(history, market):
    """Long is the laggard. Market contains equal-weight daily mean log returns."""
    r = np.asarray(history, float)
    m = np.asarray(market, float)
    check(r.shape == (252, 2) and m.shape == (252,), "Need 252 sessions")
    check(
        np.isfinite(r).all() and (r > -1).all() and np.isfinite(m).all(), "Bad snapshot"
    )
    log = np.log1p(r)
    changes = log[:, 0] - log[:, 1]
    level = np.cumsum(changes)
    design = np.column_stack([np.ones(251), -level[:-1]])
    coeff = np.linalg.lstsq(design, changes[1:], rcond=None)[0]
    drift, speed = coeff
    check(speed > 0, "Non-reverting estimate")
    diff = level[-1] - drift / speed
    noise = np.linalg.norm(changes[1:] - design @ coeff) / np.sqrt(249)
    check(diff < 0 and noise > 1e-12, "Incorrect orientation or zero noise")
    distance = -diff / noise
    return np.array(
        [
            np.log(distance),
            distance * np.sqrt(2 * speed),
            np.log(speed),
            changes[-20:].std() / noise,
            -changes[-5:].sum() / (noise * np.sqrt(5)),
            np.corrcoef(log[-42:].T)[0, 1],
            m[-20:].std() / max(m.std(), 1e-8),
        ]
    )


def score(frame, trained):
    """Score an already-selected historical signal without loading any future marks."""
    import pandas as pd
    from models import estimate, regimes, predict, HORIZONS

    dates = pd.DatetimeIndex(pd.to_datetime(frame.date, errors="raise"))
    check(
        len(dates) == 252
        and dates.is_monotonic_increasing
        and dates.is_unique
        and (dates.dayofweek < 5).all(),
        "Invalid trading sessions",
    )
    year = str(dates[-1].year)
    check(year in trained, "No frozen fold for that year")
    legs = frame[["long_return", "short_return"]].to_numpy(float)
    row = inputs(legs, frame.market_log_return)
    check(
        2 < row[1] < 3.5 and 2 <= np.log(2) / np.exp(row[2]) <= 60,
        "Outside signal range",
    )
    ols, state = estimate(legs[None])
    drop, stress = regimes(legs[None])
    beta = np.clip(state[0][0], 0.25, 2)
    x = np.r_[row, float(drop[0]), float(stress[0]), beta]
    model = {key: np.asarray(v) for key, v in trained[year].items()}
    pred = predict(model, x[None])[0][0]
    check(np.isfinite(pred).all(), "Undefined forecast")
    return dict(
        date=str(dates[-1].date()),
        ols=float(ols[0]),
        kalman=float(beta),
        correlation_drop=bool(drop[0]),
        volatility_stress=bool(stress[0]),
        probabilities={
            int(d): dict(
                zip(("target", "stop", "unresolved"), map(float, p), strict=True)
            )
            for d, p in zip(HORIZONS, pred, strict=True)
        },
    )


if __name__ == "__main__":
    import argparse
    import json
    import pandas as pd
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    models = json.loads((Path(__file__).parent / "reference/models.json").read_text())
    print(
        json.dumps(
            score(pd.read_csv(args.csv, float_precision="round_trip"), models), indent=2
        )
    )
