"""Audit existing signals against raw prefixes. Post-close marks never enter the regression."""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "horizon"))
from panels import historical  # noqa: E402
from estimation import historical_inputs  # noqa: E402


def regress(y, x):
    a = x - x.mean()
    b = y - y.mean()
    slope = (a @ b) / (a @ a)
    delta = b - slope * a
    return slope, np.linalg.norm(delta) ** 2 / (len(a) - 2) / (a @ a)


def independent(pair, m):
    """Scalar re-estimation with 252 returns, both windows ending on the decision date."""
    if pair.shape != (252, 2) or len(m) != 252:
        raise ValueError("Unexpected history")
    y, x = np.log1p(pair.astype(float)).T
    diff = y - x
    level = np.cumsum(diff)
    slope, intercept = np.linalg.lstsq(
        np.column_stack([level[:-1], np.ones(251)]), diff[1:], rcond=None
    )[0]
    theta = -slope
    noise = np.linalg.norm(diff[1:] - slope * level[:-1] - intercept) / np.sqrt(249)
    gap = intercept / theta - level[-1]
    recent = np.corrcoef(y[-63:], x[-63:])[0, 1]
    past = np.corrcoef(y[:-63], x[:-63])[0, 1]
    a, av = regress(y[-21:], x[-21:])
    b, bv = regress(y[:-21], x[:-21])
    by = regress(y[-126:], m[-126:])[0]
    bx = regress(x[-126:], m[-126:])[0]
    squared = x * x + y * y
    return dict(
        distance=np.log(gap / noise),
        deviation=gap * np.sqrt(2 * theta) / noise,
        speed=np.log(theta),
        risk=np.std(diff[-63:], ddof=1) / 2,
        jump=-diff[-1] / noise,
        direction=-sum(diff[-5:]) / np.sqrt(5) / noise,
        common=(y[-1] + x[-1]) / 2,
        correlation=recent,
        corr_change=recent - past,
        vol_ratio=np.sqrt(squared[-21:].mean() / squared[:-21].mean()),
        market_stress=np.std(m[-21:]) / np.std(m[:-21]),
        sensitivity=by - bx,
        slope_change=(a - b) / np.sqrt(max(av + bv, 1e-12)),
        beta_long=by,
        beta_short=bx,
        gap=gap,
    )


def validate(group, ids, dates, names, r, p):
    if not len(group):
        return 0
    pool = pd.Index(names.astype(str))
    use = (
        (p[251] >= 5)
        & ((p[:252] > 0).sum(0) >= 240)
        & np.all(np.isfinite(r[:252]) & (r[:252] > -1), 0)
    )
    mkt = r[:, use].astype(float)
    mkt = np.log1p(np.where(np.isfinite(mkt) & (mkt > -1), mkt, 0.0)).mean(1)
    values = []
    for t in group.itertuples():
        j = dates.get_loc(t.signal)
        ij = pool.get_indexer(ids.loc[t.eid, ["long", "short"]].astype(str))
        if j < 252 or min(ij) < 0 or not use[ij].all():
            raise ValueError("Ineligible or absent leg")
        # Pass only the pre-decision history including this close.
        values.append(independent(r[j - 251 : j + 1, ij], mkt[j - 251 : j + 1]))
    other = pd.DataFrame(values)
    actual = group[other.columns].to_numpy()
    np.testing.assert_allclose(other, actual, rtol=0, atol=1e-9)
    return float(np.abs(other.to_numpy() - actual).max())


def check(cache):
    (training, _, _), sets = historical_inputs()
    panel = sets["ou"][0]
    ids = pd.read_csv(
        ROOT / "fieldwork/inputs/crosswalk.csv.gz", dtype={"permno": str}
    ).pivot(index="eid", columns="side", values="permno")
    errors = []
    for q, group in training.groupby("quarter"):
        with np.load(cache / f"cache/rank-{q:%Y%m}.npz") as z:
            errors.append(
                validate(
                    group,
                    ids,
                    pd.DatetimeIndex(z["dates"]),
                    z["names"],
                    z["returns"],
                    z["prices"],
                )
            )
    print("Training", len(training), max(errors), flush=True)
    groups = panel.groupby(["book", "quarter"]).indices
    count = 0
    for dates, names, r, p, book, _ in historical(cache):
        group = panel.iloc[groups.get((book, dates[252]), [])]
        errors.append(validate(group, ids, dates, names, r, p))
        count += len(group)
    if (count, len(training)) != (8004, 6376):
        raise ValueError("Coverage mismatch")
    print("Evaluation", count, "Maximum absolute difference overall", max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    check(parser.parse_args().cache)
