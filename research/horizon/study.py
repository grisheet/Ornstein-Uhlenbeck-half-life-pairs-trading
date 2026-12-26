"""Fit forecasts, replay each account, and audit against prior and independent calculations."""

import argparse
import json
import numpy as np
import pandas as pd
from foundation import (
    PRIVATE,
    ROOT,
    REF,
    RUN,
    TRANSFER,
    ENTRY,
    SCHEDULE,
    digest,
    check_plan,
    require,
)
from estimation import historical_inputs, fund_inputs, learn, validate, predict
from measurement import experiment, legacy_checks, losses
from uncertainty import intervals
from core import label
from settle import unit_return


def audit_signal(t, p):
    """Cross-check exponent and returns using the OU identities and compounded leg values."""
    theta = 0.5 * (t.deviation / np.exp(t.distance)) ** 2
    np.testing.assert_allclose(np.log(theta), t.speed, rtol=0, atol=1e-11)
    half = np.log(2) / theta
    require(half.between(2, 60).all(), "Half-life outside selection range")
    for h in [1, 4]:
        ref = [unit_return(path[1 : h + 2]) for path in p]
        np.testing.assert_allclose(
            label(p, h), [r["net"] for r in ref], atol=1e-12, rtol=0
        )
    full = np.array([r["status"] == "filled" for r in ref])
    evaluated = losses(t, p)
    np.testing.assert_array_equal(full[t.eligible], evaluated.complete)
    use = full & t.eligible.to_numpy()
    daily = 1 + p[use, 1:6, :2]
    spread = np.log(np.cumprod(daily[:, :, 0] / daily[:, :, 1], axis=1))
    held = spread[:, -1] - spread[:, 0]
    predicted = t.gap[use].to_numpy() * (
        2 ** (-1 / half[use].to_numpy()) - 2 ** (-5 / half[use].to_numpy())
    )
    valid = evaluated[evaluated.complete.eq(1)]
    np.testing.assert_allclose(valid.observed, held, rtol=0, atol=1e-12)
    np.testing.assert_allclose(valid.expected, predicted, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        valid.gain_ou, predicted * (2 * held - predicted), rtol=0, atol=1e-12
    )


def keys():
    files = [
        ROOT / "PLAN.md",
        SCHEDULE,
        ENTRY / "reference/early_models.json",
        TRANSFER / "reference/calendar_accounts.csv",
        TRANSFER / "inputs/hashes.json",
        TRANSFER / "inputs/late_hashes.json",
        PRIVATE / "historical.json",
        PRIVATE / "fund.json",
    ]
    return {str(f.relative_to(ROOT.parent)): digest(f) for f in files}


def run(verify=False, save_orders=False):
    check_plan()
    RUN.mkdir(exist_ok=True)
    if save_orders:
        (RUN / "orders").mkdir(exist_ok=True)
    hashes = keys()
    if verify:
        require(
            hashes == json.loads((REF / "sources.json").read_text()),
            "Source fingerprints changed",
        )
    (RUN / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")
    tr, archive = historical_inputs()
    fitted, folds = learn(*tr)
    (RUN / "models.json").write_text(
        json.dumps(fitted, indent=2, allow_nan=False) + "\n"
    )
    fund, clock, coverage = fund_inputs()
    outputs = {k: [] for k in ("accounts", "scores", "years", "quarters")}
    for sets, calendar, starts in [
        (archive, tr[2], [1985, 2005]),
        (fund, clock, [2025]),
    ]:
        for kind, (t, p) in sets.items():
            validate(t, p, calendar)
            t = predict(t, fitted, kind)
            if kind == "ou":
                audit_signal(t, p)
            sets[kind] = (t, p)
        experiment(sets, calendar, starts, outputs, save_orders)
    results = {k: pd.DataFrame(rows) for k, rows in outputs.items()}
    legacy_checks(results["accounts"])
    require(len(results["accounts"]) == 180, "Incomplete account grid")
    results.update(
        folds=folds,
        coverage=coverage,
        intervals=intervals(results["quarters"], results["accounts"]),
    )
    for key, frame in results.items():
        name = key + ".csv"
        frame.to_csv(RUN / name, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(RUN / name, float_precision="round_trip"),
                pd.read_csv(REF / name, float_precision="round_trip"),
                rtol=1e-9,
                atol=1e-12,
            )
    print("Matched 48 earlier controls and both ledgers for 180 accounts.")
    print(results["intervals"].groupby("endpoint")[["passed", "adverse"]].sum())
    if verify:
        print(f"Matched all {len(results)} reference tables.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Require the original snapshots and identical results",
    )
    cli.add_argument(
        "--save-orders", action="store_true", help="Write private simulated order logs"
    )
    args = cli.parse_args()
    run(args.verify, args.save_orders)
