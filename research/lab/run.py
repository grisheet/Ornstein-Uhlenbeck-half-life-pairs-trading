"""Run the locked development comparison. Write only to the local runs directory."""

import json
import argparse
import platform
import scipy
import numpy as np
import pandas as pd
from audit import check
from models import estimate
from prepare import ROOT, PRIVATE, digest, FEATURES
from snapshot import inputs, score
from evaluation import forecast, diagnostics, intervals
from replay import replay
from reconcile import reconcile

OUT = ROOT / "runs"
REF = ROOT / "reference"


def load():
    check(
        digest(ROOT / "PLAN.md") == (ROOT / "PLAN.sha256").read_text().split()[0],
        "Plan changed",
    )
    checks = json.loads((PRIVATE / "checksums.json").read_text())
    for name, expected in checks.items():
        check(digest(PRIVATE / name) == expected, f"Input changed {name}")

    def read(name, *dates):
        return pd.read_csv(
            PRIVATE / (name + ".csv.gz"),
            parse_dates=list(dates),
            float_precision="round_trip",
        )

    t = read("events", "quarter", "signal", "mature")
    dates = pd.DatetimeIndex(read("calendar", "date").date)
    idx = dates.get_indexer(t.signal)
    check(
        dates.is_unique
        and dates.is_monotonic_increasing
        and (idx >= 0).all()
        and (dates[idx + 22] == t.mature).all(),
        "Misaligned maturity",
    )
    with np.load(PRIVATE / "arrays.npz") as f:
        hist, path, market = f["hist"], f["path"], f["market"]
    check(
        hist.shape == (len(t), 252, 2) and path.shape == (len(t), 22, 4),
        "Shape mismatch",
    )
    rebuilt = np.array([inputs(h, m) for h, m in zip(hist, market, strict=True)])
    np.testing.assert_allclose(rebuilt, t[FEATURES].to_numpy(), atol=1.0e-10, rtol=0)
    return (
        market,
        t,
        dates,
        hist,
        path,
        json.loads((PRIVATE / "direct.json").read_text()),
        read("previous"),
        read("ledger", "entry", "exit"),
        read("daily", "date"),
    )


def run(verify=False):
    OUT.mkdir(exist_ok=True)
    market, t, dates, hist, path, old, previous, ledger, base = load()
    ols, state = estimate(hist)
    f, folds, models = forecast(t, dates, hist, path, ols, state, old, previous)
    metrics, calibration = diagnostics(f)
    if verify:
        trained = json.loads((REF / "models.json").read_text())
        for year, m in models.items():
            for k, v in m.items():
                np.testing.assert_allclose(
                    trained[str(year)][k], v, atol=1e-7, rtol=1e-7
                )
        # Replay each evaluation row as a standalone signal, with zero future fields.
        rowids = pd.Index(t.eid).get_indexer(f.eid)
        positions = dates.get_indexer(f.signal)
        observed = []
        for i, pos in zip(rowids, positions, strict=True):
            snap = pd.DataFrame(
                dict(
                    date=dates[pos - 251 : pos + 1],
                    long_return=hist[i, :, 0].astype(float),
                    short_return=hist[i, :, 1].astype(float),
                    market_log_return=market[i],
                )
            )
            result = score(snap, trained)
            observed.append(
                [
                    result["ols"],
                    result["kalman"],
                    *[
                        v
                        for probs in result["probabilities"].values()
                        for v in probs.values()
                    ],
                ]
            )
        cols = [
            "ols",
            "kalman",
            *[
                f"hazard_{key}{h}"
                for h in [5, 10, 20]
                for key in ("target", "stop", "unresolved")
            ],
        ]
        np.testing.assert_allclose(observed, f[cols], atol=1e-8, rtol=0)
        snap.to_csv(OUT / "example.csv", index=False)
        print("Verified standalone signal snapshots", len(observed))
    accounts, daily, trades = replay(t, path, state, ols, ledger, base)
    reconcile(t, hist, path, trades, daily)
    evidence = intervals(f, daily)
    daily["year"] = daily.date.dt.year
    yearly = (
        (
            daily.assign(growth=1 + daily.ret)
            .groupby(["group", "case", "method", "year"])
            .growth.prod()
            - 1
        )
        .rename("total")
        .reset_index()
    )
    public = dict(
        folds=folds,
        metrics=metrics,
        calibration=calibration,
        accounts=accounts,
        intervals=evidence,
        years=yearly,
    )
    for name, data in public.items():
        file = name + ".csv"
        data.to_csv(OUT / file, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / file), pd.read_csv(REF / file), rtol=1e-8, atol=1e-12
            )
    for name, data in [("daily", daily), ("trades", trades), ("signals", f)]:
        data.to_csv(
            OUT / (name + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    (OUT / "models.json").write_text(json.dumps(models, sort_keys=True))
    manifest = dict(
        python=platform.python_version(),
        scipy=scipy.__version__,
        pandas=pd.__version__,
        numpy=np.__version__,
        inputs=digest(PRIVATE / "checksums.json"),
        plan=digest(ROOT / "PLAN.md"),
        code={p.name: digest(p) for p in sorted(ROOT.glob("*.py"))},
        results={k: digest(OUT / (k + ".csv")) for k in public},
    )
    (OUT / "run.json").write_text(json.dumps(manifest, indent=2))
    print(metrics[metrics.slice == "all"].to_string(index=False))
    print(
        accounts[
            [
                "group",
                "method",
                "case",
                "total",
                "pnl",
                "common",
                "spread",
                "fees",
                "borrow",
            ]
        ].to_string(index=False)
    )
    print("Pass across both groups and both block lengths")
    print(evidence.groupby("metric").positive.all().to_string())
    if verify:
        print("All six aggregate tables matched their references.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
