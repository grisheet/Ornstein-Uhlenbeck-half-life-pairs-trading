"""Replay all historical accounts. No live orders or network dependencies."""

import argparse
import json
import platform
import pandas as pd
import numpy as np
from source import load, ROOT, OUT, REF, IN, GZIP, digest
from forecast import walk, SCENARIOS
from portfolio import account, BOOKS, POLICIES, select_book, summary
from checkbook import reconcile
from diagnose import timing, cost_sensitivity
from evidence import forecasts, intervals, periods, comparisons, influence, PRIMARY


def run(verify=False):
    OUT.mkdir(exist_ok=True)
    f, h, m, p, days, old = load()
    t, models, folds = walk(f, h, m, p, days["rank"])
    tables = {
        k: []
        for k in [
            "accounts",
            "calendar",
            "forecasts",
            "comparison",
            "intervals",
            "influence",
            "missing",
            "status",
        ]
    }
    daily, ledgers = [], []
    for group in BOOKS:
        q, dates = select_book(t, days, group)
        print("Replay", group, len(q), flush=True)
        tables["forecasts"].extend(forecasts(q, group))
        books = {}
        for policy in POLICIES:
            for case in SCENARIOS if policy == "selected" else ["normal"]:
                key = dict(group=group, policy=policy, case=case)
                d, ledger = account(q, dates, p, policy, case)
                reconcile(d, ledger, t, p, case)
                books[policy, case] = d
                daily.append(d.assign(**key))
                if len(ledger):
                    ledgers.append(ledger.assign(**key))
                stat = summary(d, ledger)
                tables["accounts"].append({**key, **stat})
                for status, n in ledger.status.value_counts().items():
                    tables["status"].append(dict(**key, status=status, count=n))
                if policy == "selected" and case == "normal":
                    tables["influence"].append(influence(ledger, group))
                if (
                    policy == "selected"
                    and stat["gaps"]
                    and case in ["normal", "joint"]
                ):
                    for penalty in [0.0, 0.10, 0.30, 1.0]:
                        sens, orders = account(q, dates, p, policy, case, penalty)
                        reconcile(sens, orders, t, p, case, penalty)
                        tables["missing"].append(
                            dict(
                                **key,
                                penalty=penalty,
                                total=sens.nav.iloc[-1] / 1e5 - 1,
                                gap_pnl=orders.net[orders.status == "gap"].sum(),
                            )
                        )
        tables["comparison"].append(comparisons(books, old, group))
        tables["calendar"].extend(periods(books, group))
        if group in PRIMARY:
            tables["intervals"].extend(intervals(q, books, group))
    frames = {k: pd.DataFrame(a) for k, a in tables.items()}
    frames["folds"] = folds
    frames["timing"] = timing(t, p)
    frames["costs"] = cost_sensitivity(pd.concat(ledgers))
    for k, frame in frames.items():
        filename = k + ".csv"
        frame.to_csv(OUT / filename, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / filename),
                pd.read_csv(REF / filename),
                atol=1e-11,
                rtol=1e-8,
            )
    for k, frame in [
        ("daily", pd.concat(daily)),
        ("orders", pd.concat(ledgers)),
        ("signals", t),
    ]:
        frame.to_csv(OUT / (k + ".csv.gz"), index=False, compression=GZIP)
    (OUT / "models.json").write_text(json.dumps(models, sort_keys=True))
    if verify:
        reference = json.loads((REF / "models.json").read_text())
        for year, fits in models.items():
            for method, model in fits.items():
                for field in ("coef", "center", "scale"):
                    np.testing.assert_allclose(
                        model[field], reference[str(year)][method][field], atol=1e-10
                    )
    manifest = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        code={k.name: digest(k) for k in sorted(ROOT.glob("*.py"))},
        design=digest(ROOT / "DESIGN.md"),
        source=digest(IN / "sha256.json"),
        results={k: digest(OUT / (k + ".csv")) for k in frames},
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(frames["comparison"].to_string(index=False))
    print(
        frames["intervals"].groupby(["group", "endpoint"]).pass_positive.all().unstack()
    )
    if verify:
        print("Verified all tables and coefficients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
