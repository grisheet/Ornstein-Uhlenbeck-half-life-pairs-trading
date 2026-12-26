"""Recreate the cross-universe experiment. Writes exclusively to runs/."""

import json
import argparse
import platform
import pandas as pd
import numpy as np
from core import (
    PRIVATE,
    ROOT,
    ENTRY,
    REF,
    OUT,
    digest,
    require,
    summary,
    ERAS,
    GROUPS,
    GZIP,
    verify_subsets,
)
from prediction import load, annual
from clockbook import stream, compare
from inference import growth, intervals, years, sensitivity, quarterly

RULES = {
    "base": ("normal", 1),
    "joint": ("joint", 1),
    "double": ("double", 1),
    "late": ("late", 1),
    "friction": ("friction", 1),
    "four": ("normal", 4),
    "four_joint": ("joint", 4),
    "all": ("normal", 1),
}
OMIT = {"no_trades": [2008], "no_2008": [2008], "no_crisis": [2007, 2008, 2009]}


def subset(t, group, start):
    g = t.book.isin(["upper", "lower"]) if group == "combined" else t.book.eq(group)
    return t[g & t.signal.dt.year.between(start, start + 19)]


def replay(q, dates, path, key, rule, case, hold, outputs):
    all_pairs = rule == "all"
    d, orders = stream(q, dates, path, case, hold, all_pairs)
    if case != "friction":
        compare(q, dates, path, d, orders, case, hold, all_pairs)
    else:
        # Verify friction accounting from turnover and start-of-day short value.
        for r in orders[orders.status.isin(["filled", "gap"])].itertuples():
            j = dates.get_loc(r.end) - dates.get_loc(r.fill_date)
            before = np.r_[1, np.cumprod(1 + path[r.index, 2 : j + 1, 1])]
            short = abs(path[r.index, 1, 3] * r.qty_short) * before.sum()
            np.testing.assert_allclose(
                r.net, r.pnl - r.turnover * 0.0025 - 4 - short * 0.1 / 252, atol=1.0e-9
            )
    combos = verify_subsets(orders, q, path, dates)
    stats = summary(d, orders)
    year_count = 20 - len(OMIT.get(rule, []))
    outputs["accounts"].append(
        dict(
            **key,
            rule=rule,
            signals=len(q),
            scored=q.eligible.sum(),
            approvals=(q.eligible & q.full.gt(0)).sum(),
            years=year_count,
            net_per_year=d.ret.sum() / year_count,
            turnover=orders.turnover.sum(),
            subsets=combos,
            **stats,
        )
    )
    outputs["daily"].append(d.assign(**key, rule=rule))
    if len(orders):
        outputs["orders"].append(orders.assign(**key, rule=rule))
    return d, orders


def run(verify=False):
    OUT.mkdir(exist_ok=True)
    f, path, dates = load()
    t, folds, models = annual(f, path, dates)
    data = {
        k: []
        for k in [
            "accounts",
            "years",
            "sensitivity",
            "intervals",
            "daily",
            "orders",
            "crisis",
            "quality",
        ]
    }
    fitted = {}
    for name in ["no_2008", "no_crisis"]:
        fitted[name] = annual(f, path, dates, omit=OMIT[name])[0]
    control = pd.read_csv(ENTRY / "reference/guard.csv")
    for start in ERAS:
        clock = dates[(dates.year >= start) & (dates.year < start + 20)]
        for group in GROUPS:
            print("Replay", group, start, flush=True)
            q = subset(t, group, start)
            key = dict(group=group, start=start)
            books = {}
            for rule, (case, hold) in RULES.items():
                d, ledger = replay(q, clock, path, key, rule, case, hold, data)
                books[rule] = d
                if rule == "base":
                    base = ledger
                if group == "combined" and start == 2005 and rule in ["base", "joint"]:
                    row = control[
                        (control.group == "combined")
                        & control.model.eq("early")
                        & control.guard
                        & control.case.eq(case)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        growth(d.ret), row.total, atol=1e-11, rtol=0
                    )
                    require(
                        data["accounts"][-1]["trades"] == row.trades,
                        "Old trade count mismatch",
                    )
            n = base.status.isin(["filled", "gap"]).sum()
            data["years"].extend(years(group, start, books))
            data["sensitivity"].append(sensitivity(group, start, base, books))
            g = q[q.eligible]
            selected = g[g.full.gt(0)]
            marks = path[g.index, 1:3]
            data["quality"].append(
                dict(
                    **key,
                    signals=len(q),
                    scored=len(g),
                    selected=len(selected),
                    complete=(
                        np.isfinite(marks).all((1, 2))
                        & (marks[:, :, 2:] > 0).all((1, 2))
                        & (marks[:, :, :2] > -1).all((1, 2))
                    ).sum(),
                    forecast_error=np.mean((g.full - g.outcome) ** 2),
                    constant_error=np.mean((g.constant - g.outcome) ** 2),
                    expected=selected.full.mean(),
                    realized=selected.outcome.mean(),
                    all_realized=g.outcome.mean(),
                )
            )
            if group in ("leaders", "small"):
                data["intervals"].extend(
                    intervals(group, start, quarterly(q, books), n)
                )
            if start == 2005:
                for variant, skip in OMIT.items():
                    alt = subset(fitted.get(variant, t), group, start).copy()
                    alt.loc[alt.signal.dt.year.isin(skip), "eligible"] = False
                    d, ledger = replay(
                        alt, clock, path, key, variant, "normal", 1, data
                    )
                    stay = ~q.signal.dt.year.isin(skip)
                    changes = (q.full.gt(0) != alt.full.gt(0)) & stay
                    data["crisis"].append(
                        dict(
                            **key,
                            variant=variant,
                            removed_years=len(skip),
                            changed_signs=changes.sum(),
                            removed_approvals=(q.full.gt(0) & ~stay).sum(),
                            total=growth(d.ret),
                            annual=d.ret.sum() / (20 - len(skip)),
                            trades=ledger.status.isin(["filled", "gap"]).sum(),
                        )
                    )
    for name in ["daily", "orders"]:
        pd.concat(data.pop(name), ignore_index=True).to_csv(
            OUT / (name + ".csv.gz"), index=False, compression=GZIP
        )
    t.to_csv(OUT / "forecasts.csv.gz", index=False, compression=GZIP)
    frames = {k: pd.DataFrame(v) for k, v in data.items()}
    frames["coverage"] = pd.read_csv(PRIVATE / "coverage.csv")
    frames["folds"] = folds
    for k, v in frames.items():
        name = k + ".csv"
        v.to_csv(OUT / name, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / name), pd.read_csv(REF / name), atol=1e-10, rtol=1e-8
            )
    (OUT / "models.json").write_text(json.dumps(models, sort_keys=True))
    manifest = dict(
        plan=digest(ROOT / "PLAN.md"),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        inputs=digest(PRIVATE / "hashes.json"),
        baseline=digest(ENTRY / "reference/early_models.json"),
        code={
            str(k.relative_to(ROOT.parent)): digest(k)
            for folder in [ROOT, ENTRY]
            for k in sorted(folder.glob("*.py"))
        },
        tables={k: digest(OUT / (k + ".csv")) for k in frames},
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    a = frames["accounts"]
    print(
        a.pivot(index=["group", "start"], columns="rule", values="total")
        .round(5)
        .to_string()
    )
    print(
        a[a.rule == "base"][
            [
                "group",
                "start",
                "scored",
                "trades",
                "gaps",
                "basis_flags",
                "peak_beta",
                "active",
                "profit",
            ]
        ].to_string(index=False)
    )
    if verify:
        print("Verified every reference table.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
