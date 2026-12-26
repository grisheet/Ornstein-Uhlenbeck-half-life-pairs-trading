"""Calendar transfer on the previously excluded final weeks of each quarter."""

import argparse
import json
import numpy as np
import pandas as pd
from core import (
    require,
    digest,
    ROOT,
    PRIVATE,
    REF,
    OUT,
    ERAS,
    GROUPS,
    GZIP,
    label,
    score,
    account,
)
from prediction import load, annual
from inference import growth, quarterly, values, years, sensitivity
from transfer_run import subset, replay, OMIT


def late_sample(d):
    require(
        digest(ROOT / "LATE.md") == (ROOT / "LATE.sha256").read_text().split()[0],
        "Calendar plan changed",
    )
    for f, h in json.loads((PRIVATE / "late_hashes.json").read_text()).items():
        require(digest(PRIVATE / f) == h, "Changed calendar input")
    frame = pd.read_csv(
        PRIVATE / "late.csv.gz",
        parse_dates=["quarter", "signal"],
        float_precision="round_trip",
    )
    with np.load(PRIVATE / "late.npz") as z:
        p = z["p"].astype(float)
    last = pd.Series(d, index=d).groupby(d.to_period("Q")).max()
    ix = d.get_indexer(frame.signal)
    rem = d.get_indexer(last.loc[frame.signal.dt.to_period("Q")]) - ix
    require(
        (ix >= 0).all()
        and frame.eid.is_unique
        and frame.remaining.between(6, 21).all(),
        "Bad event clock",
    )
    np.testing.assert_array_equal(frame.remaining, rem)
    np.testing.assert_array_equal(frame[["price_long", "price_short"]], p[:, 0, 2:])
    frame["review"] = frame.signal
    frame["outcome"] = label(p, holding=1)
    return frame, p


def apply(frame, models, skip=()):
    result = frame.copy()
    result["full"] = np.nan
    result["constant"] = np.nan
    for yr, fold in models.items():
        mask = result.signal.dt.year.eq(yr)
        for key, v in fold.items():
            result.loc[mask, key] = score(v, result[mask])
    result["eligible"] = result.full.notna() & ~result.signal.dt.year.isin(skip)
    return result


def evidence(start, table, n):
    names = ["annual_net", "annual_stress", "vs_matched"]
    threshold = 0.05 / (2 * 3 * 2 * 2)
    point = values(table.sum(0, keepdims=True))[0]
    for length in [4, 8]:
        z = sum(np.roll(table, -i, axis=0) for i in range(length))
        draw = np.random.default_rng(900 + length).integers(
            0, 80, (30000, 80 // length)
        )
        statistics = values(z[draw].sum(1))
        for i, metric in enumerate(names):
            ok = np.isfinite(statistics[:, i]).all()
            lo, hi = (
                np.quantile(statistics[:, i], [threshold, 1 - threshold])
                if ok
                else (np.nan, np.nan)
            )
            yield dict(
                start=start,
                block=length,
                endpoint=metric,
                trades=n,
                estimate=point[i],
                low=lo,
                high=hi,
                interpretable=bool(n >= 30 and ok),
                passed=bool(n >= 30 and ok and lo > 0),
            )


def dependence(key, q, clock, p, book, ledger, scenario):
    a = book.ret.groupby(book.date.dt.year).apply(growth)
    year = a.idxmax()
    keep = book.date.dt.year.ne(year)
    trades = ledger[ledger.status.isin(["filled", "gap"])]
    bad = trades.status.eq("gap")
    discontinuity = trades.discontinuity.eq(True)
    checks = []
    for penalty in [0.0, 1.0]:
        if bad.any():
            d, _ = account(
                q,
                clock,
                p,
                "full",
                scenario,
                adverse=penalty,
                holding=4,
                reserve=0.5,
                guard=True,
            )
            checks.append(growth(d.ret))
        else:
            checks.append(growth(book.ret))
    return dict(
        **key,
        case=scenario,
        total=growth(book.ret),
        strongest_year=year,
        top_year_return=a.max(),
        without_strongest=growth(book.ret[keep]),
        without_best_day=growth(book.ret.drop(book.ret.idxmax())),
        without_2008=growth(book.ret[book.date.dt.year.ne(2008)])
        if key["start"] == 2005
        else np.nan,
        last_decade=growth(book.ret[book.date.dt.year >= key["start"] + 10]),
        gaps=bad.sum(),
        flat_mark=checks[0],
        full_penalty=checks[1],
        basis_flags=discontinuity.sum(),
        flagged_profit=trades.net[discontinuity].sum(),
        profitable_years=(a > 0).sum(),
    )


def run(verify=False):
    OUT.mkdir(exist_ok=True)
    f, p, d = load()
    t, _, models = annual(f, p, d)
    late, late_marks = late_sample(d)
    fit_without = {
        k: annual(f, p, d, omit=OMIT[k])[2] for k in ["no_2008", "no_crisis"]
    }
    summary = {
        k: []
        for k in [
            "accounts",
            "orders",
            "daily",
            "intervals",
            "dependence",
            "years",
            "sensitivity",
        ]
    }
    for segment, frame, marks in [("standard", t, p), ("late", late, late_marks)]:
        scored = apply(frame, models)
        modified = {k: apply(frame, v, OMIT[k]) for k, v in fit_without.items()}
        if segment == "standard":
            np.testing.assert_allclose(scored.full, t.full, equal_nan=True)
        else:
            scored.to_csv(OUT / "late_scores.csv.gz", index=False, compression=GZIP)
        for start in ERAS:
            clock = d[(d.year >= start) & (d.year < start + 20)]
            for group in GROUPS:
                print("Calendar test", segment, start, group, flush=True)
                key = dict(segment=segment, group=group, start=start)
                q = subset(scored, group, start)
                books = {}
                for rule, case, hold in [
                    ("base", "normal", 4),
                    ("joint", "joint", 4),
                    ("friction", "friction", 4),
                    ("all", "normal", 4),
                    ("one", "normal", 1),
                ]:
                    result, ledger = replay(
                        q, clock, marks, key, rule, case, hold, summary
                    )
                    books[rule] = result
                    if rule == "base":
                        base = ledger
                    if rule in ("base", "joint"):
                        summary["dependence"].append(
                            dependence(key, q, clock, marks, result, ledger, case)
                        )
                summary["years"].extend(
                    dict(**row, segment=segment) for row in years(group, start, books)
                )
                summary["sensitivity"].append(
                    dict(segment=segment, **sensitivity(group, start, base, books))
                )
                if segment == "late" and group == "bridge":
                    summary["intervals"].extend(
                        evidence(
                            start,
                            quarterly(q, books),
                            base.status.isin(["filled", "gap"]).sum(),
                        )
                    )
                if start == 2005:
                    for variant, alt in modified.items():
                        replay(
                            subset(alt, group, start),
                            clock,
                            marks,
                            key,
                            variant,
                            "normal",
                            4,
                            summary,
                        )
    for name in ["daily", "orders"]:
        pd.concat(summary.pop(name), ignore_index=True).to_csv(
            OUT / f"calendar_{name}.csv.gz", index=False, compression=GZIP
        )
    for name, items in summary.items():
        table = pd.DataFrame(items)
        file = f"calendar_{name}.csv"
        table.to_csv(OUT / file, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / file), pd.read_csv(REF / file), rtol=1e-8, atol=1e-10
            )
    g = pd.DataFrame(summary["accounts"])
    print(
        g[g.group == "bridge"]
        .pivot(index=["segment", "start"], columns="rule", values="total")
        .round(5)
        .to_string()
    )
    if verify:
        print("Calendar results verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
