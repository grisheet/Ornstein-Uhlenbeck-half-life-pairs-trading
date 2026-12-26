"""Post-study diagnostics, including crisis concentration and execution delays."""

import numpy as np
import pandas as pd
import argparse
from checkbook import reconcile
from early import predict
from source import load, IN, REF, OUT, require
from portfolio import account, summary, select_book, BOOKS
from evidence import compounded


def run(verify=False):
    f, h, m, p, days, _ = load()
    with np.load(IN / "data.npz") as z:
        t, path, _ = predict(f, h, m, p, days["rank"], z["signal"])
    rows = []
    for group in BOOKS:
        q, dates = select_book(t, days, group)
        for holding in (1, 4):
            for case in ("normal", "late", "double", "joint"):
                a, tr = account(q, dates, path, "full", case, holding=holding)
                reconcile(a, tr, t, path, case, holding=holding)
                stats = summary(a, tr)
                use = tr[tr.status.isin(["filled", "gap"])]
                active = a.date.dt.year
                annual = (1 + a.ret).groupby(active).prod() - 1
                peak = annual.idxmax()
                years = active.unique()
                count = (
                    use.review.dt.year.value_counts()
                    if len(use)
                    else pd.Series(dtype=int)
                )
                fixed = use.net.sum()
                best = use.net.max() if len(use) else 0.0
                rows.append(
                    dict(
                        group=group,
                        holding=holding,
                        case=case,
                        total=stats["total"],
                        trades=stats["trades"],
                        active=stats["active"],
                        drawdown=stats["drawdown"],
                        gaps=stats["gaps"],
                        basis_flags=stats["basis_flags"],
                        first_half=compounded(
                            a.ret[active.isin(years[: len(years) // 2])]
                        ),
                        last_half=compounded(
                            a.ret[active.isin(years[len(years) // 2 :])]
                        ),
                        without_2008=compounded(a.ret[active != 2008]),
                        best_year=peak,
                        ex_best_year=compounded(a.ret[active != peak]),
                        profitable_years=(annual > 1e-12).sum(),
                        years_with_trades=len(count),
                        trades_2008=int(count.get(2008, 0)),
                        without_best_trade=(fixed - best) / 100000,
                        breakeven_bps=10
                        * (fixed + stats["fees"])
                        / stats["fees"]
                        * (2 if case in ("double", "joint") else 1)
                        if stats["fees"]
                        else np.nan,
                    )
                )
    result = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "stress.csv", index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / "stress.csv"),
            pd.read_csv(REF / "stress.csv"),
            atol=1.0e-11,
            rtol=1.0e-8,
        )
        print("All follow-up sensitivities matched.")
    primary = result[result.group.eq("combined")]
    require(len(primary) == 8, "Missing scenarios")
    print(
        primary[
            [
                "holding",
                "case",
                "total",
                "trades",
                "without_2008",
                "last_half",
                "years_with_trades",
                "trades_2008",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
