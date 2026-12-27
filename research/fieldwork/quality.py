"""Source coverage, corporate actions and missing-mark sensitivity. Audit outcomes never feed predictions."""

import argparse
import pandas as pd
import numpy as np
from base import H, PRIVATE, require, save, check_inputs
from estimation import historical_inputs, predict, learn, fund_inputs
from core import account, ERAS, GROUPS, summary
from transfer_run import subset


def coverage(verify):
    v = pd.read_csv(PRIVATE / "panels.csv.gz")
    require(len(v[v.book != "rank"]) == 800, "Missing panels")
    v["era"] = (
        v.quarter.str[:4]
        .astype(int)
        .map(lambda y: 1970 if y < 1985 else 1985 if y < 2005 else 2005)
    )
    save(
        "coverage",
        v.groupby(["era", "book"]).sum(numeric_only=True).reset_index(),
        verify,
    )
    f = pd.read_csv(PRIVATE / "legs.csv.gz")
    require(
        len(f) == 28760 and not f.duplicated(["eid", "side"]).any(),
        "Missing or duplicate legs",
    )
    rows = []
    for (book, side), a in f.groupby(["book", "side"]):
        state = a[[f"m{k}" for k in range(1, 7)]]
        counts = state.stack().value_counts()
        rows.append(
            dict(
                book=book,
                side=side,
                legs=len(a),
                ends=a.ends_in_quarter.sum(),
                prior_midpoints=a.prior_midpoints.gt(0).sum(),
                basis_steps=a.filter(regex="^basis").sum().sum(),
                **{
                    k: counts.get(k, 0)
                    for k in [
                        "ok",
                        "midpoint",
                        "total_loss",
                        "last_seen",
                        "price_gap",
                        "return_gap",
                    ]
                },
            )
        )
    save("marks", pd.DataFrame(rows), verify)
    loans = pd.read_csv(PRIVATE / "filings.csv.gz")
    require(
        loans.public.lt(loans.quarter).all()
        and loans.loan_disclosed.eq(loans.matched).all(),
        "Lending scope changed",
    )
    save("filings", loans, verify)
    liq = pd.read_csv(PRIVATE / "liquidity.csv.gz")
    require(
        liq.as_of.lt(liq.signal).all() and liq.public.lt(liq.as_of).all(),
        "Liquidity look-ahead",
    )
    fund = fund_inputs()[0]["ou"][0]
    liq = liq.merge(fund[["eid", "window"]], on="eid", validate="many_to_one")
    require(
        len(liq) == 302 and not liq.duplicated(["eid", "side"]).any(), "Fund coverage"
    )
    stats = []
    for (side, window), u in liq.groupby(["side", "window"]):
        stats.append(
            dict(
                side=side,
                window=window,
                count=len(u),
                reported_loan=u.loan_ratio.gt(0).sum(),
                action_steps=u.filter(regex="^action").sum().sum(),
                median_adv=u.adv.median(),
                median_spread=u.spread.median(),
                median_sigma=u.sigma.median(),
                usable_spreads=u.spread.notna().sum(),
            )
        )
    save("liquidity", pd.DataFrame(stats), verify)


def midpoint_path(path, lag):
    result = path.copy()
    held = result[:, lag + 1 : lag + 4, 2:]
    held[:] = np.abs(held)
    return result


def run(verify=False):
    check_inputs(verify)
    coverage(verify)
    train, sets = historical_inputs()
    t, p = sets["ou"]
    fits, _ = learn(*train)
    t = predict(t, fits, "ou")
    old = (
        pd.read_csv(H / "reference/accounts.csv")
        .query("policy=='four'")
        .set_index(["start", "group", "segment", "case"])
    )
    rows = []
    for start in ERAS:
        dates = train[-1]
        clock = dates[(dates.year >= start) & (dates.year < start + 20)]
        for group in GROUPS:
            for segment in ["standard", "late"]:
                q = subset(t[t.window.eq(segment)], group, start)
                marks = p[q.index]
                q = q.reset_index(drop=True).assign(full=lambda u: u.four)
                for case, lag in [("normal", 1), ("joint", 2)]:
                    control = old.loc[(start, group, segment, case)]
                    for policy, shock in [
                        ("recorded", 0.3),
                        ("flat", 0.0),
                        ("severe", 1.0),
                        ("intermediate_return", 0.3),
                    ]:
                        paths = (
                            midpoint_path(marks, lag)
                            if policy == "intermediate_return"
                            else marks
                        )
                        daily, ledger = account(
                            q,
                            clock,
                            paths,
                            "full",
                            case,
                            adverse=shock,
                            holding=4,
                            reserve=0.5,
                            guard=True,
                        )
                        a = summary(daily, ledger)
                        if policy == "recorded":
                            np.testing.assert_allclose(
                                [
                                    a[k]
                                    for k in ["profit", "gaps", "canceled", "trades"]
                                ],
                                control[
                                    ["profit", "gaps", "canceled", "trades"]
                                ].to_numpy(float),
                                rtol=0,
                                atol=1e-7,
                            )
                        rows.append(
                            dict(
                                start=start,
                                group=group,
                                segment=segment,
                                case=case,
                                policy=policy,
                                **{
                                    k: a[k]
                                    for k in [
                                        "trades",
                                        "gaps",
                                        "canceled",
                                        "total",
                                        "drawdown",
                                        "profit",
                                    ]
                                },
                            )
                        )
    table = pd.DataFrame(rows)
    save("missing", table, verify)
    print(
        table.query(
            "start==2005 and segment=='standard' and group in ['bridge','combined']"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
