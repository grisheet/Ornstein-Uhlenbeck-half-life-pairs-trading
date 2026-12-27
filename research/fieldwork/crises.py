"""Exploratory year exclusions after Study 13. The strategy specification stays fixed."""

import argparse
import numpy as np
import pandas as pd
from base import REF, check_inputs, save
from regimes import design, FEATURES
from estimation import historical_inputs, training_mask
from core import fit, label, score, account, summary
from transfer_run import subset
from measurement import PRIMARY


def exclusions():
    yield "none", ()
    for year in range(2005, 2025):
        yield str(year), (year,)
    yield "both_crises", (2008, 2020)


def fit_scores(train, marks, dates, t):
    x = design(train)
    y = label(marks, 4)
    z = design(t)
    for name, omit in exclusions():
        pred = np.full(len(t), np.nan)
        for year in range(2005, 2025):
            use, _ = training_mask(train, dates, year)
            use &= ~train.signal.dt.year.isin(omit)
            if use.sum() < 250:
                continue
            model = fit(x[use], y[use], train.signal[use], FEATURES)
            test = t.signal.dt.year.eq(year)
            pred[test] = score(model, z[test])
        yield name, omit, pred


def run(verify=False):
    check_inputs(verify)
    tr, sets = historical_inputs()
    full, p = sets["ou"]
    t = full[
        full.signal.dt.year.ge(2005)
        & full.window.eq("standard")
        & full.book.isin(["bridge", "upper", "lower"])
    ].copy()
    marks = p[t.index]
    t = t.reset_index(drop=True)
    dates = tr[-1][tr[-1].year >= 2005]
    ref = (
        pd.read_csv(REF / "execution.csv")
        .query("policy=='candidate' and start==2005")
        .set_index(["group", "case"])
    )
    rows = []
    for name, omit, values in fit_scores(*tr, t):
        if not omit:
            baseline = values
        for group in PRIMARY:
            sub = subset(t, group, 2005)
            for training, skip in (
                [(False, False)]
                if not omit
                else [(False, True), (True, False), (True, True)]
            ):
                pred = values if training else baseline
                u = sub.assign(full=pred[sub.index])
                u["eligible"] = u.full.notna() & ~u.signal.dt.year.isin(
                    omit if skip else ()
                )
                changes = (u.eligible & (u.full.gt(0) != (baseline[u.index] > 0))).sum()
                for case in ["normal", "joint"]:
                    d, orders = account(
                        u,
                        dates,
                        marks,
                        "full",
                        case,
                        holding=4,
                        reserve=0.5,
                        guard=True,
                    )
                    a = summary(d, orders)
                    if not omit:
                        np.testing.assert_allclose(
                            a["profit"],
                            ref.loc[(group, case), "profit"],
                            rtol=0,
                            atol=1e-7,
                        )
                    rows.append(
                        dict(
                            group=group,
                            case=case,
                            omitted=name,
                            exclude_fit=training,
                            skip_orders=skip,
                            decision_changes=changes,
                            unscored=u.full.isna().sum(),
                            trades=a["trades"],
                            total=a["total"],
                            drawdown=a["drawdown"],
                        )
                    )
    out = pd.DataFrame(rows)
    save("influence", out, verify)
    print(
        out.query(
            "exclude_fit and skip_orders and omitted in ['2008','2020','both_crises']"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
