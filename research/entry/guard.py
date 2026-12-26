"""Retrospective risk control. Independently enumerate subsets at every new order."""

from itertools import product
import argparse
import numpy as np
import pandas as pd
from source import load, IN, OUT, REF, require
from early import predict
from forecast import walk
from portfolio import account, select_book, summary, BOOKS
from checkbook import reconcile


def verify_subsets(orders, events, path, dates):
    """Recreate the positions visible at each submission and check every offset combination."""
    active = []
    count = 0
    positions = {date: i for i, date in enumerate(dates)}
    for row in orders.itertuples():
        if not row.qty_long:
            continue
        active = [old for old in active if old.end > row.review]
        active.append(row)
        parts = []
        for held in active:
            k = held.index
            units = np.array([held.qty_long, -held.qty_short])
            if held.fill_date > row.review:
                signed = units * path[k, 0, 2:]
            else:
                start = positions[held.fill_date] - positions[held.review]
                now = positions[row.review] - positions[held.review]
                signed = (
                    units
                    * path[k, start, 2:]
                    * (1 + path[k, start + 1 : now + 1, :2]).prod(0)
                )
            parts.append(
                [
                    signed.sum(),
                    signed @ [events.at[k, "beta_long"], events.at[k, "beta_short"]],
                ]
            )
        combos = np.array(list(product([0, 1], repeat=len(parts))))
        require(
            (abs(combos @ parts) <= row.equity * np.array([0.005, 0.01]) + 1e-7).all(),
            "Offset reliance at submission",
        )
        count += len(combos)
    return count


def run(verify=False):
    f, h, m, p, days, _ = load()
    main, _, _ = walk(f, h, m, p, days["rank"])
    with np.load(IN / "data.npz") as z:
        signal = z["signal"]
    early, path, _ = predict(f, h, m, p, days["rank"], signal)
    rows = []
    for group in BOOKS:
        for model, frame, prices, policy, holding in [
            ("review", main, p, "selected", 4),
            ("early", early, path, "full", 1),
        ]:
            q, dates = select_book(frame, days, group)
            for case in ["normal", "joint"]:
                for guard in [False, True]:
                    d, ledger = account(
                        q,
                        dates,
                        prices,
                        policy,
                        case,
                        holding=holding,
                        reserve=0.5,
                        guard=guard,
                    )
                    reconcile(d, ledger, frame, prices, case, holding=holding)
                    combos = (
                        verify_subsets(ledger, frame, prices, dates) if guard else 0
                    )
                    alarm = (abs(d.net) > 0.01) | (abs(d.beta) > 0.02) | (d.gross > 0.5)
                    peak = d.loc[abs(d.beta).idxmax(), "date"]
                    rows.append(
                        dict(
                            group=group,
                            model=model,
                            case=case,
                            guard=guard,
                            alarm_days=alarm.sum(),
                            peak_beta_date=peak,
                            subsets_checked=combos,
                            **summary(d, ledger),
                        )
                    )
    result = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "guard.csv", index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / "guard.csv"),
            pd.read_csv(REF / "guard.csv"),
            rtol=1e-8,
            atol=1e-11,
        )
    print(
        result.loc[
            result.group.eq("combined"),
            [
                "model",
                "case",
                "guard",
                "trades",
                "alarm_days",
                "peak_beta",
                "total",
                "exposure",
            ],
        ].to_string(index=False)
    )
    print(
        "All guarded accounts",
        result.loc[result.guard, ["alarm_days", "subsets_checked"]].sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
