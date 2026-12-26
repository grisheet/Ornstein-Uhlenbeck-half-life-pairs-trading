"""Post-study diagnostics. No variant is used for selection."""

import argparse
import pandas as pd
from core import ERAS, GROUPS, OUT, REF, verify_subsets, account, require
from forecast import valid
from transfer_run import subset
from prediction import load, annual
from calendar_test import apply, late_sample
from clockbook import stream
from inference import growth


def run(verify=False):
    f, path, d = load()
    t, _, models = annual(f, path, d)
    extra, late = late_sample(d)
    out = []
    for segment, table, marks in [
        ("standard", t, path),
        ("late", apply(extra, models), late),
    ]:
        for start in ERAS:
            clock = d[(d.year >= start) & (d.year < start + 20)]
            for group in GROUPS:
                q = subset(table, group, start)
                for holding in [1, 4]:
                    x, orders = stream(q, clock, marks, holding=holding)
                    ties = int(orders.can_improve.sum())
                    if ties:
                        balanced, v = stream(
                            q, clock, marks, holding=holding, prefer_balance=True
                        )
                        verify_subsets(v, q, marks, clock)
                        other = growth(balanced.ret)
                    else:
                        other = growth(x.ret)
                    live = orders[orders.status.isin(["filled", "gap"])]
                    low = high = growth(x.ret)
                    if live.status.eq("gap").any():

                        def alt(adverse):
                            day, _ = account(
                                q,
                                clock,
                                marks,
                                "full",
                                "normal",
                                adverse=adverse,
                                holding=holding,
                                reserve=0.5,
                                guard=True,
                            )
                            return growth(day.ret)

                        high = alt(0.0)
                        low = alt(1.0)
                    coverage = valid(marks[q.index, 1 : holding + 2]).all(1)
                    # Omit a full episode from entry through exit, retaining all other original trade dollars.
                    peak = x.ret.idxmax()
                    day = x.date.iloc[peak]
                    touched = live[(live.fill_date <= day) & (live.end >= day)]
                    peak_trades = touched.net.sum()
                    removed = (live.net.sum() - peak_trades) / 1e5
                    require(
                        abs((live.net.sum() / 1e5) - growth(x.ret)) < 1e-10,
                        "PnL mismatch",
                    )
                    out.append(
                        dict(
                            segment=segment,
                            start=start,
                            group=group,
                            holding=holding,
                            opportunities=len(q),
                            complete_marks=coverage.sum(),
                            accepted=(orders.qty_long > 0).sum(),
                            trades=len(live),
                            original=growth(x.ret),
                            equal_gross_ties=ties,
                            balanced=other,
                            flat_mark=high,
                            full_penalty=low,
                            top_day=day,
                            top_return=x.ret.iloc[peak],
                            top_positions=len(touched),
                            top_positions_pnl=peak_trades,
                            without_top_positions=removed,
                        )
                    )
    result = pd.DataFrame(out)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "robustness.csv", index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / "robustness.csv"),
            pd.read_csv(REF / "robustness.csv"),
            rtol=1e-8,
            atol=1e-10,
        )
    print(result.groupby("holding")[["accepted", "equal_gross_ties"]].sum())
    print(
        "Maximum difference in dollars",
        abs(result.original - result.balanced).max() * 100000,
    )
    print(
        result.loc[
            (result.group == "bridge") & (result.holding == 4),
            ["segment", "start", "top_day", "top_positions", "without_top_positions"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
