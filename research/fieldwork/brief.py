"""Generate the standalone and website report from checked aggregates only."""

import argparse
import json
import math
import pandas as pd
from base import ROOT, OUT, REF, require, guard


def table(name):
    return pd.read_csv(REF / (name + ".csv"), float_precision="round_trip")


def payload():
    guard()
    e = table("execution")
    y = table("years")
    study = e[(e.start == 2005) & (e.segment == "standard")]
    years = y[(y.start == 2005) & (y.segment == "standard")]
    index = ["group", "policy", "case"]
    a = years.groupby(index)
    data = []
    for k, r in study.set_index(index).iterrows():
        yr = a.get_group(k).sort_values("year")
        require(
            yr.year.tolist() == list(range(2005, 2025))
            and abs((1 + yr.total).prod() - 1 - r.total) < 1e-12,
            "Account mismatch",
        )
        data.append(
            dict(
                zip(index, k, strict=True),
                total=float(r.total),
                years=yr.total.tolist(),
                trades=int(r.trades),
                drawdown=r.drawdown,
                exposure=r.exposure,
                years_up=int(r.positive_years),
                break_even=r.extra_break_even_bp,
            )
        )
    ci = table("intervals")
    require(
        len(ci) == 28 and not ci.passed.any() and not ci.adverse.any(),
        "Review inference text",
    )
    omit = table("influence").query(
        "exclude_fit and skip_orders and omitted=='both_crises'"
    )
    cap = table("capacity").query("policy=='candidate' and segment=='standard'")
    fund = e.query(
        "group=='fund' and policy=='candidate' and segment=='standard' and case=='normal'"
    ).iloc[0]
    require(
        len(data) == 30
        and len(omit) == 4
        and len(cap) == 8
        and fund.trades == 11
        and math.isclose(fund.profit, 220.62, abs_tol=0.01),
        "Review report coverage",
    )
    return dict(
        books=data,
        intervals=ci.to_dict("records"),
        omitted=omit.to_dict("records"),
        capacity=cap.to_dict("records"),
        fund=fund.profit,
        cash=table("cash").to_dict("records"),
    )


def build(verify=False):
    raw = json.dumps(payload(), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = (ROOT / "report.html.in").read_text()
    require(template.count("__RESULTS__") == 1, "Unexpected template")
    if verify:
        require(raw == (REF / "brief.json").read_text().strip(), "Report data changed")
    OUT.mkdir(exist_ok=True)
    (OUT / "brief.json").write_text(raw + "\n")
    (OUT / "Fieldwork-Study.html").write_text(template.replace("__RESULTS__", raw))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true")
    build(args.parse_args().verify)
