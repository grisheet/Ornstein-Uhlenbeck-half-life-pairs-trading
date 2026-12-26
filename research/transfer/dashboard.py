"""Build a self-contained report using only public aggregates."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / "reference" / f"{name}.csv")


def dashboard_data():
    results = []
    influence = read("influence")
    for mode in ["one", "four", "late"]:
        prefix = "" if mode == "one" else "calendar_"
        segment = "late" if mode == "late" else "standard"

        def table(name):
            t = read(prefix + name)
            return t[t.segment == segment] if "segment" in t else t

        accounts, yearly, diagnostic = map(table, ["accounts", "years", "sensitivity"])
        for (group, start), frame in accounts.groupby(["group", "start"]):
            x = frame.set_index("rule")
            a = x.loc["base"]
            series = yearly[
                (yearly.group == group) & (yearly.start == start)
            ].sort_values("year")
            s = diagnostic[
                (diagnostic.group == group) & (diagnostic.start == start)
            ].iloc[0]
            if series.year.tolist() != list(range(start, start + 20)):
                raise ValueError("Unexpected years")
            omissions = []
            if start == 2005 and group == "bridge" and mode != "one":
                check = influence[influence.segment == segment].sort_values("year")
                if check.year.tolist() != list(range(1990, 2025)):
                    raise ValueError("Unexpected influence calendar")
                np.testing.assert_allclose(check.baseline, a.total, atol=1.0e-11)
                omissions = check[
                    [
                        "year",
                        "remove_training",
                        "remove_trades",
                        "remove_both",
                        "decision_flips",
                        "trades_lost",
                        "trades_gained",
                    ]
                ].values.tolist()
            np.testing.assert_allclose(
                (1 + series.total).prod() - 1, a.total, atol=1.0e-11
            )
            np.testing.assert_allclose(
                (1 + series.stress).prod() - 1, x.total["joint"], atol=1.0e-11
            )
            results.append(
                dict(
                    omissions=omissions,
                    drift=[
                        int(x.loc[rule, k])
                        for rule in ["base", "joint"]
                        for k in ["net_drift", "beta_drift"]
                    ],
                    group=group,
                    start=int(start),
                    mode=mode,
                    scored=int(a.scored),
                    trades=int(a.trades),
                    active=int(a.active),
                    exposure=a.exposure,
                    dd=a.drawdown,
                    pnl=a.profit,
                    fees=a.fees,
                    borrow=a.borrow,
                    flags=int(a.basis_flags),
                    gaps=int(a.gaps),
                    total=a.total,
                    joint=x.total["joint"],
                    cost=x.total["friction"],
                    omit=s.omit_top,
                    top=s.top_day,
                    omit08=None if start == 1985 else s.omit_2008,
                    refit=x.total.get("no_2008"),
                    purge=x.total.get("no_crisis"),
                    matched=s.matched,
                    annual=series.total.tolist(),
                    stress=series.stress.tolist(),
                    lo=s.low,
                    hi=s.high,
                )
            )
    return results


def build():
    results = dashboard_data()
    target = ROOT / "runs/Transfer-Study.html"
    target.parent.mkdir(exist_ok=True)
    template = (ROOT / "dashboard.html.in").read_text()
    target.write_text(
        template.replace("/*RESULTS*/", json.dumps(results, allow_nan=False))
    )
    return target


if __name__ == "__main__":
    print(build())
