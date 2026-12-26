"""Build the offline review from aggregate references only."""

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / "reference" / f"{name}.csv")


def build():
    rows = []
    main = read("accounts")
    early = read("early_accounts")
    calendar = read("calendar")
    stress = read("stress")
    annual = read("early_years")
    guard = read("guard")
    for book in ["combined", "upper", "lower", "rank", "cross"]:
        for method in ["review", "one", "four"]:
            if method == "review":
                f = main[(main.group == book) & (main.policy == "selected")].set_index(
                    "case"
                )
                normal = f.loc["normal"]
                years = calendar[calendar.group == book].set_index("year").total
            else:
                normal = early[(early.group == book) & (early.scenario == method)].iloc[
                    0
                ]
                f = stress[
                    (stress.group == book)
                    & (stress.holding == (1 if method == "one" else 4))
                ].set_index("case")
                years = (
                    annual[(annual.group == book) & (annual.scenario == method)]
                    .set_index("year")
                    .total
                )
            risk = []
            if method != "four":
                label = "early" if method == "one" else "review"
                g = guard[(guard.group == book) & (guard.model == label)]
                for enabled in (False, True):
                    v = g[g.guard == enabled].set_index("case")
                    risk.append(
                        dict(
                            days=int(v.loc["normal", "alarm_days"]),
                            base=v.loc["normal", "total"],
                            joint=v.loc["joint", "total"],
                        )
                    )
            rows.append(
                dict(
                    book=book,
                    risk=risk,
                    method=method,
                    trades=int(normal.trades),
                    drawdown=normal.drawdown,
                    active=int(normal.active),
                    gross=normal.spread + normal.common,
                    costs=normal.fees + normal.borrow,
                    exposure=normal.exposure,
                    years=years.to_dict(),
                    cases=f.total.to_dict(),
                )
            )
    path = ROOT / "runs/Entry-Study.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        (ROOT / "report.html.in")
        .read_text()
        .replace("/*DATA*/", json.dumps(rows, allow_nan=False))
    )
    return path


if __name__ == "__main__":
    print(build())
