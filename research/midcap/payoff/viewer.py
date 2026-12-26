"""Build a self-contained results viewer with monthly compounded balances."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
POLICIES = {
    "main": (
        "rank",
        "Mid-cap review rule",
        "2005–2024",
        "Ranks 501–900. The model checks each open pair after five and ten sessions. The price target and loss limit stay in place.",
    ),
    "cross": (
        "cross",
        "Pairs across the size boundary",
        "2005–2024",
        "Each pair links ranks 501–900 with ranks 901–1,300. These stocks share dates with the main test.",
    ),
    "prior": (
        "prior",
        "Earlier mid-cap history",
        "1985–2004",
        "Ranks 501–900 in an earlier period. Removing 2000–2002 reduced the standard result to +2.11%.",
    ),
    "fund": (
        "fund",
        "Earlier MDY holdings",
        "Apr 2020 – Dec 2024",
        "Stocks from earlier disclosures of the mid-cap fund MDY. The average identified weight was 96.4%.",
    ),
    "recent": (
        "recent",
        "Recent MDY holdings",
        "Jan 2025 – 11 Dec 2026",
        "One trade qualified. Historical price coverage averaged 92.0% of disclosed stock value. This sample is too small to judge performance.",
    ),
    "combined": (
        "combined",
        "Four sessions · Two new groups",
        "2005–2024",
        "Equal daily weights in the two additional groups. Without 2008, 2009 and 2020, the standard result was −0.18%.",
    ),
    "upper": (
        "upper",
        "Four sessions · Larger stocks",
        "2005–2024",
        "Ranks 101–500 paired with 501–900. This group shared mid-cap names and calendar dates with earlier tests.",
    ),
    "lower": (
        "lower",
        "Four sessions · Smaller stocks",
        "2005–2024",
        "Ranks 901–1,300 paired with 1,301–1,700. These are different pairs from the earlier study.",
    ),
    "quick": (
        "rank",
        "Four sessions · Original mid-caps",
        "2005–2024",
        "Exploratory replay. This holding period was chosen after observing these price changes.",
    ),
    "quickCross": (
        "cross",
        "Four sessions · First comparison",
        "2005–2024",
        "Exploratory replay of pairs linking ranks 501–900 with 901–1,300. These results were already known when designing the test.",
    ),
}


def data():
    table = {}
    sizing = pd.read_csv(OUT / "sizing.csv")
    for k, (group, label, span, description) in POLICIES.items():
        short = k in {"combined", "upper", "lower", "quick", "quickCross"}
        pre = "short_" if short else ""
        d = pd.read_csv(
            OUT / (pre + "daily.csv.gz"), parse_dates=["date"], float_precision="round_trip"
        )
        d = d[d.group == group].set_index("date")
        summary = pd.read_csv(OUT / (pre + "summary.csv")).set_index("group").loc[group]
        months = d.index.to_period("M")
        row = dict(
            label=label,
            span=span,
            description=description,
            short=short,
            signals=int(summary.signals),
            trades=int(summary.trades),
            exposure=summary.exposure,
            months=list(map(str, months.unique())),
            values={},
        )
        for name in (
            "standard",
            "joint",
            "double",
            "late",
            "gross",
            "matched",
            "previous",
            "fixed",
            "review",
        ):
            if name not in d or d[name].isna().all():
                continue
            v = (1 + d[name]).cumprod()
            assert v.notna().all() and np.isclose(v.iloc[-1] - 1, summary[name], atol=1e-12)
            row["values"][name] = dict(
                balances=[1.0, *v.groupby(months).last().round(10).tolist()],
                dd=float((v / v.cummax().clip(lower=1) - 1).min()),
            )
        if k in {"main", "cross", "upper", "lower", "combined"}:
            rows = sizing[sizing.group == group]
            row["sizing"] = {}
            for start, items in rows.groupby("start"):
                results = []
                for q in items.itertuples():
                    if q.case == "joint" and q.mode == "dollars":
                        continue
                    name = (
                        "Whole shares, stressed"
                        if q.case == "joint"
                        else "Whole shares + $1"
                        if q.extra
                        else "Whole shares"
                        if q.mode == "whole"
                        else "Fixed dollars"
                    )
                    results.append(
                        dict(
                            label=name,
                            total=q.total,
                            ending=q.ending,
                            trades=q.trades,
                            skipped=q.approved - q.trades,
                            fees=q.commission,
                        )
                    )
                assert len(results) == 4
                row["sizing"][str(int(start))] = results
        table[k] = row
    return table


def render():
    template = (BASE / "visual/dashboard.html.in").read_text()
    # A clean checkout includes account-level monthly balances only.
    complete = (OUT / "daily.csv.gz").exists()
    accounts = data() if complete else json.loads((BASE / "visual/balances.json").read_text())
    payload = json.dumps(accounts, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    OUT.mkdir(exist_ok=True)
    (OUT / "Pairs-Explorer.html").write_text(template.replace("@@DATA@@", payload))


if __name__ == "__main__":
    render()
