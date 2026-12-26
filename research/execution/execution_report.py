"""Render the offline report from public aggregate tables only."""

import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent


def records():
    tables = {
        k: pd.read_csv(ROOT / "reference" / (k + ".csv"))
        for k in ["summary", "scenarios", "omissions", "intervals"]
    }
    keys = ["window", "start", "scenario"]
    results = []
    for row in tables["summary"].to_dict("records"):
        for name in ["scenarios", "omissions", "intervals"]:
            q = tables[name]
            for k in keys:
                q = q[q[k] == row[k]]
            row[name] = q.drop(columns=keys).to_dict("records")
        if (
            len(row["omissions"]) != row["dates"]
            or len(row["intervals"]) != 2
            or len(row["scenarios"]) != 7 + int(row["start"] == 2005)
        ):
            raise ValueError("Incomplete account")
        np.testing.assert_allclose(
            sum(v["pnl"] for v in row["omissions"]), row["profit"], atol=1e-7, rtol=0
        )
        results.append(row)
    if len({tuple(row[k] for k in keys) for row in results}) != 8:
        raise ValueError("Missing comparison")
    return results


def build():
    output = ROOT / "runs/Execution-Study.html"
    output.parent.mkdir(exist_ok=True)
    page = (ROOT / "report.html.in").read_text()
    output.write_text(
        page.replace(
            "/*DATA*/",
            json.dumps(records(), allow_nan=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        )
    )
    return output


if __name__ == "__main__":
    print(build())
