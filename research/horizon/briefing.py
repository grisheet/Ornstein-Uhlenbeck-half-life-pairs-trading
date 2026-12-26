"""Assemble an offline interactive briefing from the aggregate tables only."""

import json
import pandas as pd
from foundation import ROOT, RUN, REF, require
from calibration import check_calibration


def read(name):
    return pd.read_csv(REF / (name + ".csv"), float_precision="round_trip")


def payload():
    key = ["start", "group", "segment"]
    cases = key + ["policy", "case"]
    figures = read("accounts")
    timeline = (
        read("years").sort_values("year").groupby(cases).total.agg(list).rename("years")
    )
    figures = figures.join(timeline, on=cases)
    fields = "signals scored sessions candidates trades canceled declined gaps total active exposure drawdown fees borrow best_year without_best years".split()
    scores = read("scores").query("band=='all'")[
        key + ["pre_expected", "pre_observed", "gain_discrete", "signals", "scored"]
    ]
    forecasts = read("calibration").merge(scores, on=key, validate="one_to_one")
    require(
        len(figures) == 180 and len(forecasts) == 18 and figures.years.notna().all(),
        "Partial report",
    )
    values = {
        "books": figures[cases + fields],
        "forecast": forecasts,
        "intervals": read("intervals"),
        "diagnostics": read("calibration_intervals"),
        "coverage": read("coverage"),
        "retention": read("retention"),
    }
    return {
        name: json.loads(t.to_json(orient="records", double_precision=15))
        for name, t in values.items()
    }


def build():
    check_calibration()
    source = (ROOT / "report.html.in").read_text()
    value = json.dumps(
        payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    require(source.count("__RESULTS__") == 1, "Missing report data")
    return source.replace("__RESULTS__", value)


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    path = RUN / "Horizon-Study.html"
    path.write_text(build())
    (RUN / "briefing.json").write_text(
        json.dumps(payload(), separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(path)
