"""Optional assembly of the IJR comparison from public snapshots."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from foundation import (
    DATES,
    END,
    PRIVATE,
    SCHEDULE,
    check_plan,
    require,
    digest,
    benchmark,
)
from panels import combined, save
from collect import filings


def series(data, symbol):
    """Replay the recorded symbol. Convert splits back into as-traded nominal prices."""
    r = data["chart"]["result"][0]
    meta = r["meta"]
    require(
        meta["symbol"] == symbol
        and meta["currency"] == "USD"
        and meta["instrumentType"] == "EQUITY",
        "Symbol or currency mismatch",
    )
    ix = (
        pd.to_datetime(r["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    require(
        ix.is_unique and ix.is_monotonic_increasing,
        "Repeated or unordered closing price",
    )
    parts = r["indicators"]
    f = pd.DataFrame(
        dict(adj=parts["adjclose"][0]["adjclose"], last=parts["quote"][0]["close"]),
        index=ix,
        dtype=float,
    )
    for event in r.get("events", {}).get("splits", {}).values():
        day = (
            pd.to_datetime(event["date"], unit="s", utc=True)
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
        )
        factor = event["numerator"] / event["denominator"]
        require(np.isfinite(factor) and factor > 0, "Invalid split")
        f.loc[f.index < day, "last"] *= factor
    return f.loc[:END].where(f.loc[:END] > 0)


def matches(reports, close, first):
    """Use two reporting dates strictly public before the trading quarter."""
    public = reports[reports.filed < first]
    reports_used = sorted(public.report.unique())[-2:]
    require(len(reports_used) == 2, "Need two public filings")
    prior, current = [public[public.report == date].copy() for date in reports_used]
    require(
        (prior.filed < current.filed.min()).all() and current.filed.nunique() == 1,
        "Ordering of reports",
    )
    days = [DATES[DATES <= date][-1] for date in reports_used]
    for table in [prior, current]:
        table["valid"] = (
            table.cusip.str.fullmatch(r"[0-9A-Z]{9}", na=False)
            & table.cusip.ne("000000000")
            & ~table.cusip.duplicated(keep=False)
        )
    earlier = prior[prior.valid].set_index("cusip").reference
    current["past"] = current.cusip.map(earlier)
    candidate = (
        current.valid
        & current.past.notna()
        & ~current.symbol.duplicated(keep=False)
        & current.symbol.ne("")
    )
    present = candidate & current.symbol.isin(close.columns)
    for field, day in zip(["then", "now"], days, strict=True):
        current[field] = current.symbol.map(close.loc[day])
    ok = (
        present
        & (abs(current.then - current.past) <= 0.011)
        & (abs(current.now - current.reference) <= 0.011)
    )
    current["status"] = np.select(
        [~candidate, ~present, ~ok],
        ["identity", "no_series", "price_check"],
        default="matched",
    )
    names = current.loc[ok, "symbol"].sort_values().to_numpy(dtype=str)
    details = dict(
        quarter=first,
        previous=reports_used[0],
        report=reports_used[1],
        filed=current.filed.iloc[0],
        stocks=len(current),
        identity_failed=int((~candidate).sum()),
        no_series=int((candidate & ~present).sum()),
        price_failed=int((present & ~ok).sum()),
        matched=len(names),
        weight_fraction=current.loc[ok, "weight"].sum() / current.weight.sum(),
        filing=current.url.iloc[0],
    )
    return names, details, current.assign(quarter=first)


def run(folder, partial=False):
    check_plan()
    t = filings(folder)
    for k in ["report", "filed"]:
        t[k] = pd.to_datetime(t[k])
    names = set(t.symbol.unique())
    charts = {}
    hashes = {}
    for path in sorted((folder / "bars").glob("*.json")):
        if path.stem in names:
            charts[path.stem] = series(json.loads(path.read_text()), path.stem)
            hashes[path.name] = digest(path)
    require(bool(charts), "No price histories")
    dates = DATES[(DATES >= "2023-12-01") & (DATES <= END)]
    adj = pd.DataFrame({s: q["adj"] for s, q in charts.items()}).reindex(dates)
    close = pd.DataFrame({s: q["last"] for s, q in charts.items()}).reindex(dates)
    returns = adj.pct_change(fill_method=None)
    study = []
    coverage = []
    membership = []
    for first in pd.date_range("2025-01-01", "2026-10-01", freq="QS"):
        members, report, tick = matches(t, close, first)
        quarter = DATES[DATES.to_period("Q") == first.to_period("Q")]
        start = dates.get_loc(quarter[0])
        end = dates.get_loc(min(END, quarter[-1])) + 1
        require(
            start >= 252 and len(members) == len(set(members)) and len(members) >= 12,
            "Invalid fund panel",
        )
        ix = dates[start - 252 : end]
        r = returns.loc[ix, members].to_numpy(float)
        p = close.loc[ix, members].to_numpy(float)
        _, n = benchmark(r, p)
        report.update(
            formation=dates[start - 1],
            usable=n,
            through=ix[-1],
            quarter_end=quarter[-1],
            trading_days=end - start,
        )
        coverage.append(report)
        membership.append(tick)
        study.append((ix, members, r, p, "fund", quarter[-1]))
    coverage = pd.DataFrame(coverage)
    print("Fund coverage", len(charts), "series")
    print(coverage.drop(columns=["filing"]).to_string(index=False))
    if partial:
        return
    # These local input fingerprints and stock identities do not enter public results.
    folder.joinpath("bar_hashes.json").write_text(json.dumps(hashes, indent=2))
    pd.concat(membership, ignore_index=True).to_csv(
        folder / "membership.csv", index=False
    )
    data = combined(study)
    manifest = save("coverage", coverage)
    for idx, (kind, (frame, path)) in enumerate(data.items()):
        frame["eid"] = np.arange(len(frame)) + 800000 + idx * 10000
        require(len(frame) < 10000, "Unexpected fund size")
        manifest.update(save("fund_" + kind, frame, path))
        print(kind, len(frame))
    (PRIVATE / "fund.json").write_text(
        json.dumps(dict(schedule=digest(SCHEDULE), files=manifest), indent=2)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--coverage-only", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.coverage_only)
