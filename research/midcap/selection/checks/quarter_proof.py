"""Quarterly research recorder checks. Synthetic inputs are confined to the test directory."""

import json

import numpy as np
import pandas as pd
import pytest
from bands import OUT
from paper import digest, write_once
from paper_compare import example
from quarter_review import (
    advance,
    demo,
    engine,
    finish,
    freeze,
    load_quotes,
    path_from_quotes,
    read_prefix,
    review,
    validate_schedule,
)


def calendar():
    return validate_schedule(
        pd.bdate_range("2026-01-02", "2026-03-31").difference(
            pd.DatetimeIndex(["2026-01-19", "2026-02-16"])
        )
    )


def test_paired_historical_replay():
    r = demo()
    assert len(r["trades"]) == 27 and r["signals"] == 28 and r["sessions"] == 63
    assert r["retrospective_demo"] is True and r["orders_enabled"] is False
    assert min(t["signal"] for t in r["trades"]) > r["first_approval"]
    assert sum(t["net_dollars"] for t in r["trades"]) / 10000 == pytest.approx(
        r["totals"]["standard"]
    )
    assert r == json.loads((OUT / "quarter_demo.json").read_text())


def test_reject_short_or_reordered_schedule():
    days = calendar()
    for x in (days[:-10], days[:1] + days, days[::-1], days + ["2026-04-01"]):
        with pytest.raises(ValueError):
            validate_schedule(x)


def test_variant_tied_to_known_membership_and_last_close(tmp_path):
    # Pad the historical example with unpriced placeholders to test strict input handling.
    a, p, names, cal, form = example()
    slots = names + ["PAD" + str(i) for i in range(400 - len(names))]
    days = cal.union(
        pd.DatetimeIndex(["2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"])
    )
    for book in ("rank", "lower"):
        root = tmp_path / book
        root.mkdir()
        ids = [book + k for k in slots]
        pd.DataFrame(dict(symbol=ids, known_date=form)).to_csv(root / "members.csv", index=False)
        pd.DataFrame(dict(date=days)).to_csv(root / "sessions.csv", index=False)
        for label, data in [("adjusted", a), ("last", p)]:
            data.reindex(columns=slots).set_axis(ids, axis=1).to_csv(
                root / (label + ".csv"), index_label="date"
            )
    policy, groups = freeze(tmp_path, "2026-11-20")
    assert policy["rank"]["members"] != policy["lower"]["members"]
    assert len(groups["lower"]["forecasts"]) == 1
    assert groups["lower"]["forecasts"][0]["comparison"]["passes"] is False
    with pytest.raises(ValueError, match="exactly"):
        freeze(tmp_path, "2026-11-19")
    lo = tmp_path / "lower/members.csv"
    lo.write_bytes((tmp_path / "rank/members.csv").read_bytes())
    with pytest.raises(ValueError, match="disjoint"):
        freeze(tmp_path, "2026-11-20")


def ledger(root):
    days = calendar()
    policy = dict(sessions=days, engine=engine())
    for book in ("rank", "lower"):
        policy[book] = dict(known="2025-12-30", timing="timing", selector="model", members=book)
    prev = first = None
    for j, day in enumerate(days[:-22]):
        meta = dict(
            as_of=day,
            quarter=days[0],
            coverage=400,
            membership_known="2025-12-30",
            selector_hash="model",
            models_hash="timing",
            orders_enabled=False,
            next_sessions=days[j + 1 : j + 23],
        )
        groups = dict(
            rank=dict(**meta, forecasts=[dict(comparison=dict(passes=True))] if j == 2 else []),
            lower=dict(**meta, forecasts=[]),
        )
        if j in (2, 3):
            a, b = "A" + str(j), "B" + str(j)
            groups["lower"]["forecasts"] = [
                dict(
                    a=a,
                    b=b,
                    gap=-0.2,
                    priority=1,
                    signal_last={a: 100.0, b: 100.0},
                    p5=0.2,
                    p10=0.5,
                    p20=0.7,
                    research_deadline=10,
                    passes_filter=False,
                    comparison=dict(net_estimate=-0.01),
                )
            ]
        yes, first = advance(day, groups, first)
        item = dict(
            policy=policy,
            active=yes,
            as_of=day,
            groups=groups,
            first_approval=first,
            previous=prev,
            orders_enabled=False,
            retrospective_demo=True,
        )
        path = root / (day + ".json")
        write_once(path, item)
        prev = digest(path.read_bytes())
    return policy


def grid(days):
    return pd.DataFrame(
        [
            dict(date=d, symbol=s + str(j), last=100.0, adj=100.0, volume=1.0)
            for j in [2, 3]
            for s in ["A", "B"]
            for d in days[j : j + 23]
        ]
    )


def test_full_journal_blank_days_hash_and_prior_day_rule(tmp_path):
    folder = tmp_path / "daily"
    policy = ledger(folder)
    days = policy["sessions"]
    quotes = tmp_path / "bars.csv"
    grid(days).to_csv(quotes, index=False)
    report = tmp_path / "result.json"
    finish(folder, quotes, report)
    result = json.loads(report.read_text())
    assert (
        result["first_approval"] == days[2] and result["signals"] == 2 and result["approved"] == 1
    )
    assert len(result["trades"]) == 1 and result["trades"][0]["signal"] == days[3]
    assert len(result["daily"]) == len(days)
    assert result["totals"]["double"] < result["totals"]["standard"] < 0
    assert result["independent_timestamp_verified"] is False
    with pytest.raises(FileExistsError):
        finish(folder, quotes, report)
    p = folder / (days[0] + ".json")
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed history"):
        read_prefix(folder, policy, len(days) - 22)
    p.rename(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="every eligible"):
        read_prefix(folder, policy, len(days) - 22)


def test_explicit_missing_prices_instead_of_imputed_fills():
    d = calendar()
    frame = grid(d)
    row = dict(a="A2", b="B2", gap=-0.01, signal_last={"A2": 100.0, "B2": 100.0})

    def path(x):
        return path_from_quotes(load_quotes(x.to_csv(index=False).encode()), row, d[2:25])

    with pytest.raises(ValueError, match="Missing rows"):
        path(frame.drop(index=1))
    with pytest.raises(ValueError, match="unique"):
        path(pd.concat([frame, frame]))
    broken = frame.copy()
    broken.loc[0, "last"] = 99
    with pytest.raises(ValueError, match="signal close"):
        path(broken)
    frame.loc[1, ["adj", "last", "volume"]] = np.nan
    assert np.isnan(path(frame)[0, 2]) and np.isnan(path(frame)[0, 0])


def test_empty_quarter_keeps_every_day():
    ix = pd.to_datetime(calendar())
    output = review(pd.DataFrame(), ix, np.zeros((0, 22, 4)))
    assert len(output["daily"]) == len(ix) and not any(output["totals"].values())
