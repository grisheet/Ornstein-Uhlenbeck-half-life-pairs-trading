"""Public accounting checks, independent of the stock-level extracts."""

import math
import itertools
import numpy as np
import pandas as pd
import pytest
from fragility import (
    ROOT,
    REF,
    CAPITAL,
    assess,
    attribution,
    replay,
    concentrations,
    digest,
)
from execution_report import records


def sample():
    days = pd.bdate_range("2023-01-02", periods=12)
    q = pd.DataFrame(
        [
            dict(
                eid=j,
                id_a=2 * j,
                id_b=2 * j + 1,
                full=1.0,
                eligible=True,
                risk=0.01,
                price_long=50.0,
                price_short=50.0,
                beta_long=1.0,
                beta_short=1.0,
                signal=days[i],
                review=days[i],
            )
            for j, i in enumerate([0, 2])
        ]
    )
    p = np.zeros((2, 7, 4))
    p[:, :, 2:] = 50.0
    p[0, 2, :2] = [0.08, -0.04]
    p[0, 2:, 2:] = [54.0, 48.0]
    return q, days, p


@pytest.mark.parametrize("case", ["normal", "joint"])
def test_canceled_pairs_and_no_calendar_shift(case):
    q, days, p = sample()
    saved = p.copy()
    replayed, t, n = replay(q, days, p, case, np.array([True, False]))
    assert t.eid.to_list() == [1] and n == 1
    assert t.fill_date.iat[0] == days[3 if case == "normal" else 4]
    assert replayed.nav.iat[-1] < CAPITAL
    assert (replayed.nav.iloc[:3] == CAPITAL).all()
    np.testing.assert_array_equal(p, saved)


def test_decomposition_and_fee_budget():
    q, d, p = sample()
    _, t, _ = replay(q, d, p, "normal")
    a = attribution(t, p, "normal")
    assert a["long_pnl"] == pytest.approx(200.0)
    assert a["short_pnl"] == pytest.approx(100.0)
    assert a["day1"] == pytest.approx(300.0)
    assert a["entry_fee"] == pytest.approx(10.0)
    assert a["exit_fee"] == pytest.approx(10.1)
    assert a["loan"] == pytest.approx((2500 * 5 + 2400 * 3) * 0.02 / 252)
    assert a["basis"] == a["gaps"] == 0


def test_missing_leg_and_price_discontinuity():
    q, d, p = sample()
    p[0, 2, 2] = np.nan
    p[1, 2, 2] = 100.0
    _, t, _ = replay(q, d, p, "normal")
    a = attribution(t, p, "normal")
    assert a["gaps"] == a["basis"] == 1
    assert a["long_pnl"] == pytest.approx(-750.0)


def test_exact_deletions_keep_a_date_together():
    tr = pd.DataFrame(
        dict(fill_date=[0, 0, 1, 2, 3, 4], net=[30, -10, 15, -5, -10, -1])
    )
    days, stats = concentrations(tr)
    assert days.to_list() == [20, 15, -1, -5, -10]
    assert stats["required"] == 1
    oracle = [a + b for a, b in itertools.combinations(days, 2)]
    assert stats["nonpositive"] == sum(v <= 0 for v in oracle)
    assert math.isclose(stats["min_fixed"] * CAPITAL, min(oracle))
    assert stats["triples"] == 10
    assert concentrations(tr.assign(net=-tr.net))[1]["required"] == 0


@pytest.mark.parametrize("width", [4, 8])
def test_quarter_count_and_minimum(width):
    d = pd.DataFrame(
        dict(date=pd.date_range("1990-01-01", periods=80, freq="QS"), ret=0.0025)
    )
    a = assess(d, 30, width)
    assert (
        a["passed"]
        and a["low"] == pytest.approx(0.01)
        and a["high"] == pytest.approx(0.01)
    )
    assert not assess(d, 29, width)["passed"]
    with pytest.raises(ValueError):
        assess(d.iloc[1:], 30, width)


def test_plan_and_reconciliation():
    assert (ROOT / "PLAN.sha256").read_text().split()[0] == digest(ROOT / "PLAN.md")
    data = records()
    assert len(data) == 8 and sum(len(r["omissions"]) for r in data) == 385
    assert sum(len(r["scenarios"]) for r in data) == 60
    for r in data:
        total = r["profit"]
        assert total == pytest.approx(r["total"] * CAPITAL)
        assert r["long_pnl"] + r["short_pnl"] == pytest.approx(
            sum(r["day" + str(j)] for j in range(1, 5))
        )
        assert total == pytest.approx(
            r["long_pnl"] + r["short_pnl"] - r["entry_fee"] - r["exit_fee"] - r["loan"]
        )
        assert total == pytest.approx(r["turnover"] * r["extra_bps"] / 10000)
        assert total == pytest.approx(r["shares"] * r["extra_cents"] / 100)
        assert total - r["shares"] * 0.01 == pytest.approx(r["one_cent"] * CAPITAL)
        assert r["triples"] == math.comb(r["dates"], 3)
        assert sum(v["missed"] for v in r["omissions"]) == r["trades"]
        for v in r["omissions"]:
            assert total - v["pnl"] == pytest.approx(v["fixed"] * CAPITAL)
        scenarios = {s["omission"]: s for s in r["scenarios"]}
        assert scenarios["best_1"]["replayed"] == pytest.approx(
            r["omissions"][0]["replayed"]
        )
        assert scenarios["best_3"]["fixed"] == pytest.approx(r["min_fixed"])
        assert scenarios["either_under_10"]["missed"] == r["under10"]
        for b in r["intervals"]:
            assert b["passed"] == (b["trades"] >= 30 and b["low"] > 0)
        assert scenarios["either_under_10"]["fixed"] == pytest.approx(
            (total - r["under10_net"]) / CAPITAL
        )


def test_control_rows_disjoint():
    t = pd.read_csv(REF / "omissions.csv")
    assert not t.duplicated(["start", "window", "scenario", "date"]).any()
