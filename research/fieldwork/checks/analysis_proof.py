"""Published aggregates and synthetic data. No access to private inputs required."""

import json
import numpy as np
import pandas as pd
import pytest
from base import REF, guard
from capacity import breakdown, liquidity_cost, resize
from disclosures import liquidity, lending, SERIES
from lineage import classify
from quality import midpoint_path
from regimes import FEATURES, PREDICTORS, FIELDS, design, inference, totals
from core import fit, score, label
from refit import least_squares, targets
from training_gaps import targets as shocks
from crises import exclusions


def read(name):
    return pd.read_csv(REF / (name + ".csv"), float_precision="round_trip")


def test_mass_and_timing():
    guard()
    coverage = read("coverage").query("book!='rank'")
    assert coverage[["members", "usable", "usable_end", "signals"]].sum().tolist() == [
        528000,
        405499,
        5775,
        8004,
    ]
    legs = read("marks")
    assert legs.groupby("side").legs.sum().eq(8004 + 6376).all()
    assert (legs.iloc[:, 6:].sum(axis=1) == legs.legs * 6).all()
    observed = legs[legs.book != "rank"]
    assert observed[
        ["ok", "last_seen", "midpoint", "price_gap", "basis_steps"]
    ].sum().tolist() == [95999, 24, 24, 1, 259]
    f = read("filings")
    assert (f.public < f.quarter).all() and (f.report < f.public).all()
    assert f.matched.sum() == 4032 and f.positive_loan.sum() == 1707
    loans = read("liquidity").query("side=='short'")
    assert loans["count"].sum() == 151 and loans.reported_loan.sum() == 30


def test_mark_taxonomy_and_midpoints():
    px = np.array([-4, 1, np.nan, 0, 1, 1])
    ret = np.array([0, -1, np.nan, np.nan, np.nan, 0.2])
    after = np.array([False, False, False, True, True, True])
    assert classify(px, ret, after).tolist() == [
        "midpoint",
        "total_loss",
        "last_seen",
        "price_gap",
        "return_gap",
        "ok",
    ]
    p = np.full((1, 7, 4), -3.0)
    for lag in (1, 2):
        q = midpoint_path(p, lag)
        assert (q[0, :, 2:] > 0).sum() == 6
        assert q[0, lag, 2] == q[0, lag + 4, 2] == -3
        assert (q[:, :, :2] == p[:, :, :2]).all()
    assert (p == -3).all()


def test_unknown_loan_and_no_loan_are_distinct(tmp_path):
    xml = tmp_path / "fund.xml"

    def entry(code, condition):
        return f"<invstOrSec><cusip>{code}</cusip><valUSD>200</valUSD><securityLending>{condition}</securityLending></invstOrSec>"

    no = "<isLoanByFund>N</isLoanByFund>"
    yes = '<loanByFundCondition isLoanByFund="Y" loanVal="25"/>'
    xml.write_text(
        "<root><seriesId>"
        + SERIES
        + "</seriesId>"
        + entry("A", yes)
        + entry("B", no)
        + entry("C", "")
        + entry("D", yes)
        + entry("D", no)
        + "</root>"
    )
    d = lending(xml)
    assert d["A"] == 0.125 and d["B"] == 0
    assert np.isnan(d["C"]) and np.isnan(d["D"])
    xml.write_text("<root/>")
    with pytest.raises(ValueError, match="series"):
        lending(xml)


def test_liquidity_never_uses_signal_or_future():
    v = pd.Series([100.0] * 25)
    a = liquidity(v + 1, v - 1, v, v * 10)
    w = v.copy()
    w.iloc[20:] = 250
    b = liquidity(w + 2 * (w != 100) + 1, w - 1, w, w * 10)
    pd.testing.assert_frame_equal(a.iloc[:21], b.iloc[:21])
    assert 0 < a.spread.iloc[20] < 0.03 and b.adv.iloc[21] > a.adv.iloc[21]
    assert liquidity(v, v, v, v).spread.iloc[-1] == 0


def test_fixed_design_and_thresholds():
    f = pd.DataFrame(1.0, columns=PREDICTORS + ["gap"], index=range(4))
    f.market_stress = [1.49, 1.5, 2.0, 0.5]
    f.slope_change = [3, -3.1, 0, 0]
    f.corr_change = [0, 0, -0.25, -0.2499]
    z = design(f)
    assert z.columns.tolist() == FEATURES and len(FEATURES) == 22
    assert z.turbulent.tolist() == [0, 1, 1, 0]
    assert z.unstable.tolist() == [0, 1, 1, 0]
    np.testing.assert_allclose(z.turbulent_raw_move, z.turbulent * z.raw_move)
    f.loc[1, "jump"] = np.nan
    with pytest.raises(ValueError):
        design(f)


def test_second_solver_handles_outliers_and_constant_column():
    gen = np.random.default_rng(79)
    a = gen.normal(size=(300, 6))
    a[0, 0] = 1000
    a[:, 2] = 5
    y = gen.normal(size=300)
    days = pd.Series(gen.integers(1, 30, 300))
    frame = pd.DataFrame(a)
    standard = score(fit(frame, y, days, list(frame)), frame)
    np.testing.assert_allclose(
        least_squares(a, y, days, a), standard, atol=1e-10, rtol=0
    )


def test_cancellation_gap_and_entry_day_return():
    p = np.zeros((4, 7, 4))
    p[:, :, 2:] = 50
    p[0, 1, 0] = 0.9
    p[1, 1, 0] = np.nan
    p[2, 2, 1] = np.nan
    p[3, 3, 0] = -1
    y, m = targets(p)
    np.testing.assert_allclose(y, label(p, 4))
    np.testing.assert_allclose(shocks(p, 0.3), y)
    assert m[0] == 0 and np.isnan(m[1:]).all() and y[1] == 0
    assert np.isnan(shocks(p, None)).sum() == 3
    assert (shocks(p, 1)[2:] < shocks(p, 0)[2:]).all()
    values, pnl = breakdown(p[2], np.array([10, 10]), 1)
    assert values[-1].tolist() == [500, 650] and pnl.tolist() == [-150]


def test_equal_exposure_and_no_exposure():
    r = np.zeros((2, len(FIELDS)))
    r[0] = [4, 2, 8, 4, 4, 4, 10, 2, 4, 3, 2]
    a = totals(r)
    np.testing.assert_allclose(a[0], [2, 2, 2, 2, 0.5, 0.1, 0.2])
    assert np.isnan(a[1, [0, 1, 2, 3, 6]]).all()


def test_full_family_of_intervals_reproduces():
    accounts = read("regime_accounts").query("start==2005 and segment=='standard'")
    counts = {}
    for group in ("bridge", "combined"):
        g = accounts[accounts.group.eq(group)].set_index(["policy", "case"]).trades
        n = g["candidate", "normal"]
        counts[group] = [n, g["candidate", "joint"], min(n, g["four", "normal"])]
    r = inference(read("blocks"), counts)
    pd.testing.assert_frame_equal(r, read("intervals"), rtol=1e-10, atol=1e-12)
    assert len(r) == 28 and (r.lower < 0).all() and (r.upper > 0).all()
    assert r.draws.eq(50000).all() and r.invalid.sum() == 0


@pytest.mark.parametrize("adv", [[0, 10], [-5, 4], [np.nan, 1], [np.inf, 1]])
def test_malformed_capacity(adv):
    with pytest.raises(ValueError):
        resize([10, 10], np.ones(2), np.array(adv), 1)
    with pytest.raises(ValueError):
        liquidity_cost(np.ones(2), np.array(adv), np.ones(2), np.ones(2))


def test_pair_resize_and_cost_floor():
    assert resize(
        [100, 200], np.array([50.0, 25.0]), np.array([1e6, 1e5]), 10
    ).tolist() == [20, 40]
    assert resize([100, 200], np.array([50.0, 25.0]), np.array([1e6, 1e3]), 10) is None
    assert resize([100, 100], np.array([50.0, 25.0]), np.array([1e6, 1e6]), 1) is None
    a, b = liquidity_cost(
        np.array([1000, 1000]),
        np.array([1e5, 1e5]),
        np.array([0, 0.01]),
        np.array([0.01, 0.02]),
    )
    np.testing.assert_allclose([a, b], [6, 1.5])


def test_every_execution_and_liquidity_total():
    e = read("execution")
    a = read("capacity")
    keys = ["group", "segment", "start", "policy", "case"]
    assert len(e) == 70 and len(a) == 64 and not e.duplicated(keys).any()
    years = read("years")
    growth = (1 + years.total).groupby([years[k] for k in keys]).prod() - 1
    np.testing.assert_allclose(e.set_index(keys).total.sort_index(), growth, atol=1e-12)
    np.testing.assert_allclose(e.profit, e.total * 1e5, atol=1e-7)
    assert (a.peak_signal_participation <= 0.010000001).all() and (
        a.placed <= a.wanted + 1e-8
    ).all()
    assert (a.trades + a.declined + a.missing_inputs == a.base_fills).all()
    np.testing.assert_allclose(
        a.before - a.crossing - a.impact - a.borrow, a.net, atol=1e-8
    )
    np.testing.assert_allclose(a.capital * a.total, a.net, atol=1e-7)
    assert a[a.wanted == 0].fraction.isna().all()


def test_exclusions_and_training_variants():
    i = read("influence")
    assert set(i.omitted) == {n for n, _ in exclusions()} and len(i) == 256
    assert i.unscored.sum() == 0 and i[~i.exclude_fit].decision_changes.sum() == 0
    d = i.query("omitted=='both_crises' and exclude_fit and skip_orders")
    assert (d[d.case == "joint"].total < 0).all() and (
        d[d.case == "normal"].total > 0
    ).all()
    g = read("training_gaps")
    assert (
        g.training_gaps.eq(6).all()
        and g.query("scenario=='flat' and case=='normal'").flips.sum() == 41
    )


def test_published_reconciliation():
    m = json.loads((REF / "challenger.json").read_text())
    assert set(m) == {"2024", "2025"}
    for r in m.values():
        for k in ["net", "change"]:
            assert r[k]["inputs"] == FEATURES and len(r[k]["coef"]) == 23
    refits = read("refits")
    assert (
        refits.decisions_changed.sum() == 0
        and refits.groupby("head").forecasts.sum().eq(7635).all()
    )
    playback = read("replay")
    assert playback.sessions.eq(252).all() and playback.signals.sum() == 55
    assert playback.iloc[:, 4:].all().all()
