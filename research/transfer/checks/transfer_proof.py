"""Unit and consistency checks. All tests run on a source-only checkout."""

import numpy as np
import pandas as pd
import pytest
from core import ROOT, REF, digest, verify_subsets
from assemble import ranking, benchmark, extract
from audit import DT
from clockbook import stream, compare, CASES
from inference import values, growth, intervals, unavailable
from calendar_test import apply


def example(n=1):
    d = pd.bdate_range("2021-04-01", periods=12)
    rows = [
        dict(
            signal=d[0],
            review=d[0],
            eid=i,
            id_a=10 + i * 2,
            id_b=11 + i * 2,
            eligible=True,
            full=i + 0.5,
            risk=0.01,
            price_long=50.0,
            price_short=50.0,
            beta_long=1.0,
            beta_short=1.0,
        )
        for i in range(n)
    ]
    p = np.zeros((n, 7, 4))
    p[:, :, 2:] = 50
    return pd.DataFrame(rows), d, p


def test_tie_breaks_and_codes():
    a = np.zeros(6, dtype=DT)
    a["id"] = [2, 1, 3, 4, 5, 6]
    a["sh"] = [11, 10, 10, 11, 12, 11]
    a["ex"] = [1, 2, 3, 3, 1, 4]
    a["prc"] = [10, -10, 7, 5, 70, 90]
    a["shares"] = [3, 3, 5, 0, 40, 8]
    np.testing.assert_array_equal(ranking(a), [3, 1, 2])


def test_market_fixed_at_formation_and_uses_no_future():
    r = np.zeros((300, 3))
    r[:, 1] = 0.01
    p = np.full_like(r, 10.0)
    p[251, 2] = 1.0
    z, k = benchmark(r, p)
    assert k == 2
    r[280:, 0] = np.nan
    p[280:, 1] = 0.0
    np.testing.assert_array_equal(benchmark(r, p)[0][:280], z[:280])
    np.testing.assert_allclose(z, np.log1p(0.01) / 2)


def test_formation_clock_and_orientation():
    d = pd.bdate_range("2019-01-02", periods=300)
    r = np.zeros((300, 2))
    r[:, 1] = np.arange(300) / 1000
    p = np.full_like(r, 10)
    row = dict(id_a="a", id_b="b", signal=d[260], mature=d[282], gap=1.0)
    data, _ = extract([row], d, np.array(["a", "b"]), r, p)
    h, market, path = data[0]
    assert h[0, 0] == 0.009 and h[-1, 0] == path[0, 0] == 0.26 and path[6, 0] == 0.266
    assert len(market) == 252
    row["signal"] = d[-7]
    row["mature"] = pd.NaT
    with pytest.raises(ValueError):
        extract([row], d, ["a", "b"], r, p)
    assert extract([row], d, ["a", "b"], r, p, late=True)[0][0][2][-1, 0] == 0.299


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("hold", [1, 4])
def test_costs_and_order_timing(case, hold):
    f, d, p = example()
    c = CASES[case]
    p[0, : c.lag + 1, 0] = 0.35
    p[0, c.lag + 1, :2] = [0.04, -0.02]
    a, o = stream(f, d, p, case, hold)
    row = o.iloc[0]
    assert row.qty_long == row.qty_short == 50
    assert row.fill_date == d[c.lag] and row.end == d[c.lag + hold]
    assert row.pnl == pytest.approx(150.0)
    assert row.turnover == pytest.approx(10050.0)
    assert row.fee == pytest.approx(10050 * c.bps / 1.0e4 + 4 * c.ticket)
    assert row.borrow == pytest.approx((2500 + 2450 * (hold - 1)) * c.loan / 252)
    assert a.nav.iloc[-1] == pytest.approx(100000 + row.net)
    if case != "friction":
        compare(f, d, p, a, o, case, hold, False)


def test_declines_do_not_use_future_prices():
    f, d, p = example(2)
    a, o = stream(f, d, p)
    p[1, 1, 2] = -10.0
    p[0, 2:, 0] = 0.1
    b, w = stream(f, d, p)
    pd.testing.assert_frame_equal(
        o[["eid", "qty_long", "qty_short", "equity"]],
        w[["eid", "qty_long", "qty_short", "equity"]],
    )
    assert w.iloc[0].status == "canceled" and w.iloc[0].net == 0
    assert b.nav.iloc[-1] != a.nav.iloc[-1]
    compare(f, d, p, b, w, "normal", 1, False)


def test_held_gap_exits_at_first_invalid_mark():
    f, d, p = example()
    p[0, 2, 3] = np.nan
    p[0, 3, 0] = 0.25
    a, o = stream(f, d, p, holding=4)
    assert o.status.iat[0] == "gap" and o.end.iat[0] == d[2]
    assert o.pnl.iat[0] == pytest.approx(-750)
    compare(f, d, p, a, o, "normal", 4, False)


def test_duplicate_leg_and_priority():
    f, d, p = example(3)
    f.loc[0, "id_b"] = f.id_a[2]
    a, o = stream(f, d, p)
    assert o.eid.to_list() == [2, 1, 0] and o.status.iat[-1] == "shared_name"
    assert verify_subsets(o, f, p, d) == 6
    compare(f, d, p, a, o, "normal", 1, False)


def test_no_training_no_positions():
    f, d, p = example()
    f.eligible = False
    a, o = stream(f, d, p, all_pairs=True)
    assert o.empty and (a.nav == 1.0e5).all() and a.ret.sum() == 0.0


def test_refit_skips_year_and_handles_no_coefficients():
    f, _, _ = example()
    f.loc[1] = f.iloc[0]
    f.loc[1, "signal"] = pd.Timestamp("2022-04-01")
    model = {"inputs": [], "coef": [1.0], "center": [], "scale": []}
    assert not apply(
        f, {2021: {"full": model, "constant": model}}, skip=[2021]
    ).eligible.any()


def test_bootstrap_matched_scaling_and_empty_control():
    q = np.array(
        [[0.2, -0.4, 0.3, 1.0, 3.0, 5.0, 100.0], [0.1, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    v = values(q)
    np.testing.assert_allclose(v[0], [0.01, -0.02, 0.005, 0.05])
    assert np.isnan(v[1, 2:]).all()
    z = pd.DataFrame(intervals("s", 2005, np.tile(q[0], (80, 1)), 29, 100))
    assert not z.interpretable.any() and not z.passed.any()


def test_availability_clustered_by_day():
    tr = pd.DataFrame(
        dict(net=[1.0, -1.0], fill_date=["2022-01-03"] * 2, status=["filled"] * 2)
    )
    v = unavailable(tr, 45)
    assert v["fill_days"] == 1 and v["high"] == v["low"] == 0.0


def test_plans_and_folds():
    for prefix in ["PLAN", "LATE"]:
        assert (
            digest(ROOT / (prefix + ".md"))
            == (ROOT / (prefix + ".sha256")).read_text().split()[0]
        )
    f = pd.read_csv(REF / "folds.csv")
    assert (f.available == (f.n_train >= 250)).all()
    assert (f.last_seen < f.embargo).all() and len(f) == 40


def test_accounts_and_years():
    a = pd.read_csv(REF / "accounts.csv")
    y = pd.read_csv(REF / "years.csv")
    assert (a.trades + a.canceled + a.declined == a.candidates).all()
    np.testing.assert_allclose(a.profit, a.total * 1e5, atol=1e-7)
    np.testing.assert_allclose(
        a.profit, a.spread + a.common - a.borrow - a.fees, atol=1e-7
    )
    for row in a[a.rule == "base"].itertuples():
        t = y[(y.group == row.group) & (y.start == row.start)]
        assert len(t) == 20 and growth(t.total) == pytest.approx(row.total)


def test_tied_size_prioritizes_balance_only_when_explicit():
    f, d, p = example()
    p[:, :, 2:] = 20.0
    f.price_short = f.price_long = 20.0
    _, old = stream(f, d, p)
    _, new = stream(f, d, p, prefer_balance=True)
    assert old.can_improve.iat[0] and old.opening.iat[0] == new.opening.iat[0]
    assert tuple(old.loc[0, ["qty_long", "qty_short"]]) == (124, 126)
    assert tuple(new.loc[0, ["qty_long", "qty_short"]]) == (125, 125)


def test_binding_envelope_precludes_better_tie():
    from balance import tighten
    from portfolio import State

    # A balanced order would use $25 in beta headroom. Only $20 remains.
    qty = tighten(
        (124, 126),
        (20, 20),
        (1.01, 1),
        np.array([0.0, 980.0]),
        State(1e5, 5000, 0, 980.0, 1),
    )
    assert qty == (124, 126)


def test_quarter_coverage_and_disjoint_cohorts():
    coverage = pd.read_csv(REF / "coverage.csv")
    assert len(coverage) == 800 and coverage.events.sum() == 6140
    assert (coverage.formation < coverage.quarter).all()
    assert (coverage.groupby("quarter").members.sum() == 3300).all()
    x = pd.read_csv(REF / "calendar_accounts.csv")
    x = x[x.rule == "base"]
    assert x.groupby("segment").signals.sum().to_dict() == {
        "late": 1864,
        "standard": 6140,
    }
    assert (x.signals >= x.scored).all() and (x.trades <= x.approvals).all()


def test_accounting_across_holding_periods():
    x = pd.read_csv(REF / "calendar_accounts.csv")
    ref = pd.read_csv(REF / "accounts.csv")
    key = ["group", "start"]
    for original, new in [("base", "one"), ("four", "base"), ("four_joint", "joint")]:
        a = ref[ref.rule == original].set_index(key).sort_index()
        b = x[(x.segment == "standard") & x.rule.eq(new)].set_index(key).sort_index()
        pd.testing.assert_frame_equal(
            a[["trades", "total", "profit"]], b[["trades", "total", "profit"]]
        )
    np.testing.assert_allclose(x.profit, x.total * 1e5, atol=1e-7)
    np.testing.assert_allclose(
        x.profit, x.spread + x.common - x.fees - x.borrow, atol=1e-7
    )


def test_interval_flags_and_missing_draws():
    for name, n in [("intervals", 32), ("calendar_intervals", 12)]:
        t = pd.read_csv(REF / (name + ".csv"))
        assert len(t) == n and (t.passed == (t.interpretable & (t.low > 0))).all()
        if name == "intervals":
            assert t.loc[t.invalid > 0, ["low", "high"]].isna().all().all()
        else:
            assert not t[t.trades < 30].interpretable.any()


def test_training_vs_trading_omissions():
    results = pd.read_csv(REF / "influence.csv")
    old = pd.read_csv(REF / "calendar_accounts.csv")
    for key, data in results.groupby("segment"):
        assert list(data.year) == list(range(1990, 2025))
        base = old[
            (old.segment == key) & (old.start == 2005) & (old.group == "bridge")
        ].set_index("rule")
        np.testing.assert_allclose(data.baseline, base.loc["base", "total"])
        assert (data.trades_kept + data.trades_lost == base.loc["base", "trades"]).all()
        pre = data[data.year < 2005]
        np.testing.assert_allclose(pre.remove_training, pre.remove_both)
        np.testing.assert_allclose(pre.remove_trades, pre.baseline)
        assert data.iloc[-1].decision_flips == 0
        assert data.iloc[-1].remove_training == pytest.approx(data.iloc[-1].baseline)
        assert data.loc[data.year == 2008, "remove_both"].iat[0] == pytest.approx(
            base.loc["no_2008", "total"]
        )


def test_dashboard_all_views_and_balances():
    import json
    from dashboard import dashboard_data

    data = dashboard_data()
    assert len(data) == len({(r["group"], r["start"], r["mode"]) for r in data}) == 24
    json.dumps(data, allow_nan=False)
    for r in data:
        assert growth(r["annual"]) == pytest.approx(r["pnl"] / 100000, abs=1.0e-11)
        assert growth(r["stress"]) == pytest.approx(r["joint"], abs=1.0e-11)
        assert len(r["omissions"]) == (
            35
            if r["mode"] != "one" and r["group"] == "bridge" and r["start"] == 2005
            else 0
        )
