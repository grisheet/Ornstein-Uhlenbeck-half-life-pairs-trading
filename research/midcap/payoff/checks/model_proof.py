import json
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from accounts import books, variants
from policy import (
    OUT,
    IN,
    inputs,
    labels,
    training,
    annual,
    features,
    fit,
    apply,
    scale,
    review,
    as_book,
    FEATURES0,
    STATE,
)
from engine import Fills, OPTIONS
from scalar import ledger
from evidence import measures


@pytest.fixture(scope="module")
def panel():
    return inputs()


@pytest.fixture(scope="module")
def windows():
    return {b.name: b for b in books()}


def test_model_scope():
    m = json.loads((OUT / "models.json").read_text())
    assert list(m) == list(map(str, range(1985, 2027)))
    for stages in m.values():
        for h, x in stages.items():
            assert x["features"] == FEATURES0 + ([] if h == "0" else STATE)
            assert set(x["features"]).isdisjoint(
                {"signal", "mature", "id_a", "id_b", "deadline", "net", "filled"}
            )


def test_timing_and_weights(panel):
    t, p, d = panel
    table = pd.read_csv(
        OUT / "windows.csv", parse_dates=["before", "latest_outcome", "first_test"]
    )
    for row in table.itertuples():
        use, cut = training(t, d["rank"], row.year)
        assert row.before == cut and row.latest_outcome < cut < row.first_test
        assert t.book[use].eq("rank").all()
        assert t.signal[use].dt.year.min() >= row.year - 15
        assert (d["rank"][(d["rank"] < row.first_test) & (d["rank"] >= cut)]).size >= 5


def test_shock_to_current_year_cannot_change_earlier_predictions(panel):
    t, p, c = panel
    boundary = t.signal.dt.year.eq(2024)
    modified = p.copy()
    modified[boundary.to_numpy(), :, :2] = 0.12
    z = labels(t, modified, c)
    out, _, model = annual(t, modified, c["rank"], z, delayed=False)
    original = json.loads((OUT / "models.json").read_text())
    for yr in (1985, 2005, 2023, 2024):
        for h in ("0", "5", "10"):
            np.testing.assert_allclose(
                model[str(yr)][h]["beta"], original[str(yr)][h]["beta"], atol=1.0e-11
            )
    saved = pd.read_csv(OUT / "forecasts.csv.gz")
    np.testing.assert_allclose(out.score0[boundary], saved.score0[boundary], atol=1.0e-12)
    assert (out.net[boundary] != saved.net[boundary]).any()


def test_weighted_constant_features():
    x = pd.DataFrame(np.ones((90, len(FEATURES0))), columns=FEATURES0)
    dates = pd.Series([0] * 80 + [1] * 10)
    answer = np.array([1.0] * 80 + [9.0] * 10)
    m = fit(x, answer, dates, 0)
    expected = (np.sqrt(80) + 4 * np.sqrt(10)) / (np.sqrt(80) + np.sqrt(10))
    np.testing.assert_allclose(apply(m, x), expected)


@pytest.mark.parametrize("h,val", [(0, 0), (5, 1), (10, 0)])
def test_small_sample_fallback(h, val):
    x = pd.DataFrame(
        np.zeros((59, len(FEATURES0) + (7 if h else 0))), columns=FEATURES0 + (STATE if h else [])
    )
    y = pd.Series(np.zeros(59))
    assert fit(x, y, y, h)["default"] == val


def test_risk_floor(panel):
    f = panel[0].iloc[:2].assign(innovation=[1e-7, 0.08])
    np.testing.assert_allclose(scale(f), [0.005, 0.04 * np.sqrt(10)])


@pytest.mark.parametrize("name", ["rank", "prior", "recent", "cross", "fund"])
def test_conditional_replay(name, windows, panel):
    b = windows[name]
    t, p, _ = panel
    models = json.loads((OUT / "models.json").read_text())
    for yr, s in b.signals.groupby(b.signals.signal.dt.year):
        x = t.iloc[s.eid]
        m = models[str(yr)]
        for h in (0, 5, 10):
            pfx = p[s.eid, :h] if h else None
            check = review(m[str(h)], x, pfx)
            np.testing.assert_allclose(check, s["score" + str(h)], atol=1e-12, equal_nan=True)
            if h:
                delayed = review(m[str(h)], x, pfx, entry=2)
                np.testing.assert_allclose(
                    delayed, s["late_score" + str(h)], atol=1e-12, equal_nan=True
                )


def test_no_early_barrier_for_delayed_entry(panel):
    t = panel[0].iloc[:1].assign(gap=0.1)
    marks = np.zeros((1, 5, 4))
    marks[:, :, 2:] = 1
    marks[0, 0, 0] = 0.08
    marks[0, 1, 1] = 0.08
    assert not features(t, marks, 1)[1].item() and features(t, marks, 2)[1].item()
    with pytest.raises(AssertionError):
        features(t, marks[:, :4])


def test_cross_group():
    f = pd.read_csv(IN / "events.csv.gz", dtype={"id_a": str, "id_b": str, "upper_id": str})
    for _, g in f.groupby("quarter"):
        a = g[g.book == "cross"]
        if a.empty:
            continue
        top = g[g.book == "rank"]
        others = np.where(a.id_a == a.upper_id, a.id_b, a.id_a)
        assert not (set(top.id_a) | set(top.id_b)) & set(others)


def artificial(n=1):
    ix = pd.bdate_range("2024-01-02", "2024-03-29")
    f = pd.DataFrame(
        dict(
            eid=np.arange(n),
            signal=ix[1],
            quarter=ix[0],
            mature=ix[23],
            gap=0.1,
            rank=np.arange(n) + 1,
            direct_approval=True,
            deadline=5,
            id_a="A",
            id_b="B",
        )
    )
    p = np.zeros((n, 22, 4))
    p[:, :, 2:] = 5.0
    return as_book("test", ix, f, p)


@pytest.mark.parametrize("h,lag", [(5, 1), (10, 1), (20, 1), (20, 2)])
def test_timeout_and_carry(h, lag):
    b = artificial()
    b.signals.deadline = h
    a = Fills(b, lag, lag).schedule()
    assert a.orders().iloc[0].days == h
    assert a.stats["total"] == pytest.approx(-0.05 * (0.002 + 0.01 * h / 252))


def test_order_capacity_and_equity():
    b = artificial(23)
    a = Fills(b).schedule(0, 0)
    assert a.stats["trades"] == 20 and a.stats["peak_exposure"] == pytest.approx(1.0)
    assert a.stats["capacity_skip"] == 3


@pytest.mark.parametrize("lag", [1, 2])
def test_timed_rule_ignores_barrier(lag):
    b = artificial()
    b.paths[0, lag - 1, 0] = 0.2
    b.paths[0, lag, 0] = 0.1
    b.paths[0, lag + 1, 1] = 0.03
    assert Fills(b, lag, lag).reason.item() == "target"
    fixed = replace(b, timed=True, signals=b.signals.assign(deadline=4))
    a = Fills(fixed, lag, lag).schedule(0, 0)
    assert a.orders().iloc[0].days == 4 and a.stats["total"] == pytest.approx(0.025 * 0.07)


@pytest.mark.parametrize("column", [0, 1, 2, 3])
def test_unavailable_leg(column):
    b = artificial(2)
    b.paths[0, 0, column] = np.nan
    b.paths[1, 2, column] = np.nan
    a = Fills(b).schedule(0, 0)
    assert a.stats["missing_entry"] == 1 and a.stats["missing_exit"] == 1
    assert a.stats["total"] == pytest.approx(-0.0075)
    for shock in (0.0, 0.3, 1.0):
        wealth = ledger(b, OPTIONS["gross"], shock=shock)[0]
        assert wealth[-1] == pytest.approx(1 - 0.025 * shock)


def test_actions_and_control(windows):
    for b in windows.values():
        a = {case: u for case, u, _ in variants(b)}
        np.testing.assert_array_equal(b.active, a["fixed"].active)
        assert a["all"].active.all()
        if "previous" in a:
            np.testing.assert_array_equal(a["previous"].active, a["exit_only"].active)
            np.testing.assert_array_equal(
                a["previous"].signals.deadline, a["entry_only"].signals.deadline
            )


def test_paired_exposure():
    w = np.array([[0.01, 0.005, 0.02, 0.1, 0.2, 0.01, 252.0, 0.5, 10.0]])
    np.testing.assert_allclose(measures(w)[0], [0.01, 0.005, 0.0, 0.0, 0.05])


def test_trade_reconciliation():
    t = pd.read_csv(OUT / "ledger.csv.gz", parse_dates=["signal", "entry", "exit"])
    assert (t.signal < t.entry).all() and (t.entry < t.exit).all()
    np.testing.assert_allclose(t.gross_pnl - t.fees - t.borrow, t.net, atol=1e-10)
    net = t.groupby(["group", "case"]).net.sum() / 10000
    a = pd.read_csv(OUT / "accounts.csv").set_index(["group", "case"])
    np.testing.assert_allclose(net, a.loc[net.index, "total"], atol=1e-10)
