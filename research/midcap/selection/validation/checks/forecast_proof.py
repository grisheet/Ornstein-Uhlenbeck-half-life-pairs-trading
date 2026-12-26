import json
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from direct import outcomes, decision, cumulative, training, predict, objective, fit
from timing import labels, walk, H, ou
from study import IN, OUT


def paths(n):
    marks = np.zeros((n, 22, 4))
    marks[:, :, 2:] = 10.0
    return marks


def test_late_recovery_after_a_stop():
    marks = paths(1)
    marks[0, 1, 1] = 0.075
    marks[0, 7, 0] = 0.15
    good, touch, before = labels(marks, np.array([0.1]))
    assert good.item() and touch.tolist() == [[False, True, True]] and not before.any()
    y, risk, complete = outcomes(marks, np.array([0.1]))
    assert (y == 1).all() and complete.all() and risk.tolist() == [[True, False, False]]


def test_incomplete_observation():
    marks = paths(2)
    marks[0, 1, 0] = 0.10
    marks[:, 8, 2] = 0
    # The second pair has no observable target before the missing quote.
    marks[1, 10, 0] = 0.30
    y, risk, good = outcomes(marks, np.array([0.1, 0.1]))
    assert not good.any() and y.tolist() == [[0, 0, 0], [2, -1, -1]]
    assert risk.tolist() == [[True, False, False], [True, False, False]]


@pytest.mark.parametrize("day", [1, 5, 6, 10, 11, 20, 21])
def test_interval_endpoints(day):
    x = paths(1)
    x[0, day - 1, 0] = 0.12
    y, risk, good = outcomes(x, np.array([0.10]))
    assert good.item() and np.array_equal(y[0] == 0, np.asarray(H) >= day)
    assert np.array_equal(risk[0], np.array([0, 5, 10]) < day)


def test_antithetic_barrier_formula():
    n = 1024
    seed = 11341
    rng = np.random.default_rng(seed)
    x = np.array([0.7, 2.0, 4.0, 8.0])
    ratio = np.array([0.65, 1.0, 1.2, 2.0])
    shocks = rng.standard_t(5, (20, n // 2)) * np.sqrt(3 / 5)
    g = rng.standard_normal((20, n // 2))
    for k, (hit, first) in enumerate(walk(x, ratio, seed, n)):
        for i, d in enumerate(x):
            scale = np.sqrt(1 + 0.5 * (ratio[i] ** 2 - 1) * 0.5 ** (np.arange(20) / 20))
            z = shocks * scale[:, None] if k == 0 else g
            move = np.concatenate([z, -z], axis=1).cumsum(axis=0)
            days = np.arange(1, 21)[:, None]
            upper = np.where(move >= d / 2, days, 21).min(axis=0)
            lower = np.where(move <= -d / 2, days, 21).min(axis=0)
            for j, h in enumerate(H):
                assert hit[i, j] == (upper <= h).mean()
                assert first[i, j] == ((upper <= h) & (upper < lower)).mean()


def test_ou_barrier_probabilities():
    touch, before = ou(np.array([1.0, 5.0]), np.array([0.05, 0.25]), 512)
    assert (before <= touch).all() and (np.diff(before, axis=1) >= 0).all()


def test_conditional_to_cumulative():
    h = np.array([[[0.2, 0.1, 0.7], [0.5, 0.25, 0.25], [0.4, 0.2, 0.4]]])
    expected = np.array([[[0.2, 0.1, 0.7], [0.55, 0.275, 0.175], [0.62, 0.31, 0.07]]])
    np.testing.assert_allclose(cumulative(h), expected)


def test_objective_gradient():
    rng = np.random.default_rng(58)
    design = np.column_stack([np.ones(45), rng.normal(size=(45, 4))])
    y = rng.integers(0, 3, 45)
    err = check_grad(
        lambda p: objective(p, design, y)[0],
        lambda p: objective(p, design, y)[1],
        rng.normal(size=10),
    )
    assert err < 1e-6


def test_zero_features_give_empirical_rates():
    x = np.ones((25, 4))
    y = np.tile(np.repeat([0, 1, 2], [10, 5, 10])[:, None], (1, 3))
    result = fit(x, y, np.ones_like(y, dtype=bool))
    model, prior = predict(result, x)
    np.testing.assert_allclose(model, prior, atol=2e-7)


def test_symmetric_prediction_cannot_cover_fees():
    p = np.tile([0.4, 0.4, 0.2], (2, 3, 1))
    scores, h, approve = decision(p, np.array([0.7, 0.1]))
    assert (scores < 0).all() and not approve.any() and (h == 5).all()


def test_direct_time_limit():
    p = np.array([[[0.1, 0.18, 0.72], [0.5, 0.2, 0.3], [0.51, 0.42, 0.07]]])
    z, h, approve = decision(p, np.array([-0.2]))
    assert h.item() == 10 and approve.item()
    assert z[0, 1] == pytest.approx(0.05 * 0.3 - 0.002 - 0.1 / 252)


def test_direct_forecasts_and_information_boundary():
    data = pd.read_csv(
        IN / "direct.csv.gz", parse_dates=["signal", "mature"], float_precision="round_trip"
    )
    cal = pd.read_csv(IN / "direct_calendar.csv.gz", parse_dates=["date"])
    sessions = pd.DatetimeIndex(cal[cal.book.eq("rank")].date)
    saved = json.loads((OUT / "direct_models.json").read_text())
    features = saved["features"]
    assert not set(features) & {
        "mature",
        "chosen",
        "direct_approval",
        "deadline",
        "net",
        "previous",
    }
    result = pd.read_csv(
        OUT / "direct_events.csv.gz", parse_dates=["signal"], float_precision="round_trip"
    )
    for yr, f in result.groupby(result.signal.dt.year):
        eligible, end = training(data, sessions, yr)
        prev = data[eligible]
        assert prev.book.eq("rank").all() and prev.signal.dt.year.min() >= yr - 15
        assert prev.mature.max() < end < f.signal.min()
        assert (sessions[sessions < f.signal.min()] >= end).sum() >= 5
        model = saved["years"][str(yr)]
        np.testing.assert_allclose(model["mean"], prev[features].mean(), atol=1e-10)
        p, prior = predict(model, f[features].to_numpy())
        for j, h in enumerate(H):
            np.testing.assert_allclose(f["model_target" + str(h)], p[:, j, 0], atol=1e-11)
            np.testing.assert_allclose(f["frequency_stop" + str(h)], prior[:, j, 1], atol=1e-11)
        z, limit, use = decision(p, f.gap.to_numpy())
        assert np.array_equal(use, f.direct_approval) and np.array_equal(limit, f.deadline)


def test_trade_costs_versus_ledger():
    t = pd.read_csv(OUT / "direct_trades.csv", parse_dates=["entry", "exit", "signal"])
    np.testing.assert_allclose(t.gross_pnl - t.fees - t.borrow, t.net, atol=1e-9)
    assert (t.entry > t.signal).all() and (t.exit > t.entry).all()
    q = pd.read_csv(OUT / "direct_summary.csv").set_index("group")
    np.testing.assert_allclose(t.groupby("group").net.sum() / 1e4, q.net.sort_index(), atol=1e-11)


def test_competing_forecast_labels_against_independent_first_passage():
    idx = pd.read_csv(IN / "direct.csv.gz", usecols=["eid"]).eid
    f = pd.read_csv(OUT / "direct_events.csv.gz")
    with np.load(IN / "direct.npz") as z:
        p = z["path"][pd.Index(idx).get_indexer(f.eid)]
    good, touch, before = labels(p, abs(f.gap.to_numpy()))
    assert np.array_equal(f.complete, good)
    for j, h in enumerate(H):
        assert np.array_equal(before[good, j], f["observed" + str(h)][good].eq(0))


def test_payoff_estimates_ignore_later_performance():
    from payoff import estimate

    rng = np.random.default_rng(3920)
    data = rng.standard_normal((30, 3))
    groups = np.tile(np.arange(30)[:, None] % 3, (1, 3))
    gap = rng.uniform(0.03, 0.5, 30)
    train = np.arange(30) < 21
    x = estimate(train, data, groups, gap)
    data[21:] = 1.0e6
    groups[21:] = -1
    gap[21:] = 0.0
    y = estimate(train, data, groups, gap)
    for a, b in zip(x, y, strict=True):
        np.testing.assert_array_equal(a, b)


def test_payoff_account_bridge():
    bridge = pd.read_csv(OUT / "payoff_bridge.csv")
    s = bridge.groupby("group").sum(numeric_only=True)
    expected = pd.read_csv(OUT / "direct_summary.csv").set_index("group")
    np.testing.assert_allclose(s["net"], expected.net.sort_index() * 10000, atol=1.0e-8)
    np.testing.assert_allclose(
        bridge.forecast
        + bridge.event_difference
        + bridge.price_difference
        + bridge.charge_difference,
        bridge.net,
        atol=1.0e-8,
    )
    assert bridge.loc[bridge.reason.eq("timeout"), "ideal_gross"].eq(0).all()


def test_payoff_uses_original_deadlines():
    z = pd.read_csv(OUT / "payoff_forecasts.csv.gz").set_index("eid").sort_index()
    x = pd.read_csv(OUT / "direct_events.csv.gz").set_index("eid").sort_index()
    assert z.index.equals(x.index) and z.deadline.equals(x.deadline)
    assert z.direct_approval.equals(x.direct_approval)
    np.testing.assert_allclose(z.raw, x[["score5", "score10", "score20"]].max(axis=1), atol=1e-11)
    assert (z.observed.isna() == z.category.lt(0)).all()


def test_direct_outcomes_use_the_correct_shares():
    f = pd.read_csv(
        OUT / "direct_trades.csv", dtype={"id_a": str, "id_b": str, "long": str, "short": str}
    )
    d = (
        pd.read_csv(IN / "direct.csv.gz", dtype={"id_a": str, "id_b": str})
        .set_index("eid")
        .loc[f.eid]
    )
    assert np.array_equal(f.long, np.where(d.gap < 0, d.id_a, d.id_b))
    assert np.array_equal(f.short, np.where(d.gap < 0, d.id_b, d.id_a))
