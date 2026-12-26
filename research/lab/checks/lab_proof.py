"""Independent examples that require no price archive."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from audit import DT, universe
from evaluation import blocks, split
from models import (
    estimate,
    update,
    regimes,
    outcomes,
    objective,
    fit,
    predict,
    daily_model,
)
from replay import orders, account
from reconcile import reconcile


def paths(n):
    p = np.zeros((n, 22, 4))
    p[:, :, 2:] = 10.0
    return p


def test_prior_cap_rank_ties_codes_and_invalid_shares():
    a = np.zeros(7, dtype=DT)
    a["id"] = [12, 9, 8, 7, 6, 5, 4]
    a["sh"] = [10, 10, 11, 11, 12, 10, 11]
    a["ex"] = [1, 2, 3, 1, 1, 6, 3]
    a["prc"] = [-5, 5, 1, 3, 99, 99, 99]
    a["shares"] = [2, 2, 9, 5, 10, 10, 0]
    np.testing.assert_array_equal(universe(a, 1), [9, 12, 8])


def test_slope_clipped_only_at_use():
    x = np.linspace(-0.01, 0.01, 252)
    ols, state = estimate(np.column_stack([x * 3, x])[None])
    assert ols[0] == 2 and state[0][0] == pytest.approx(3)
    assert state[1][0] > 0


def test_kalman_updates_toward_new_relationship():
    x = np.linspace(-0.02, 0.02, 252)
    y = x * 0.6
    y[-50:] = 1.4 * x[-50:]
    ols, state = estimate(np.column_stack([y, x])[None])
    assert ols[0] < state[0][0] <= 1.4 + 1e-12


def test_zero_variance_rejected():
    with pytest.raises(ValueError):
        estimate(np.zeros((1, 252, 2)))


def test_stress_and_drop_flags():
    x = np.tile([-0.01, 0.01], 126)
    r = np.column_stack([x, x])[None]
    r[:, -63:, 0] *= -1
    r[:, -21:] *= 3
    a, b = regimes(r)
    assert a[0] and b[0]


def test_first_event_absorbs_reversal_and_missing_marks():
    p = paths(4)
    p[0, 0, 0] = 0.1
    p[0, 1, 0] = -0.3
    p[0, 2, 0] = np.nan
    p[1, 5, 1] = 0.1
    p[2, 6, 2] = 0
    p[2, 7, 0] = 0.3
    risk, events, y = outcomes(p, np.full(4, 0.1))
    np.testing.assert_array_equal(
        risk, [[1, 0, 0, 0], [1, 4, 1, 0], [1, 4, 1, 0], [1, 4, 5, 10]]
    )
    assert (
        events.sum() == 2 and (y[0, :, 0] == 1).all() and y[1, 0, 2] == y[1, 1, 1] == 1
    )
    assert y[2, 0, 2] == 1 and np.isnan(y[2, 1:]).all() and (y[3, :, 2] == 1).all()


@pytest.mark.parametrize("day", [1, 2, 5, 6, 10, 11, 20])
def test_interval_endpoints(day):
    p = paths(1)
    p[0, day - 1, 1] = 0.2
    risk, ev, y = outcomes(p, np.array([-0.2]))
    np.testing.assert_array_equal(y[0, :, 1], np.array([5, 10, 20]) >= day)
    assert risk.sum() == day and ev.sum() == 1


def test_daily_geometric_aggregation():
    p = daily_model(np.tile([0.1, 0.2], (1, 4, 1)))[0]
    survival = 0.7 ** np.array([5, 10, 20])
    np.testing.assert_allclose(p[:, 2], survival)
    np.testing.assert_allclose(p[:, 0], (1 - survival) / 3)
    np.testing.assert_allclose(p.sum(1), 1.0)


def test_likelihood_gradient_by_finite_differences():
    rng = np.random.default_rng(7)
    args = rng.normal(size=(17, 3)), rng.integers(1, 5, (17, 4)), rng.random((17, 4, 2))
    error = check_grad(
        lambda w: objective(w, *args)[0],
        lambda w: objective(w, *args)[1],
        rng.normal(size=14),
    )
    assert error < 1e-6


def test_prediction_independent_of_other_test_rows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 3))
    risks = np.ones((200, 4))
    event = np.eye(3)[rng.integers(0, 3, (200, 4))][:, :, :2]
    model = fit(x, risks, event)
    one = predict(model, x[:1])[0]
    many = predict(model, np.vstack([x[:1], x[1:] * 1e9]))[0]
    np.testing.assert_allclose(many[:1], one)


def test_embargo_and_cross_exclusion():
    calendar = pd.bdate_range("2004-01-01", "2005-03-01")
    cut = calendar[calendar < "2005-01-01"][-5]
    t = pd.DataFrame(
        dict(
            signal=pd.to_datetime(["2004-10-01"] * 3 + ["2005-01-03"]),
            primary=[False, True, True, True],
            book=["rank", "rank", "cross", "cross"],
            mature=[
                cut - pd.Timedelta(days=1),
                cut,
                cut - pd.Timedelta(days=1),
                pd.Timestamp("2005-02-01"),
            ],
        )
    )
    train, test, _ = split(t, calendar, 2005)
    np.testing.assert_array_equal(train, [1, 0, 0, 0])
    np.testing.assert_array_equal(test, [0, 0, 0, 1])


def test_fees_borrow_and_no_pre_entry_gains():
    p = paths(1)[0]
    p[0, 0] = 0.7
    p[1, :2] = [0.10, -0.04]
    v = orders(p, (1, 0.1, 0.001), 1, "equal", 1, 1)
    np.testing.assert_allclose(v.sum(0)[:4], [0.07, 0.00203, 0.01 / 252, 2.03])
    assert v[-1, 4] == 0


@pytest.mark.parametrize("lag", [1, 2])
def test_rebalance_lag_and_gross(lag):
    p = paths(1)[0]
    p[:4, :2] = [[0.1, 0.03], [0.05, -0.1], [-0.08, 0.12], [0.1, 0.2]]
    initial = (1.0, 0.25, 0.0001)
    c = orders(p, initial, 1.0, "rolling", lag, 4)
    beta = update(initial, p[0, :2])[0].clip(0.25, 2.0)
    assert c[1, 5] / c[1, 4] == pytest.approx((1 - beta) / (1 + beta))
    assert c[1, 4] == pytest.approx(1 + p[lag, :2].mean())
    assert c[1, 1] == pytest.approx(c[1, 3] * 0.001 * lag)
    before = c[:2].copy()
    p[lag + 1 :, 0] = 0.4
    np.testing.assert_allclose(orders(p, initial, 1.0, "rolling", lag, 4)[:2], before)


def test_invalid_order_fails_closed():
    p = paths(1)[0]
    p[2, 3] = -22
    with pytest.raises(ValueError):
        orders(p, (1.0, 0.1, 0.01), 1.0, "rolling", 1, 2)


def test_tied_entries_and_independent_book_detects_tampering():
    dates = pd.bdate_range("2009-01-02", periods=5)
    t = pd.DataFrame(dict(signal=[dates[0]] * 2, eid=[0, 1]))
    ledger = pd.DataFrame(
        dict(eid=[0, 1], entry=dates[[1, 1]], exit=dates[[3, 4]], days=[2, 3])
    )
    p = paths(2)
    p[0, 1, 0] = 0.12
    hist = np.random.default_rng(8).normal(size=(2, 252, 2)) * 0.02
    ols, state = estimate(hist)
    daily, trades, _ = account(dates, ledger, t, p, state, ols, "standard", "rolling")
    assert trades["size"][1] == pytest.approx((10000 - 0.5) * 0.05)
    info = dict(group="rank", case="standard", method="rolling")
    daily = daily.assign(**info)
    trades = trades.assign(**info)
    reconcile(t, hist, p, trades, daily)
    trades.loc[0, "common"] += 0.01
    with pytest.raises(ValueError):
        reconcile(t, hist, p, trades, daily)


@pytest.mark.parametrize("length", [4, 8])
def test_blocks_retain_quarter_sequence(length):
    a = blocks(length, n=100)
    assert a.shape == (100, 80)
    assert (np.diff(a.reshape(-1, length), axis=1) % 80 == 1).all()
    np.testing.assert_array_equal(a, blocks(length, n=100))


def test_snapshot_declines_unfitted_year():
    from snapshot import score

    dates = pd.bdate_range("2025-01-01", periods=252)
    with pytest.raises(ValueError, match="No frozen fold"):
        score(pd.DataFrame(dict(date=dates)), {"2024": {}})


def test_snapshot_duplication_rejected():
    from snapshot import score

    with pytest.raises(ValueError, match="Invalid trading sessions"):
        score(pd.DataFrame(dict(date=["2020-01-02"] * 252)), {})


def test_snapshot_ou_estimate_by_centered_regression():
    from snapshot import inputs

    rng = np.random.default_rng(778)
    market = rng.normal(scale=0.01, size=252)
    log = rng.normal(scale=0.01, size=(252, 2))
    log[-1, 0] = -0.2
    lvl = (log[:, 0] - log[:, 1]).cumsum()
    x = lvl[:-1] - lvl[:-1].mean()
    y = np.diff(lvl)
    speed = -(x @ y) / (x @ x)
    sigma = np.sqrt(((y - y.mean() + speed * x) ** 2).sum() / 249)
    gap = lvl[-1] - lvl[:-1].mean() - y.mean() / speed
    params = inputs(np.expm1(log), market)
    np.testing.assert_allclose(
        params[:3],
        [
            np.log(abs(gap) / sigma),
            abs(gap) * np.sqrt(2 * speed) / sigma,
            np.log(speed),
        ],
    )


def test_public_aggregates_balance_and_years_compound():
    from report import read

    annual = read("years")
    for row in read("accounts").itertuples():
        use = annual[
            (annual.group == row.group)
            & (annual.method == row.method)
            & (annual["case"] == row.case)
        ]
        assert len(use) == 20 and use.year.nunique() == 20
        assert (1 + use.total).prod() - 1 == pytest.approx(row.total)
        assert row.spread + row.common - row.fees - row.borrow == pytest.approx(
            row.total * 1e4
        )


def test_public_calendar_and_inference():
    from report import read

    panels = read("panels")
    assert len(panels) == 460 and (panels.formation < panels["first"]).all()
    assert (panels.members == 400).all() and not panels.duplicated(
        ["sample", "formation"]
    ).any()
    intervals = read("intervals")
    assert len(intervals) == 24 and (intervals.positive == (intervals.low > 0)).all()
    assert (intervals.low <= intervals.high).all()
    folds = read("folds")
    assert (folds.last_mature < folds.embargo).all() and (
        folds.embargo < folds.first_test
    ).all()
    assert folds.tested.sum() == 2034
