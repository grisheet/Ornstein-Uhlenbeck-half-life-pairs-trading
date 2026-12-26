"""Regression, timing, sizing and accounting checks without any private market data."""

import sqlite3
import numpy as np
import pandas as pd
import pytest
from paper import decision, record
from example import example
from forecast import review, valid, fit, score, label, split, calibrate
from portfolio import size, State, execute, account, eligible
from early import signal_features
from checkbook import reconcile
from evidence import compounded, metrics
from source import REF


def path(n=1):
    p = np.zeros((n, 7, 4))
    p[:, :, 2:] = [30.0, 25.0]
    return p


def rows(n=2):
    dates = pd.bdate_range("2006-04-04", periods=12)
    q = pd.DataFrame(
        [
            dict(
                eid=k,
                review=dates[0],
                eligible=True,
                break_flag=False,
                stress=False,
                full=0.1 + k * 0.01,
                simple=0.2,
                price_long=30.0,
                price_short=25.0,
                risk=0.01,
                beta_long=1.0,
                beta_short=0.95,
                id_a=k * 2,
                id_b=k * 2 + 1,
            )
            for k in range(n)
        ]
    )
    return q, dates


@pytest.mark.parametrize("phase", ["signal", "review"])
def test_standalone_model(phase):
    result = decision(example(phase))
    assert result["pre_screen"] == "excluded"
    assert result["expected_net"] == pytest.approx(
        -0.0021216711518515317 if phase == "signal" else -0.0016546121269022504
    )


@pytest.mark.parametrize(
    "key", ["dates", "prices", "long", "market", "as_of", "signal", "extra"]
)
def test_bad_packet(key):
    pkt = example("review")
    if key == "dates":
        pkt[key][50] = pkt[key][49]
    if key == "prices":
        pkt[key][0] = 0.0
    if key == "long":
        pkt[key].append(0.01)
    if key == "market":
        pkt[key][-2] = np.nan
    if key in ("as_of", "signal"):
        pkt[key] = "2024-03-05"
    if key == "extra":
        pkt["label"] = True
    with pytest.raises(ValueError):
        decision(pkt)


def test_duplicate_journal_retains_original(tmp_path):
    result = decision(example("signal"))
    file = tmp_path / "test.sqlite"
    record(result, file)
    result["expected_net"] = 10.0
    with pytest.raises(ValueError):
        record(result, file)
    record(decision(example("review")), file)
    with sqlite3.connect(file) as conn:
        rows = conn.execute("select result from journal").fetchall()
        assert len(rows) == 2 and "no_expected_profit" in rows[0][0]


def test_confirmation_after_barrier_is_rejected():
    pkt = example("review")
    pkt["long"][-1] = 0.2
    assert "barrier_at_review" in decision(pkt)["reasons"]


def test_signal_has_no_confirmation_feature():
    packet = example("signal")
    h = np.column_stack([packet["long"], packet["short"]])[None]
    m = np.array([packet["market"]])
    feat, price = signal_features(h, m, np.array([[1.0, 2.0]]))
    assert feat.progress.iat[0] == 0.0
    changed = price.copy()
    changed[0, 0] = 0.17
    with pytest.raises(AssertionError):
        review(h, m, changed, at_signal=True)


def test_estimates_against_independent_ols():
    rng = np.random.default_rng(44)
    x, y = rng.normal(size=(2, 63))
    b, se2, c = calibrate(x[None], y[None])
    w, cov = np.polyfit(x, y, 1, cov=True)
    np.testing.assert_allclose(
        [b[0], se2[0], c[0]], [w[0], cov[0, 0], np.corrcoef(x, y)[0, 1]]
    )


def test_training_clip_and_date_weights():
    x = pd.DataFrame(dict(x=[10.0, -1.0, 1.0]))
    d = pd.Series(pd.to_datetime(["2005-01-01", "2005-01-01", "2005-01-02"]))
    m = fit(x, np.array([0.11, 0.11, -0.02]), d, [])
    assert score(m, x)[0] == pytest.approx((np.sqrt(2) * 0.1 - 0.02) / (1 + np.sqrt(2)))


def test_maturity_purge_and_cross_book_exclusion():
    d = pd.bdate_range("2003-01-02", "2005-02-10")
    t = pd.DataFrame(
        dict(
            book=["rank"] * 252,
            eligible=True,
            primary=True,
            signal=d[:252],
            mature=d[22:274],
        )
    )
    t.loc[251, "signal"] = pd.Timestamp("2005-01-03")
    t.loc[251, "mature"] = pd.Timestamp("2005-02-02")
    t.loc[249, "mature"] = d[d < "2005-01-01"][-5]
    t.loc[250, "book"] = "upper"
    t.loc[248, "eligible"] = False
    t = pd.concat([t, t.iloc[:10]], ignore_index=True)
    train, test, _ = split(t, d, 2005)
    assert train.sum() == 258 and test.sum() == 1 and not (train & test).any()


@pytest.mark.parametrize("lag", [1, 2])
@pytest.mark.parametrize("holding", [1, 2, 4])
def test_orders_exclude_fill_day_and_pay_charges(lag, holding):
    p = path()[0]
    p[: lag + 1, 0] = 0.6
    p[lag + 1, :2] = [0.1, -0.05]
    a, status, end, gross, _ = execute(
        p, [5, 6], [1.0, 1.0], "normal" if lag == 1 else "joint", holding=holding
    )
    assert end == lag + holding and gross == 300 and status == "filled"
    assert a[:, 0].sum() == pytest.approx(22.5)
    assert a[:, 1].sum() == pytest.approx(607.5 * 0.001 * lag)
    assert a[:, 2].sum() == pytest.approx(
        (150 + 142.5 * (holding - 1)) * 0.02 * lag / 252
    )
    assert (a[:lag, 7] == 300).all() and (a[:lag, 4] == 0).all() and a[-1, 4] == 0


def test_entry_cancellation_and_midpoint():
    p = path()[0]
    p[1, 2] = -1
    assert not valid(p[1])
    a, status, *_ = execute(p, [1, 1], [1.0, 1.0], "normal")
    assert status == "canceled" and not a[:, :4].any() and a[0, 10] == 1


@pytest.mark.parametrize("holding", [1, 4])
def test_missing_held_short_and_label(holding):
    p = path()
    p[0, 2, 3] = np.nan
    a, status, end, gross, _ = execute(
        p[0], [5, 6], [1.0, 1.0], "normal", holding=holding
    )
    assert status == "gap" and end == 2 and a[2, 0] == pytest.approx(-45)
    assert label(p, holding=holding)[0] == pytest.approx(
        (a[:, 0].sum() - a[:, 1:3].sum()) / gross
    )


def test_order_size_matches_exhaustive_search():
    rng = np.random.default_rng(34)
    for i in range(120):
        cap = i % 2 == 0
        prices = rng.integers(12, 140, 2)
        betas = rng.uniform(-1.0, 2.0, 2)
        if i % 4 == 0:
            betas[0] = 0.0
        risk = rng.uniform(0.002, 0.035)
        state = State(10000, 100.0, rng.uniform(-95, 95), rng.uniform(-180, 180), 1)
        qty, _ = size(state, prices, betas, risk, cap)
        x, y = np.mgrid[1:43, 1:43] * prices[:, None, None]
        ok = (x + y <= min(500.0, 10 / risk)) & (abs(x - y) <= 0.01 * (x + y))
        if cap:
            ok &= (abs(state.net + x - y) <= 100) & (
                abs(state.beta + x * betas[0] - y * betas[1]) <= 200
            )
        best = np.max(np.where(ok, x + y, 0))
        assert np.dot(qty, prices) == best


def test_slot_and_budget_rejections():
    for state in [State(1e5, 5e4, 0.0, 0.0, 2), State(1e5, 0, 0.0, 0.0, 10)]:
        assert size(state, [30.0, 25.0], [1.0, 1.0], 0.01) == ((0, 0), "capacity")


def test_signal_priority_reserves_slots_at_submission():
    q, d = rows(12)
    daily, ledger = account(q, d, path(12), "selected", "joint")
    assert ledger.eid.iloc[0] == 11 and (ledger.status == "capacity").sum() == 2
    assert (
        daily.slots.max() == 10
        and daily.pending.iloc[1] <= 0.5
        and daily.gross.iloc[0] == 0.0
    )
    reconcile(daily, ledger, q, path(12), "joint")


def test_shared_stock_rejection():
    q, d = rows()
    q.loc[0, "id_a"] = q.id_b[1]
    _, ledger = account(q, d, path(2), "selected", "normal")
    assert list(ledger.status) == ["filled", "shared_name"]


def test_veto_separate_from_scoring():
    q, _ = rows()
    q.loc[0, "stress"] = True
    q.loc[1, "break_flag"] = True
    assert eligible(q, "full").all() and not eligible(q, "selected").any()


def test_tomorrow_does_not_change_submitted_orders():
    q, d = rows()
    p = path(2)
    a, v = account(q, d, p, "selected", "joint")
    p[:, 2:, 2:] *= 1.9
    p[:, 3:, 1] = 0.3
    b, w = account(q, d, p, "selected", "joint")
    pd.testing.assert_frame_equal(
        v[["eid", "qty_long", "qty_short"]], w[["eid", "qty_long", "qty_short"]]
    )
    assert a.nav.iloc[-1] != b.nav.iloc[-1]
    reconcile(b, w, q, p, "joint")
    b.loc[4, "nav"] += 0.02
    with pytest.raises(AssertionError):
        reconcile(b, w, q, p, "joint")


def test_bootstrap_recalculates_exposure_ratio_each_draw():
    x = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 20.0],
        ]
    )
    np.testing.assert_allclose(
        metrics(x)[:, -2], [(4 - 7 * 0.8) / 20, (4 - 7 * 0.4) / 20]
    )


def test_calendar_and_split_integrity():
    t = pd.read_csv(REF / "calendar.csv")
    ref = pd.read_csv(REF / "comparison.csv").set_index("group")
    for name, q in t.groupby("group"):
        assert compounded(q.total) == pytest.approx(ref.loc[name, "selected"])
        assert compounded(q.stress) == pytest.approx(ref.loc[name, "joint"])
    for row in pd.read_csv(REF / "folds.csv").itertuples():
        assert row.mature < row.cutoff < row.first_test


def test_profit_reconciliation():
    for file in ["accounts", "early_accounts"]:
        t = pd.read_csv(REF / (file + ".csv"))
        np.testing.assert_allclose(
            t.profit, t.spread + t.common - t.fees - t.borrow, atol=1.0e-7
        )
        np.testing.assert_allclose(t.profit, 100000 * t.total, atol=1.0e-7)
        assert (t.candidates == t.trades + t.declined + t.canceled).all()


def test_margin_preserves_original_sizing_and_reduces_risk():
    state = State(100000.0, 0, 0, 0, 0)
    args = (state, (25.0, 25.0), (1.5, 0.8), 0.01)
    assert size(*args) == size(*args, reserve=0)
    q0, _ = size(*args)
    q1, _ = size(*args, reserve=0.5)
    assert sum(q0) > sum(q1) > 0
    assert abs(q1[0] * 25 * 1.5 - q1[1] * 25 * 0.8) <= 1000.0


def test_positive_trade_sample_separation():
    ref = pd.read_csv(REF / "early_accounts.csv")
    for row in pd.read_csv(REF / "stress.csv").itertuples():
        if row.case == "normal":
            scenario = "one" if row.holding == 1 else "four"
            match = ref[(ref.group == row.group) & (ref.scenario == scenario)]
            assert row.total == pytest.approx(match.total.item())


def test_interval_families():
    for filename, count in [("intervals", 36), ("early_intervals", 30)]:
        data = pd.read_csv(REF / (filename + ".csv"))
        assert (
            len(data) == count
            and not data.duplicated(["group", "block", "endpoint"]).any()
        )
        assert (data.pass_positive == (data.low > 0)).all()
        assert (data.low <= data.high).all()


def test_due_offsets_cannot_release_budget():
    state = State(100000, 5000, 0, -900, 1)
    args = (state, (20.0, 20.0), (1.45, 0.75), 0.01)
    plain, _ = size(*args, reserve=0.5)
    guarded, _ = size(*args, reserve=0.5, absolute=(0, 900))
    assert np.dot(plain, [29.0, -15.0]) > 1000
    assert 0 < np.dot(guarded, [29.0, -15.0]) <= 1000
    assert np.dot(guarded, [20.0, 20.0]) < np.dot(plain, [20.0, 20.0])


def test_robust_envelope_vs_all_subsets_and_share_counts():
    from itertools import product

    rng = np.random.default_rng(893)
    for _ in range(90):
        prior = rng.uniform([-9, -20], [9, 20], size=(4, 2))
        state = State(10000.0, 1300, *prior.sum(0), 4)
        prices = rng.integers(14, 95, 2)
        beta = rng.uniform(-1.0, 2.0, 2)
        qty, _ = size(
            state, prices, beta, 0.01, reserve=0.5, absolute=abs(prior).sum(0)
        )
        x, y = np.mgrid[1:22, 1:22] * prices[:, None, None]
        possible = (x + y <= 500) & (abs(x - y) <= 0.01 * (x + y))
        for net, b in np.array(list(product([0, 1], repeat=4))) @ prior:
            possible &= (abs(net + x - y) <= 50) & (
                abs(b + x * beta[0] - y * beta[1]) <= 100
            )
        assert np.dot(qty, prices) == np.max(np.where(possible, x + y, 0))


def test_guard_removes_all_observed_drift_with_headroom():
    data = pd.read_csv(REF / "guard.csv")
    guarded = data[data.guard]
    assert len(guarded) == 28 and guarded.subsets_checked.sum() > 4000
    assert guarded.alarm_days.sum() == 0
    assert data[~data.guard].alarm_days.sum() > 0


def test_existing_breach_blocks_new_trade():
    state = State(100000.0, 4000.0, 0.0, 10.0, 2)
    q, reason = size(
        state, (20, 30), (1.0, 1.0), 0.02, reserve=0.5, absolute=(100.0, 3000.0)
    )
    assert q == (0, 0) and reason == "existing_risk"


@pytest.mark.parametrize("phase", ["signal", "review"])
def test_resolve_realized_without_rewriting_decision(tmp_path, phase):
    from example import outcome
    from settle import settle, summary

    db = tmp_path / "test.sqlite"
    record(decision(example(phase)), db)
    assert summary(db).resolved.sum() == 0
    event = outcome(phase)
    result = settle(event, db)
    assert result["status"] == "filled"
    assert summary(db).resolved.sum() == 1
    with pytest.raises(ValueError):
        settle(event, db)
    assert summary(db).resolved.sum() == 1


@pytest.mark.parametrize("damage", ["input_hash", "dates", "marks", "pair"])
def test_mismatched_settlement_refused(tmp_path, damage):
    from example import outcome
    from settle import settle, summary

    db = tmp_path / "test.sqlite"
    record(decision(example("review")), db)
    event = outcome("review")
    event[damage] = event[damage][1:]
    with pytest.raises(ValueError):
        settle(event, db)
    assert summary(db).resolved.sum() == 0


def test_shadow_payoff_excludes_preentry_move_and_handles_gap():
    from settle import unit_return

    marks = [[0.1, -0.1, 20, 30], [0.03, -0.05, 22, 28]]
    assert unit_return(marks)["net"] == pytest.approx(0.04 - 0.001 * 1.99 - 0.01 / 252)
    marks[1][1] = None
    assert unit_return(marks)["status"] == "gap"
    marks[0][3] = 0
    assert unit_return(marks)["net"] == 0
