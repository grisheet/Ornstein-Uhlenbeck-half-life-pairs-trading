import numpy as np
import pandas as pd
import pytest
from foundation import DATES, REDUCED, PREDICTORS, check_plan
from estimation import training_mask, predict
from panels import plain_hits
from measurement import expected, losses, by_quarter, replay
from uncertainty import FIELDS, TAIL, values, resample
from study import audit_signal
from fund import matches, series
from forecast import label


def test_protocol_and_variables():
    check_plan()
    assert len(PREDICTORS) == 13 and len(REDUCED) == 10
    assert set(PREDICTORS) - set(REDUCED) == {
        "distance",
        "speed",
        "deviation",
        "jump",
        "direction",
    }
    assert set(REDUCED) - set(PREDICTORS) == {"move1", "move5"}
    assert TAIL == 0.05 / 64


def test_excludes_embargo_and_expired_history():
    clock = pd.bdate_range("2000-01-01", "2024-12-31")
    f = pd.DataFrame(
        dict(
            signal=pd.to_datetime(
                ["2009-12-31", "2010-01-04", "2024-11-21", "2024-11-22"]
            ),
            mature=[clock[2700], clock[2702], clock[-6], clock[-5]],
        )
    )
    rows, cut = training_mask(f, clock, 2025)
    assert cut == clock[-5]
    assert list(rows) == [False, True, True, False]


def test_frozen_fit_no_outcome_in_predictors():
    f = pd.DataFrame(
        {k: [1.0, 2.0, 2.0] for k in PREDICTORS + ["gap", "move1", "move5"]}
    )
    f["signal"] = pd.to_datetime(["1987-06-01", "2025-06-02", "2026-06-04"])
    model = dict(inputs=["risk"], center=[1.0], scale=[1.0], coef=[0.02, 0.002])
    models = {2025: {k: model for k in ("one", "four", "reduced")}}
    a = predict(f.assign(outcome=1), models, "ou")
    b = predict(f.assign(outcome=-1), models, "ou")
    np.testing.assert_array_equal(a.four, b.four)
    assert not a.eligible.iloc[0] and np.isnan(a.one.iloc[0])
    assert a.four.iloc[1] == a.four.iloc[2] == 0.022


def test_ou_excludes_entry_move():
    pre, held, ar = expected(1.0, np.log(2))
    assert pre == pytest.approx(0.5) and held == pytest.approx(0.5 - 1 / 32)
    d = 1 - np.log(2)
    assert ar == pytest.approx(d - d**5)


def example(n=3):
    t = pd.DataFrame(
        dict(
            eligible=True,
            signal=DATES[:n],
            one=0.001,
            four=0.003,
            reduced=-0.001,
            speed=np.log(0.1),
            gap=0.1,
            distance=0.0,
            deviation=np.sqrt(0.2),
        )
    )
    p = np.zeros((n, 7, 4))
    p[:, :, 2:] = 50.0
    p[:, 1, 0] = 0.5
    p[:, 2:6, 1] = -0.01
    p[:, 6, 0] = 2.0
    return t, p


def test_missing_marks_keep_all_net_scores():
    t, p = example()
    p[1, 1, 2] = np.nan
    p[2, 3, 1] = np.nan
    z = losses(t, p)
    assert z.complete.tolist() == [1, 0, 0] and z.net.notna().all()
    assert z.net.iloc[1] == 0 and z.net.iloc[2] < -0.1
    assert z.observed.iloc[0] == pytest.approx(-4 * np.log(0.99))
    assert z.pre_observed.iloc[0] == pytest.approx(np.log(1.5))
    assert z.expected.isna().sum() == 2
    audit_signal(t, p)
    p[:, 6] = np.nan
    pd.testing.assert_frame_equal(z, losses(t, p))


def test_identical_legs_pay_costs_and_borrow():
    _, p = example()
    p[:, :, :2] = 0
    np.testing.assert_allclose(
        label(p, 4), -0.002 - 0.5 * 0.02 * 4 / 252, rtol=0, atol=1e-14
    )


def test_selection_uses_no_later_marks():
    t, p = example(1)
    t = t.assign(
        eid=42,
        id_a=7,
        id_b=8,
        review=t.signal,
        price_long=50.0,
        price_short=50.0,
        beta_long=1.0,
        beta_short=1.0,
        risk=0.01,
    )
    p[:, :, :2] = 0.0
    a, _, u, _ = replay({}, "four", "normal", t, p, DATES[:7])
    p[:, 1:, 2:] = 25.0
    p[:, 5, 0] = 0.30
    b, _, v, _ = replay({}, "four", "normal", t, p, DATES[:7])
    assert a["trades"] == b["trades"] == 1 and a["profit"] < 0 < b["profit"]
    np.testing.assert_array_equal(
        u[["qty_long", "qty_short"]], v[["qty_long", "qty_short"]]
    )
    assert u.fill_date.item() == DATES[1] and u.end.item() == DATES[5]
    _, _, w, _ = replay({}, "four", "joint", t, p, DATES[:7])
    assert w.fill_date.item() == DATES[2] and w.end.item() == DATES[6]


def test_rolling_crossing_direction_cooldown_and_prefix():
    x = np.sin(np.arange(302) * np.pi / 2)
    x[250:] = 0.0
    x[[252, 256, 274]] = [1.7, -1.7, -1.7]
    p = np.full((len(x), 2), 20.0)
    r = np.column_stack((np.expm1(np.diff(x, prepend=0) * 0.01), np.zeros(len(x))))
    edges = [(0, 1, 0.7)]
    expected = [(252, 1, [1, 0]), (274, 1, [0, 1])]
    assert plain_hits(r, p, edges, 296) == expected
    r[275:] = np.nan
    assert plain_hits(r, p, edges, 296) == expected
    p[253, 0] = np.nan
    assert plain_hits(r, p, edges, 296) == expected[:1]


def test_idle_quarters_weighting_and_exposure():
    d = pd.DataFrame(
        dict(
            date=pd.to_datetime(["2005-01-04", "2005-02-01", "2005-07-01"]), v=[1, 3, 6]
        )
    )
    q = by_quarter(d, "date", ["v"], pd.period_range("2005Q1", periods=4, freq="Q"))
    assert q.v.tolist() == [4, 0, 6, 0]
    a = pd.DataFrame(np.ones((2, len(FIELDS))), columns=FIELDS)
    a["one_gross"] = [0, 4]
    a["one"] = [0, 2]
    a["n"] = [1, 3]
    point = values(a.sum().to_numpy()[None, :])[0]
    assert point[0] == 0.5 and point[5] == 0.05
    assert np.isnan(values(a.to_numpy())[0, 5])
    for width in (4, 8):
        simulations = resample(np.tile(a, (40, 1)), width, draws=20)
        assert np.all(simulations[:, 0] == 0.5)
        np.testing.assert_allclose(simulations[:, 5], 2.0)


def test_public_before_quarter_and_two_price_checks():
    rows = []
    for i, date in enumerate(["2024-06-30", "2024-09-30", "2024-12-31"]):
        for j, sym in enumerate(["X", "Y", "Z"]):
            rows.append(
                dict(
                    report=pd.Timestamp(date),
                    filed=pd.Timestamp(["2024-08-01", "2024-11-11", "2025-01-01"][i]),
                    url="local",
                    cusip=f"0000000{j}A",
                    symbol=sym,
                    reference=10.0 if i < 2 else 99.0,
                    weight=1.0,
                )
            )
    close = pd.DataFrame(
        {"X": [9.99, 10.0], "Y": [10.02, 10.0]},
        index=pd.to_datetime(["2024-06-28", "2024-09-30"]),
    )
    ids, coverage, _ = matches(pd.DataFrame(rows), close, pd.Timestamp("2025-01-01"))
    assert list(ids) == ["X"] and coverage["stocks"] == 3
    assert coverage["price_failed"] == 1 and coverage["no_series"] == 1
    assert coverage["report"] == pd.Timestamp("2024-09-30")


def test_split_restoration_preserves_adjusted_returns():
    ticks = [1735830000, 1735916400]
    chart = dict(
        meta=dict(symbol="S", currency="USD", instrumentType="EQUITY"),
        timestamp=ticks,
        indicators=dict(
            adjclose=[dict(adjclose=[10.0, 11.0])], quote=[dict(close=[10.0, 11.0])]
        ),
        events=dict(splits={"x": dict(date=ticks[-1], numerator=2.0, denominator=1.0)}),
    )
    result = series({"chart": {"result": [chart]}}, "S")
    assert list(result["last"]) == [20, 11] and list(result.adj) == [10, 11]
    with pytest.raises(ValueError):
        series({"chart": {"result": [chart]}}, "OTHER")
