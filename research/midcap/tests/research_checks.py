"""Regression tests and synthetic small accounts independent of reported backtest performance."""

import json

import numpy as np
import pandas as pd
import pytest
from ou import fit_ou_ols
from sklearn.isotonic import isotonic_regression

from forecast import ordered, simul, training
from inference import sums
from panels import CACHE, OUT, rank, trailing_report
from paper import demo, score, write_once
from portfolio import metrics, positions
from signals import events, rolling
from trades import remaining, simulate


def toy(n=1):
    path = np.ones((n, 22, 4))
    path[:, :, :2] = 0
    path[:, :, 2:] = 50
    return path


def sim(path, **kw):
    return simulate(path, np.full(len(path), 0.1), 10, **kw)


def test_rank_uses_cap_not_nominal_quote():
    a = pd.DataFrame(
        dict(id=np.arange(1400), prc=np.arange(1, 1401), shares=np.ones(1400), sh=11, ex=1)
    )
    a.loc[1399, "prc"] = -1400
    a.loc[2, "shares"] = 100000.0
    ids, _ = rank(a)
    assert len(ids) == 400 and ids[0] == 900 and 2 not in ids and 1399 not in ids


def test_exclude_unavailable_report():
    x = pd.read_csv(OUT / "security_map.csv", parse_dates=["asof", "filed"], keep_default_na=False)
    ids, info = trailing_report(x, pd.Timestamp("2023-01-03"), "perm")
    assert str(info["filing"].date()) == "2022-11-21" and 350 < len(ids) <= 401
    with pytest.raises(ValueError):
        trailing_report(x, pd.Timestamp("2017-02-23"), "perm")


@pytest.mark.parametrize("adj", [False, True])
def test_news_tomorrow_cannot_change_events_today(adj):
    q = np.load(CACHE / "recent-202610.npz")
    r = q["returns"]
    p = q["prices"]
    ds = pd.DatetimeIndex(q["dates"])
    day = ds[278]

    def score_today(r, p):
        rows, _, pairs, _ = events(ds, q["names"], r, p, "recent", adjust=adj, cutoff=day)
        return pd.DataFrame(rows), pd.DataFrame(pairs)

    a, b = score_today(r, p)
    assert len(a) > 0
    r[279:] = np.random.default_rng(38).normal(0, 0.2, size=r[279:].shape)
    p[279:] = np.nan
    c, d = score_today(r, p)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)


def test_consistent_ou_implementation():
    x = np.cumsum(np.random.default_rng(4).normal(size=(334, 3)), axis=0)
    m, s, t, z, h = rolling(x)
    for i in range(0, 80, 3):
        ref = fit_ou_ols(x[i : i + 252, 2])
        np.testing.assert_allclose(
            [s[i, 2], t[i, 2]], [ref.sigma_daily, ref.theta_daily], atol=1e-10
        )
        if t[i, 2] > 0:
            np.testing.assert_allclose([m[i, 2], h[i, 2]], [ref.mu, ref.half_life], atol=1e-9)


def test_pooled_probabilities():
    y = np.random.default_rng(434).random((100, 3))
    np.testing.assert_allclose(
        ordered(y), np.array([isotonic_regression(r) for r in y]), atol=1e-13
    )


def test_no_drift_limit():
    z = simul(np.array([4.0]), np.array([1e-9]), n=8192)
    assert z.walk5.iloc[0] <= z.walk10.iloc[0] <= z.walk20.iloc[0]
    assert abs(z.walk10.iloc[0] - z.ou10.iloc[0]) < 0.002


def test_embargo_and_unseen_year():
    cal = pd.bdate_range("2000-01-01", "2024-01-31")
    end = cal[cal < pd.Timestamp("2024-01-01")][-5]
    u = pd.DataFrame(
        dict(
            book=["rank", "rank", "fund", "rank"],
            signal=pd.to_datetime(["2023-01-30"] * 3 + ["2002-01-02"]),
            mature=pd.to_datetime(
                [end - pd.Timedelta(days=1), end, end - pd.Timedelta(days=1), "2002-01-31"]
            ),
        )
    )
    a, cut = training(u, cal, 2024)
    assert list(a.index) == [0] and end == cut


def test_simulated_hit_is_not_a_profit():
    p = toy()
    p[0, 0, 0] = 0.08
    p[0, 1, 0] = -0.04
    assert remaining(p, np.array([0.1]))[0, 0] < 0.5
    g, _, _ = sim(p)
    assert g.reason[0] == "target" and g.exit_day[0] == 2 and g.net[0] < -0.02


@pytest.mark.parametrize("lag", [1, 2])
def test_flat_path_cost(lag):
    g, d, w = sim(toy(), lag=lag)
    assert g.reason[0] == "timeout" and g.exit_day[0] == 10 + lag
    assert np.isclose(d.sum(), -0.002 - 0.01 * 10 / 252)
    assert w.sum() == 10 and w[0, -1] == 0


def test_stop_waits_a_day():
    p = toy()
    p[0, 1, 0] = -0.07
    p[0, 2, 0] = 0.01
    g, _, _ = sim(p)
    assert g.reason[0] == "stop" and g.exit_day[0] == 3
    np.testing.assert_allclose(g.gross, (0.93 * 1.01 - 1) * 0.5)


def test_gap_stress():
    p = toy(2)
    p[0, 4, 0] = np.nan
    p[1, 3, 1] = np.nan
    g, d, _ = sim(p)
    assert list(g.reason) == ["gap", "gap"]
    np.testing.assert_allclose(g.gross, [-0.15, -0.15])
    h, _, _ = sim(p, shock=1.0)
    np.testing.assert_allclose(h.gross, [-0.50, -0.50])


def test_missing_entry_is_never_filled():
    p = toy()
    p[0, 0, 2] = np.nan
    g, d, w = sim(p)
    assert not g.filled[0] and not np.any(d) and not np.any(w)


def test_no_future_execution_in_signal():
    p = toy()
    p[0, 0, 1] = 0.35
    g, _, _ = sim(p, fees=0, borrow=0)
    assert g.gross[0] == 0 and g.reason[0] == "stop"


def test_costs_monotone_on_same_units():
    p = toy(12)
    p[:, :, :2] = np.random.default_rng(343).normal(0, 0.02, (12, 22, 2))
    a, _, _ = sim(p)
    b, _, _ = sim(p, fees=20, borrow=400)
    assert (a.net > b.net).all() and (a.reason == b.reason).all()


def test_voluntary_early_exit_precedes_future_gap():
    p = toy()
    p[0, 0, 0] = 0.10
    p[0, 3, 1] = np.nan
    g, _, _ = sim(p)
    assert g.reason[0] == "target" and g.exit_day[0] == 2


def test_daily_aggregation_and_limit():
    cal = pd.bdate_range("2023-04-03", periods=45)
    n = 25
    u = pd.DataFrame(
        dict(
            eid=np.arange(n),
            signal=cal[0],
            quarter=cal[0],
            rank=np.arange(n),
            gap=0.1,
            id_a="A",
            id_b="B",
            accept=True,
            deadline=10,
            p5=0.2,
            p10=0.4,
            p20=0.5,
            est_ret10=0.01,
            est_net=0.01,
        )
    )
    r, ledger, t, g = positions(u, cal, toy(n), "candidate")
    assert len(ledger) == 20 and t["denied_cap"] == 5 and max(g) < 1.001
    assert np.isclose(ledger.net_dollars.sum(), metrics(r)["total"])


def test_circular_block_draws():
    arr = np.arange(54.0).reshape(-1, 2)
    out = sums(arr, 5, np.random.default_rng(1), n=33)
    ids = np.random.default_rng(1).integers(27, size=(33, 6))
    expected = arr[((ids[:, :, None] + np.arange(5)) % 27).reshape(33, -1)[:, :27]].sum(axis=1)
    np.testing.assert_array_equal(out, expected)


def test_sample_separation():
    f = pd.read_csv(OUT / "fits.csv")
    assert (f.mature < f.before).all() and (f.before <= f.first_test).all()
    assert f.mature.max() < "2025-01-01"


def test_comparison_reconciles():
    s = pd.read_csv(OUT / "factor_results.csv")
    x = pd.read_csv(OUT / "performance.csv")
    baseline = x[(x["sample"] == "main") & (x.rule == "candidate")].total.item()
    adv = s[(s.band == "rank") & (s.method == "raw") & (s.rule == "candidate")].total.item()
    assert abs(baseline - adv) < 1e-12


def test_recorder_refuses_overwrite(tmp_path):
    name = tmp_path / "a.json"
    write_once(name, {"value": 3})
    with pytest.raises(FileExistsError):
        write_once(name, {"value": 4})
    assert json.loads(name.read_text())["value"] == 3


def test_previous_day_paper_replay():
    r = demo()
    x = pd.read_csv(OUT / "extension.csv")
    assert r["orders_enabled"] is False and r["retrospective_demo"] is True
    assert len(r["forecasts"]) == 1
    np.testing.assert_allclose(
        r["forecasts"][0]["p20"], x.loc[x.id_a == "ESNT", "p20"].item(), atol=1e-10
    )


def test_reject_future_members():
    cal = pd.bdate_range("2026-10-01", periods=60)
    bars = pd.DataFrame(
        100.0, columns=range(150), index=pd.bdate_range("2025-09-01", "2026-12-31")
    )
    with pytest.raises(AssertionError):
        score(bars, bars, list(range(150)), cal, cal[1], cal[0], "2026-10-30")
    with pytest.raises(ValueError):
        score(bars, bars, list(range(150)), cal, cal[-2], cal[0], "2026-09-30")
