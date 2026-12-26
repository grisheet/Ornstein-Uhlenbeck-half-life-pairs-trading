"""Anti-look-ahead, selection, resampling, execution and independent numerical checks."""

import json
import numpy as np
import pandas as pd
import pytest
from bands import IN, OUT
from calendar_check import flags, opening_days, session_match
from history import data
from stability import concurrent
from touch import chances, HORIZONS
from trades import labels
from paper_compare import compare, example, settle, write_example


def test_first_approval_requires_an_earlier_day_and_resets():
    frame = pd.DataFrame(
        dict(
            quarter=pd.to_datetime(["2000-01-03"] * 5 + ["2000-04-03"]),
            signal=pd.to_datetime(
                [
                    "2000-01-03",
                    "2000-01-04",
                    "2000-01-05",
                    "2000-01-05",
                    "2000-01-06",
                    "2000-04-07",
                ]
            ),
            chosen=[True, True, True, False, False, False],
            kind=["shock", "ou", "ou", "ou", "ou", "ou"],
            book=["rank", "lower", "rank", "lower", "rank", "rank"],
        )
    )
    baseline = flags(frame, opening_days(frame))
    assert baseline.tolist() == [False, False, False, False, True, False]
    for day in frame.signal.unique():
        prefix = frame[frame.signal <= day]
        assert flags(prefix, opening_days(prefix)).equals(baseline.loc[prefix.index])


def test_elapsed_day_control_and_unmatched_rows():
    d = pd.to_datetime(["2000-01-03", "2000-01-04", "2000-04-03", "2000-04-04", "2000-04-05"])
    t = pd.DataFrame(
        dict(
            quarter=[d[0], d[0], d[2], d[2]],
            signal=d[[0, 1, 3, 4]],
            chosen=[False, False, True, True],
            filled=True,
            net=[-1.0, 0.05, 0.07, -0.1],
        )
    )
    a = session_match(t, d)
    assert a["matched_change"] == pytest.approx(0.02) and a["unmatched"] == 1


def test_compressed_paths_use_event_identifiers_and_row_alignment():
    x, days, paths = data()
    a = x[x.primary & x.book.eq("rank")].reset_index(drop=True)
    assert (a.eid != a.index).any()
    obs = labels(a, paths[a.eid])
    assert np.isfinite(obs[["ret5", "ret10", "ret20"]]).all().all()
    for j in [0, 135, len(a) - 1]:
        singleton = a.iloc[[j]].reset_index(drop=True)
        one = labels(singleton, paths[singleton.eid])
        pd.testing.assert_frame_equal(one, obs.iloc[[j]].reset_index(drop=True))


def test_no_later_training_in_historical_fits():
    fits = pd.read_csv(OUT / "history_training.csv")
    assert len(fits) == 45 and (fits.last_mature < fits.before).all()
    assert (fits.before < fits.year.astype(str) + "-01-01").all()
    assert fits[fits.stage == "profit"]["first"].min() >= "1980-01-01"
    a = pd.read_csv(OUT / "history_scored.csv.gz", parse_dates=["signal", "quarter"])
    assert (
        a.primary.all()
        and not a.eid.duplicated().any()
        and a.signal.max() < pd.Timestamp("2005-01-01")
    )
    assert a.later.equals(flags(a, opening_days(a)))


def test_joint_costs_respect_execution_lag_and_gross_limit():
    ix = pd.bdate_range("2000-01-03", periods=23)
    f = pd.DataFrame(dict(chosen=[True] * 24, signal=ix[0], deadline=10, gap=0.25))
    path = np.ones((len(f), 22, 4))
    path[:, :, :2] = 0
    path[:, :2, 0] = 0.02
    r, count = concurrent(f, ix, path)
    assert r[0] == 0 and r[1] == 0 and count == 20 and r[2] < 0 and r[3] < 0
    assert np.prod(1 + r) < 1
    path[:, 1, 2] = np.nan
    r, count = concurrent(f, ix, path)
    assert count == 0 and np.count_nonzero(r) == 0


def test_calendar_balances_agree_with_trade_ledger():
    d = pd.read_csv(OUT / "calendar_orders.csv")
    y = pd.read_csv(OUT / "calendar_years.csv")
    assert len(y) == 160
    for t in pd.read_csv(OUT / "stability.csv").itertuples():
        block = d[d.window.eq(t.window) & d.group.eq(t.group)]
        years = y[y.window.eq(t.window) & y.group.eq(t.group)]
        assert len(block) == t.trades
        assert block.net_dollars.sum() / 10000 == pytest.approx(t.baseline)
        assert (1 + years.standard).prod() - 1 == pytest.approx(t.baseline)
        assert (1 + years.joint).prod() - 1 == pytest.approx(t.joint)
        assert (1 + years[~years.year.eq(t.best_year)].standard).prod() - 1 == pytest.approx(
            t.without_year
        )


def test_alternative_matches_direct_antithetic_simulation():
    v = np.array([7.0, 3.0, 5.0, 4.0])
    s = np.array([1.0, 2.0, 0.2, 0.9])
    a, b = chances(v, s, seed=42, n=128)
    g = np.random.default_rng(42)
    eps = g.standard_t(5, (20, 64)) * np.sqrt(0.6)
    normal = g.standard_normal((20, 64))
    for i in range(len(v)):
        scale = np.sqrt(1 + (s[i] ** 2 - 1) * 0.5 ** (1 + np.arange(20) / 20))
        for out, noise in [(a, eps * scale[:, None]), (b, normal)]:
            moves = np.cumsum(np.hstack((noise, -noise)), axis=0)
            for j, h in enumerate(HORIZONS):
                assert out[i, j] == (moves[:h].max(axis=0) >= v[i] / 2).mean()


def test_increasing_distance_makes_halving_harder():
    for a in chances(np.arange(1.0, 27.0), np.ones(26), n=512):
        assert (np.diff(a, axis=0) <= 0).all()
        assert (np.diff(a, axis=1) >= 0).all()
        assert ((a >= 0) & (a <= 1)).all()


def test_identical_entries_and_consistent_accuracy():
    a = pd.read_csv(OUT / "touch_accounts.csv")
    assert (a.entry_difference == 0).all()
    b = pd.read_csv(OUT / "touch_forecasts.csv")
    np.testing.assert_allclose(b[["error5", "error10", "error20"]].mean(axis=1), b.error)
    i = pd.read_csv(OUT / "touch_intervals.csv")
    r = b[b.group.eq("rank") & b.window.eq("2005-2024")].set_index("method")
    for c in i.itertuples():
        assert c.point == pytest.approx(r.at[c.baseline, "error"] - r.at["student", "error"])


def test_record_and_score_timing_alternatives(tmp_path):
    root = tmp_path / "example"
    write_example(root)
    with pytest.raises(FileExistsError):
        write_example(root)
    snap = compare(*example(), "2026-11-20")
    snap["retrospective_demo"] = True
    t = settle(snap, pd.read_csv(root / "outcomes.csv"))["observations"][0]
    for k, p in t["timing_check"].items():
        assert p["error10"] == pytest.approx((p["p10"] - t["hit10"]) ** 2)
    assert (
        json.loads((OUT / "demo.json").read_text())["snapshot"]["forecasts"] == snap["forecasts"]
    )
    assert (root / "outcomes.csv").read_bytes() == (IN / "example_quotes.csv").read_bytes()
