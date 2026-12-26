from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from engine import Book, Fills, OPTIONS
from audit import ledger
from evaluate import break_even, controls, randomized, inference
from diagnose import hac, season
from study import IN, OUT, load, scenario, reconcile


def sample(n=1):
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    tr = pd.Series([days[1]], index=days[:1])
    signals = pd.DataFrame(
        dict(
            eid=np.arange(n),
            signal=days[2],
            quarter=days[0],
            mature=days[24],
            gap=-0.1,
            deadline=5,
            rank=np.arange(n) + 1,
            id_a="A",
            id_b="B",
        )
    )
    marks = np.zeros((n, 22, 4))
    marks[:, :, 2:] = 10.0
    return Book("test", days, signals, marks, tr)


@pytest.fixture(scope="module")
def books():
    return load()


def test_first_approval_and_absence():
    b = sample()
    assert b.active.item()
    for date in (b.days[2], b.days[3], pd.NaT):
        assert not replace(b, triggers=pd.Series([date], index=b.quarters)).active.item()


def test_quarter_resets(books):
    b = books["band2"]
    empty = b.triggers.index[b.triggers.isna()]
    assert len(empty) > 0 and not b.active[b.signals.quarter.isin(empty)].any()


def test_no_future_views(books):
    b = books["reference"]
    fake = replace(b, paths=np.full_like(b.paths, np.nan))
    assert np.array_equal(fake.active, b.active)
    assert Fills(fake).schedule().stats["trades"] == 0


def test_no_short_followup():
    b = sample()
    with pytest.raises(AssertionError):
        replace(b, signals=b.signals.assign(mature=b.days[23]))


def test_flat_carry_and_fee():
    a = Fills(sample()).schedule()
    assert a.orders().iloc[0].days == 5
    assert a.stats["fees"] == pytest.approx(0.05 * 0.002)
    assert a.stats["borrow"] == pytest.approx(0.025 * 0.02 * 5 / 252)
    assert a.stats["total"] == pytest.approx(-0.05 * 0.002 - 0.025 * 0.02 * 5 / 252)


@pytest.mark.parametrize("entry,exit", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_no_return_on_entry_day(entry, exit):
    b = sample()
    b.paths[0, entry - 1, 0] = 0.1
    b.paths[0, entry, 1] = 0.04
    m = Fills(b, entry, exit)
    a = m.schedule(0, 0)
    assert m.reason.item() == "target" and m.end.item() == entry + exit
    assert a.stats["total"] == pytest.approx(-0.001)


@pytest.mark.parametrize("leg,reason", [(0, "target"), (1, "stop")])
def test_cancel_without_seeing_fill(leg, reason):
    b = sample()
    b.paths[0, 0, leg] = 0.08
    for value in (0.0, 0.07, -0.5, np.nan):
        b.paths[0, 1, 0] = value
        assert Fills(b, 2, 2).schedule(cancel=True).stats["cancel_" + reason] == 1
    with pytest.raises(AssertionError):
        Fills(b).schedule(cancel=True)


def test_later_target_cannot_cancel():
    b = sample()
    b.paths[0, 1, 0] = 0.06
    assert Fills(b, 2).schedule(cancel=True).stats["trades"] == 1


@pytest.mark.parametrize("leg", [0, 1])
def test_missing_mark(leg):
    b = sample()
    b.paths[0, 2, leg] = np.nan
    a = Fills(b).schedule(0, 0)
    assert a.stats["missing_exit"] == 1 and a.stats["total"] == pytest.approx(-0.0075)
    for stress in (0.0, 0.3, 1.0):
        assert ledger(b, OPTIONS["gross"], shock=stress)[0][-1] == pytest.approx(
            1 - 0.025 * stress
        )


def test_missing_entry_and_midpoint():
    b = sample(2)
    b.paths[0, 0, 2] = 0
    b.paths[1, 2, 3] = -10.0
    a = Fills(b).schedule()
    assert (a.stats["missing_entry"], a.stats["midpoint"], a.stats["trades"]) == (1, 1, 1)


def test_capacity():
    a = Fills(sample(28)).schedule(0, 0)
    assert a.stats["trades"] == 20 and a.stats["capacity_skip"] == 8
    assert a.stats["peak_exposure"] == pytest.approx(1.0)


def test_resizing_and_tally(books):
    b = books["reference"]
    s = scenario(b)
    d = controls(b, s)
    assert d["multiplier"] * d["all_exposure"] == pytest.approx(d["mean_exposure"])
    assert d["matched_exposure"] == pytest.approx(
        np.prod(1 + s["all"].daily * d["multiplier"]) - 1
    )
    assert reconcile(b, s["standard"]) == 353


def test_break_even():
    b = sample()
    assert break_even(Fills(b))[2] == "loss_at_zero"
    b.paths[0, 1, 0] = 0.03
    fill = Fills(b)
    zero, fee, code = break_even(fill)
    assert code == "solved" and fee > 0 and zero > 0
    assert abs(fill.schedule(fee, fast=True)) < 1e-9


def test_shuffles(books):
    b = books["band1"]
    a = Fills(b).schedule()
    v = randomized(b, a, 21, 50)
    assert v == randomized(b, a, 21, 50)
    variants = list(season(b, 25, 50))
    assert variants[0]["matches"] >= 1
    for u in variants:
        assert u["observed"] == pytest.approx(v["observed"])


def test_sandwich_against_dense():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(100, 3))
    y = rng.normal(size=100)
    beta, cov, _ = hac(y, x, 7)
    design = np.column_stack([np.ones(100), x])
    inv = np.linalg.pinv(design)
    expected = inv @ y
    np.testing.assert_allclose(expected, beta)
    weights = np.maximum(0, 1 - abs(np.subtract.outer(np.arange(100), np.arange(100))) / 8)
    scaled = inv * (y - design @ expected)
    np.testing.assert_allclose(cov, scaled @ weights @ scaled.T * 100 / 96)


def test_paired_constant_control():
    d = pd.DataFrame(index=pd.date_range("2005-01-01", periods=80, freq="QS"))
    d["standard_x"] = 0.25
    d["all_x"] = 1.0
    d["standard_r"] = 0.0001
    d["all_r"] = 0.0004
    d["joint_r"] = d["cancel_joint_r"] = 0.0
    d["sessions"] = 1
    test = inference(d, 120)
    for col in ("annual", "adjusted_low", "adjusted_high"):
        np.testing.assert_allclose(test.loc[test.measure != "net", col], 0.0, atol=1e-14)


def test_issuer_filings_and_dates():
    h = pd.read_csv(IN / "ijr.csv")
    assert h.url.nunique() == 29 and (h.filed > h["asof"]).all()
    c = pd.read_csv(IN / "coverage.csv").dropna(subset=["published"])
    assert len(c) == 27 and (c.published <= c.formation).all() and (c.formation < c.start).all()
    for r in c.itertuples():
        assert r.published == h.loc[h.filed < r.start, "filed"].max()
        assert r.members + r.removed_overlap == r.identified and r.identified <= r.reported


def test_account_dollars():
    a = pd.read_csv(OUT / "attribution.csv")
    vals = pd.read_csv(OUT / "combined_totals.csv").query("method=='original'").set_index("case")
    np.testing.assert_allclose(a.through_signal + a.wait - a.fees - a.borrow, a.net, atol=1e-8)
    np.testing.assert_allclose(
        a.groupby("case").net.sum(), vals.total.sort_index() * 10000, atol=1e-8
    )
