"""Verify historical chronology, model separation, risk, inference and earnings accounting."""

import json

import numpy as np
import pandas as pd
import pytest
from bands import IN, OUT
from evidence import effects, random_comparison
from extract_open import resolve
from opening import fill_pnl
from panel import DESCRIPTORS, all_edges, form, shocks
from paper import write_once
from selector import decide, select_training
from trades import simulate

from paper_compare import compare, example, settle


def test_prior_volatility_excludes_shock():
    rng = np.random.default_rng(141)
    r = rng.standard_normal((303, 6)) * 0.02
    raw = shocks(r.cumsum(axis=0), r)
    for j in range(130, len(r), 3):
        ref = r[j - 4 : j + 1].sum(axis=0) / np.sqrt(5) / r[j - 130 : j - 4].std(axis=0, ddof=1)
        np.testing.assert_allclose(ref, raw[j], atol=1e-12)


def demo_panel():
    a, p, n, c, d = example()
    return (
        a.index[1:],
        np.array(n),
        a.pct_change(fill_method=None).iloc[1:].to_numpy("f4"),
        p.iloc[1:].to_numpy("f4"),
    )


def test_training_expansion_respects_degree_and_order():
    ix, n, r, p = demo_panel()
    original, count, _ = all_edges(r, p, n, False)
    both, base, _ = all_edges(r, p, n, True)
    assert count == base == 80 and both[:base] == original and len(both) > base
    assert pd.Series([k for e in both for k in e[:2]]).value_counts().max() <= 4


def test_unseen_returns_cannot_change_today():
    ix, n, r, p = demo_panel()
    cut = ix[-5]

    def earlier():
        rows, _, _ = form(ix, n, r, p, "paper", through=cut)
        return pd.DataFrame(rows)

    before = earlier()
    assert not before.empty
    r[-4:] = np.random.default_rng(31).normal(0, 0.08, r[-4:].shape)
    p[-4:] = np.nan
    pd.testing.assert_frame_equal(before, earlier())


def test_shock_direction_and_prior_period():
    ix, n, r, p = demo_panel()
    a, _, _ = form(ix, n, r, p, "paper", through=ix[-1])
    shots = [z for z in a if z["kind"] == "shock"]
    assert len(shots) > 1
    for v in shots:
        j = ix.get_loc(v["signal"])
        x = np.log1p(r[:, list(n).index(v["id_a"])].astype(float)) - np.log1p(
            r[:, list(n).index(v["id_b"])].astype(float)
        )
        assert v["gap"] == pytest.approx(sum(x[j - 4 : j + 1]))
        assert v["pretrend"] == pytest.approx(sum(x[j - 251 : j - 20]))
        assert 1.5 < abs(v["shock_z"]) < 3.5


def test_cutoff_and_embargo():
    dates = pd.bdate_range("2000-01-01", "2024-12-31")
    first = dates[-5]
    x = pd.DataFrame(
        dict(
            book=["rank"] * 4 + ["small"],
            kind=["ou", "ou", "shock", "ou", "ou"],
            signal=pd.to_datetime(
                ["2020-01-01", "2020-01-01", "2020-01-01", "2009-01-01", "2020-01-01"]
            ),
            mature=[dates[-6], first, dates[-6], dates[-6], dates[-6]],
            filled=True,
        )
    )
    frame, until = select_training(x, dates, 2025)
    assert list(frame.index) == [0] and until == first


def test_expected_value_uses_both_win_rate_and_magnitudes():
    dummy = pd.DataFrame({k: [0.0, 0.0] for k in DESCRIPTORS})
    dummy["risk"] = [0.02, 0.03]
    n = len(DESCRIPTORS)
    model = dict(
        features=DESCRIPTORS,
        frequency=0.51,
        center=[0] * n,
        sd=[1] * n,
        win=[np.log(3), *([0] * n)],
        gain=[0.2, *([0] * n)],
        loss=[1.0, *([0] * n)],
    )
    pred = decide(model, dummy)
    assert (pred.win_prob > 0.7).all() and not pred.chosen.any()
    np.testing.assert_allclose(pred.expected_net, [-0.002, -0.003], atol=1e-12)
    model["gain"][0] = 1
    assert decide(model, dummy).chosen.all()


def test_outcomes_do_not_enter_predictions():
    model = json.loads((OUT / "parameters.json").read_text())["2020"]
    df = pd.read_csv(IN / "events.csv.gz", dtype={"id_a": str, "id_b": str})
    t = df.query("kind=='ou' & book=='rank' & primary").iloc[:5].copy()
    before = decide(model, t)
    t["net"] = 1.0
    t["filled"] = False
    t["id_a"] = "new"
    t["mature"] = "2099-05-01"
    t["est_net"] = 999
    pd.testing.assert_frame_equal(before, decide(model, t))
    assert len(DESCRIPTORS) == len(set(DESCRIPTORS))


def test_matching_draws_preserve_quarters():
    toy = pd.DataFrame(
        dict(
            quarter=[1, 1, 1, 2, 2],
            chosen=[True, False, True, False, True],
            net=[1.0, 1.0, 1.0, -1.0, -1.0],
        )
    )
    v = random_comparison(toy, 234)
    assert v["lo95"] == v["hi95"] == pytest.approx(1 / 3)
    assert v["fraction_at_least_as_good"] == 1.0


def test_difference_is_weighted_by_trades():
    a = effects(np.array([[100, 20, 1.0, -8.0, 0.1, 0.2, 0.03, -0.01, 0.01, -0.02]]), 252)[0]
    np.testing.assert_allclose(a, [0.001, 0.002, 0.15, 0.03, -0.01, 0.01, -0.02, 0.05, -0.1])


def test_open_entry_and_exit_costs():
    w = np.array([50.0, -50.0])
    path = np.array([[1.0, 1.0], [1.05, 1.03]])
    assert fill_pnl(w, path, 1.0, 1.0, 0, 0) == pytest.approx(1)
    assert fill_pnl(w, path, np.array([0.5, 1.0]), 1.0, 0, 0) == pytest.approx(53.5)
    costs = fill_pnl(w, path, 1.0, 1.0, 10, 200)
    assert costs == pytest.approx(1 - 204 * 0.001 - 50 * 0.02 / 252)
    assert fill_pnl(w, path, 1.0, 1.0, 10, 200, 10, True) == pytest.approx(costs - 0.1)


def test_ambiguous_ticker_is_unavailable():
    x = np.random.default_rng(43).normal(0, 0.02, (126, 2))
    pairs = resolve(x, np.column_stack([x, x[:, 0]]))
    assert pairs[0][0] is None and pairs[1][0] == 1
    x[:8, 1] = np.nan
    assert resolve(x, x)[1][0] is None


def test_ledger_independent_and_zero_capital_days():
    audit = pd.read_csv(OUT / "reconciliation.csv")
    assert len(audit) == 90 and audit.max_balance_error.max() < 1.0e-10
    t = pd.read_csv(OUT / "years.csv").query(
        "kind=='ou' & group=='decision' & rule=='new' & year==2019"
    )
    assert t.trades.item() == 0 and t.total.item() == 0.0


def test_economic_and_prediction_samples_agree():
    ev = pd.read_csv(OUT / "scored_events.csv.gz", dtype={"id_a": str, "id_b": str})
    z = ev.query("kind=='ou' & book=='rank' & signal>='2015-01-01'")
    t = pd.read_csv(OUT / "trades_on_10000.csv").query("group=='decision'")
    assert set(z[z.chosen].eid) == set(t.eid)
    np.testing.assert_allclose(t.net_dollars, t.notional * t.net_return_on_gross, atol=1.0e-10)
    assert (t.win_prob > t.breakeven).all()


def test_registered_families():
    primary = pd.read_csv(OUT / "intervals.csv").query("primary")
    assert len(primary) == 24 and primary.groupby(["kind", "measure"]).block.nunique().eq(3).all()
    assert (primary.adjusted_lo <= primary.lo).all() and (primary.adjusted_hi >= primary.hi).all()
    assert len(pd.read_csv(OUT / "past_intervals.csv")) == 18


def test_example_and_immutable_journal(tmp_path):
    snap = compare(*example(), "2026-11-20")
    snap["retrospective_demo"] = True
    assert not snap["orders_enabled"]
    assert len(snap["forecasts"]) == 1
    result = settle(snap, pd.read_csv(IN / "example_quotes.csv"))
    t = result["observations"][0]
    assert (
        t["standard"]["reason"] == "stop" and t["passes_filter"] and not t["comparison"]["passes"]
    )
    assert t["comparison"]["win_error"] == pytest.approx(t["comparison"]["win_probability"] ** 2)
    dest = tmp_path / "review.json"
    write_once(dest, result)
    with pytest.raises(FileExistsError):
        write_once(dest, result)


def test_late_quarter_signals_blocked():
    a, p, n, cal, k = example()
    with pytest.raises(ValueError):
        compare(a, p, n, cal, k, cal[-1])


def test_synthetic_trade_removes_inaccessible_return():
    path = np.ones((1, 22, 4))
    path[:, :, :2] = 0
    path[0, 0, 0] = 0.11
    t, _, _ = simulate(path, np.array([0.1]), 10)
    assert t.gross.item() == pytest.approx(0.0) and t.net.item() < 0.0
    assert t.reason.item() == "target"
