from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from forward import example, export, read
from policy import IN, OUT
from sizing import quantity


def test_reserved_quantity():
    px = np.array([10.0, 25.0])
    assert np.array_equal(quantity(99, px, True), [4, 1])
    assert np.array_equal(quantity(49, px, True), [0, 0])
    assert np.array_equal(quantity(49, px, False), [24.5, 24.5])


def test_advance_commitments():
    q = pd.read_csv(IN / "signal_prices.csv").set_index("eid")
    t = pd.read_csv(OUT / "sizing_orders.csv.gz", float_precision="round_trip")
    assert len(t) == 6100 and (t.target <= t.equity * 0.05 + 1e-8).all()
    assert t[t.status.eq("rounding")].net.isna().all()
    whole = t[t["mode"].eq("whole")]
    for key in ("long", "short"):
        qty = whole["qty_" + key]
        p = whole.eid.map(q[key + "_price"])
        assert ((qty >= 0) & (qty == np.floor(qty))).all()
        assert (p * qty <= whole.target / 2 + 1e-10).all()
        assert ((p * (qty + 1) > whole.target / 2 - 1e-10) | whole.status.eq("rounding")).all()
    x = t[t.status.eq("filled")]
    np.testing.assert_allclose(
        x.net, x.balanced + x.tilt - x.variable - x.commission - x.borrow, atol=1e-9
    )
    np.testing.assert_allclose(x.commission, x.extra * 4)


def test_whole_account_identity():
    a = pd.read_csv(OUT / "sizing.csv")
    assert len(a) == 50 and (a.approved == a.trades + a.capacity + a["rounding"]).all()
    np.testing.assert_allclose(a.start + a.net, a.ending, rtol=1e-12)
    np.testing.assert_allclose(
        a.net, a.paired + a.tilt - a.fees - a.borrow - a.commission, atol=1e-8
    )
    for _, q in a.groupby(["capital", "case", "mode", "extra"]):
        s = q.set_index("group")
        assert len(s) == 5
        for k in ["start", "ending", "net", "commission", "trades", "rounding", "approved"]:
            assert s.at["combined", k] == pytest.approx(s.at["upper", k] + s.at["lower", k])
        if s.at["rank", "mode"] == "dollars":
            np.testing.assert_allclose(s["mean_imbalance"], 0.0, atol=1e-12)


@pytest.mark.parametrize("which", ["rank", "cross", "upper", "lower"])
def test_all_quarters(which):
    a = pd.read_csv(OUT.parent / "audit" / "quarter_check.csv")
    q = a[a.group == which]
    pre = "short_" if which in ("upper", "lower") else ""
    daily = pd.read_csv(OUT / (pre + "daily.csv.gz"))
    d = daily[daily.group == which].copy()
    trades = pd.read_csv(OUT / (pre + "trades.csv"))
    t = trades[trades.group == which]
    assert (
        len(q) == 80 and q.sessions.sum() == len(d) and q.entries.sum() == q.exits.sum() == len(t)
    )
    assert (q.open_positions == 0).all() and (q.max_dollar_error < 1e-7).all()
    s = pd.read_csv(OUT / (pre + "summary.csv")).set_index("group")
    assert q.signals.sum() == s.at[which, "signals"]
    groups = d.groupby(pd.to_datetime(d.date).dt.to_period("Q"))
    for ref, (_, frame) in zip(q.itertuples(), groups, strict=True):
        assert ref.first == frame.date.iloc[0] and ref.through == frame.date.iloc[-1]
        assert ref.entries == t.quarter.eq(ref.first).sum()
        assert ref.balance == pytest.approx((1 + frame.standard).prod() * 10000, abs=1e-7)


def test_calendar_sanity():
    panel = example("rank")
    after = panel.dates.to_numpy().copy()
    after[-1] = np.datetime64("2009-01-03")
    with pytest.raises(ValueError, match="Invalid session dates"):
        replace(panel, dates=pd.DatetimeIndex(after))
    with pytest.raises(ValueError, match="Expected one scheduled quarter"):
        replace(panel, dates=panel.dates[:252].append(panel.dates[252:] + pd.Timedelta(weeks=52)))


def test_malformed_header(tmp_path):
    d = tmp_path / "data"
    export(example("cross").prefix(1), d)
    schedule = d / "sessions.csv"
    schedule.write_text(schedule.read_text().replace("date", "date,extra", 1))
    with pytest.raises(ValueError, match="calendar header"):
        read(d)
