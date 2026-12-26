"""Checks on aggregate public outputs. No access to private stock paths."""

import json
import numpy as np
import pandas as pd
import pytest
from foundation import ROOT, REF, END, POLICIES, digest
from measurement import legacy_checks
from uncertainty import intervals
from calibration import check_calibration, multiplier, diagnostic, annual


def read(file):
    return pd.read_csv(REF / (file + ".csv"), float_precision="round_trip")


def test_source_checksums():
    check_calibration()
    for name, value in json.loads((REF / "sources.json").read_text()).items():
        if "inputs/" not in name:
            assert digest(ROOT.parent / name) == value


def test_crosscheck_portfolio_grid():
    t = read("accounts")
    assert len(t) == 180 and set(t.policy) == set(POLICIES)
    assert t.groupby(["segment", "start", "group"]).size().eq(10).all()
    assert not t.duplicated(["segment", "start", "group", "policy", "case"]).any()
    assert (t.sessions >= t.active).all() and (t.trades >= t.wins).all()
    assert (t.trades + t.declined + t.canceled == t.candidates).all()
    assert (t.candidates <= t.scored).all()
    np.testing.assert_allclose(t.total * 100000, t.profit, atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        t.spread + t.common - t.fees - t.borrow, t.profit, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        t.turnover * np.where(t.case == "joint", 0.002, 0.001),
        t.fees,
        atol=1e-7,
        rtol=0,
    )
    legacy_checks(t)


def test_annual_reconciliation():
    cols = ["segment", "start", "group", "policy", "case"]
    t = read("accounts").set_index(cols).sort_index()
    years = read("years")
    assert len(years) == 3240
    assert not years.duplicated(cols + ["year"]).any()
    assert years[years.year.lt(1989)].total.eq(0).all()
    compounded = years.assign(value=years.total + 1).groupby(cols).value.prod() - 1
    np.testing.assert_allclose(t.total, compounded.loc[t.index], atol=1e-12, rtol=0)
    peak = years.groupby(cols).total.max().loc[t.index]
    np.testing.assert_allclose(
        (1 + compounded) / (1 + peak) - 1, t.without_best, atol=1e-12, rtol=0
    )


def test_training_order():
    f = read("folds")
    np.testing.assert_array_equal(f.year, np.arange(1985, 2026))
    assert f[f.available].year.min() == 1989
    assert (f.maturity < f.embargo).all() and (f.latest < f.maturity).all()
    assert (f.embargo.str[:4].astype(int) == f.year - 1).all()
    assert (f.earliest.str[:4].astype(int) >= f.year - 15).all()
    assert (f.available == f.n_train.ge(250)).all()


def test_price_denominators_and_disclosure_dates():
    c = read("coverage")
    assert c.filed.lt(c.quarter).all() and c.report.lt(c.filed).all()
    assert c.through.iloc[-1] == END.strftime("%Y-%m-%d") < c.quarter_end.iloc[-1]
    assert c.filing.str.fullmatch(
        r"https://www\.sec\.gov/Archives/edgar/data/1100663/[0-9]{18}/primary_doc\.xml"
    ).all()
    assert (
        c.stocks.sum() == 4836
        and c.matched.sum() == 4032
        and c.trading_days.sum() == 496
    )
    assert (
        c.stocks == c.matched + c.identity_failed + c.no_series + c.price_failed
    ).all()
    assert (c.matched >= c.usable).all()
    r = read("retention")
    assert (r.quarter < r.next_filed).all()
    assert (r.matched + r.price_failed + r.no_series == r.screened).all()
    g = r.groupby("quarter").sum(numeric_only=True)
    np.testing.assert_array_equal(g.matched, c.matched.iloc[:-1])
    np.testing.assert_array_equal(g.screened, (c.stocks - c.identity_failed).iloc[:-1])
    np.testing.assert_array_equal(r.groupby("repeated").matched.sum(), [85, 3420])


def test_forecasts_and_bands():
    s = read("scores")
    a = s[s.band.eq("all")]
    historical = a[a.start.lt(2025)]
    np.testing.assert_array_equal(
        historical[["signals", "scored", "complete"]].sum(), [8004, 7484, 7467]
    )
    assert a[a.start.eq(2025)].signals.sum() == 151
    for formula, delta in [("mse_one", "gain_one"), ("mse_reduced", "gain_reduced")]:
        np.testing.assert_allclose(s[formula] - s.mse_four, s[delta], atol=1e-14)
    np.testing.assert_allclose(s.mse_zero - s.mse_ou, s.gain_ou, atol=1e-14)
    group = ["start", "segment", "group"]
    bands = s[s.band.ne("all")]
    sums = bands.groupby(group)[["scored", "complete"]].sum()
    np.testing.assert_array_equal(
        sums, a.set_index(group).loc[sums.index, ["scored", "complete"]]
    )
    assert (s.complete <= s.scored).all() and (s.scored <= s.signals).all()


def test_primary_intervals_from_aggregate_sums():
    q = read("quarters")
    a = read("accounts")
    i = read("intervals")
    assert len(i) == 32 and i.passed.sum() == 0 and i.invalid.sum() == 0
    assert (i.adverse == i.endpoint.eq("error_zero")).all()
    pd.testing.assert_frame_equal(intervals(q, a), i, rtol=1e-10, atol=1e-12)
    for k in ["bridge", "combined"]:
        f = (
            read("scores")
            .query("start==2005 and group==@k and band=='all' and segment=='standard'")
            .iloc[0]
        )
        for key, field in [
            ("error_one", "gain_one"),
            ("error_reduced", "gain_reduced"),
            ("error_zero", "gain_ou"),
        ]:
            np.testing.assert_allclose(
                i.query("group==@k and endpoint==@key").estimate, f[field], atol=1e-14
            )


def test_multiplier_constraints_and_cutoff():
    assert multiplier([1, 1], [1, -3]) == 0
    assert multiplier([1, 2], [4, 5]) == 1
    assert multiplier([0, 0], [1, 2]) == 0
    assert multiplier([1, 2], [0, 1]) == pytest.approx(0.4)
    t = pd.DataFrame(
        dict(
            book="rank",
            signal=pd.to_datetime(["2024-06-01"] * 250 + ["2024-12-01"]),
            mature=pd.to_datetime(["2024-07-02"] * 250 + ["2024-12-31"]),
            speed=-2.0,
            gap=0.05,
        )
    )
    p = np.zeros((251, 7, 4))
    p[:, :, 2:] = 20
    p[:, 2, 0] = 0.005
    d = pd.bdate_range("1970-01-01", "2024-12-31")
    fit = annual(t, p, d)
    p[-1, 2, 0] = 1.0
    pd.testing.assert_frame_equal(fit, annual(t, p, d))
    assert len(fit) == 1 and fit.complete.item() == 250


def test_calibration_reference():
    s = read("scale")
    assert (
        s.year.min() == 1989 and s.year.max() == 2025 and s.factor.between(0, 1).all()
    )
    i = read("calibration_intervals")
    assert len(i) == 12 and (i.passed == i.versus.eq("raw")).all()
    pd.testing.assert_frame_equal(
        i, diagnostic(read("calibration_blocks")), atol=1e-12, rtol=1e-10
    )
    c = read("calibration")
    assert len(c) == 18
    for k in ["bridge", "combined"]:
        row = c.query("start==2005 and group==@k and segment=='standard'").iloc[0]
        for ref in ["raw", "prior", "zero"]:
            np.testing.assert_allclose(
                i.query("group==@k and versus==@ref").estimate,
                row["mse_" + ref] - row.mse_scaled,
                atol=1e-14,
            )


def test_offline_brief_uses_aggregates_only():
    from briefing import build

    report = build()
    assert "This is not financial advice." in report
    assert "__RESULTS__" not in report and "<script src" not in report
    data = json.loads(
        report.split('<script id="data" type="application/json">')[1].split(
            "</script>"
        )[0]
    )
    assert data == json.loads((REF / "briefing.json").read_text())
    assert len(data["books"]) == 180 and len(data["forecast"]) == 18
    assert (
        "ticker" not in report
        and "cusip" not in report
        and "eid" not in data["books"][0]
    )
    for row in data["books"]:
        assert len(row["years"]) == (2 if row["start"] == 2025 else 20)
        assert np.prod(1 + np.array(row["years"])) - 1 == pytest.approx(
            row["total"], abs=1e-12
        )
