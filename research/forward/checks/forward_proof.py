import sqlite3
import json
import numpy as np
import pandas as pd
import pytest
from demo import quote, sample, partial
from journal import append, check_clock, check_quotes, summary
from scanner import Panel, scan, outcome, CLOCK, DATES


@pytest.fixture
def db():
    with sqlite3.connect(":memory:") as conn:
        yield conn
    conn.close()


@pytest.fixture
def p():
    return sample()


def record(db, p, n, quotes=None, mode="replay"):
    return append(
        db, partial(p, n), quotes or [], mode, CLOCK.at[p.dates[n - 1], "close"]
    )


def test_calendar_and_holidays():
    assert len(DATES[DATES.year == 2027]) == 251
    assert pd.Timestamp("2027-11-25") not in DATES
    day = pd.Timestamp("2027-11-26")
    close = CLOCK.at[day, "close"]
    assert close == pd.Timestamp("2027-11-26T18:00:00Z")
    check_clock(day, close)
    check_clock(day, pd.Timestamp("2027-11-29T14:29:59Z"))
    for bad in (close - pd.Timedelta(seconds=1), pd.Timestamp("2027-11-29T14:30:00Z")):
        with pytest.raises(ValueError):
            check_clock(day, bad)
    with pytest.raises(ValueError):
        check_clock(pd.Timestamp("2026-12-30"), close)


def test_round_trip(p, tmp_path):
    f = tmp_path / "test.npz"
    p.save(f)
    q = Panel.read(f)
    assert p.prefix(258) == q.prefix(258)
    assert scan(p) == scan(q)
    assert scan(partial(q, 253)) == scan(p)
    p.returns[254:, 0] = 0.5
    assert scan(partial(p, 253)) == scan(q)


@pytest.mark.parametrize(
    "problem", ["dupe", "shift", "rank", "bad_return", "bad_price", "coverage"]
)
def test_reject_bad(p, problem):
    if problem == "dupe":
        p.names[1] = p.names[0]
    elif problem == "shift":
        p.dates = p.dates.delete(251)
    elif problem == "rank":
        p.names = p.names[:-1]
    elif problem == "bad_return":
        p.returns[1, 3] = -1.01
    elif problem == "bad_price":
        p.prices[0, 0] = np.inf
    else:
        p.prices[:252] = np.nan
    with pytest.raises(ValueError):
        scan(p)


def test_offline_log_includes_exclusions_and_outcomes(db, p):
    records = [
        record(db, p, i, [quote(p)] if i == 254 else []) for i in range(253, 259)
    ]
    assert len(records[0]["signals"]) == 1
    assert not records[0]["signals"][0]["approved"]
    assert records[1]["settled"] == []
    assert records[2]["settled"][0]["holding"] == 1
    assert records[5]["settled"][0]["holding"] == 4
    result = summary(db)
    assert result["missing_sessions"] == result["missing_quotes"] == 0
    assert result["entry_quotes_due"] == result["zero_stock_loan"] == 1
    assert sum(g["settled"] for g in result["groups"]) == 2
    json.dumps(result, allow_nan=False)


def test_no_backfilled_forecasts(db, p):
    r = record(db, p, 254)
    assert not r["signals"] and r["missed_signals_in_quarter"] == 1
    assert not record(db, p, 258)["settled"]
    z = summary(db)
    assert z["known_missed_signals"] == 1 and z["missing_sessions"] == 4
    assert z["signals"] == 0


def test_missing_entry_session_and_history_changes(db, p):
    record(db, p, 253)
    with pytest.raises(ValueError, match="Duplicate"):
        record(db, p, 253)
    p.prices[0, 13] += 1
    with pytest.raises(ValueError, match="Previously"):
        record(db, p, 254)
    p.prices[0, 13] -= 1
    r = record(db, p, 255)
    assert r["settled"][0]["holding"] == 1
    z = summary(db)
    assert z["missing_quotes"] == z["missing_sessions"] == 1
    assert z["snapshots"] == 2


def test_segregated_modes(db, p):
    with pytest.raises(ValueError, match="Demo"):
        record(db, p, 253, mode="paper")
    p.names = np.array(["NAME" + str(i) for i in range(800)])
    record(db, p, 253, mode="paper")
    with pytest.raises(ValueError, match="separate"):
        record(db, p, 254, mode="replay")
    assert summary(db)["mode"] == "paper"


@pytest.mark.parametrize(
    "field,value",
    [
        ("short_bid", 1000),
        ("long_ask", float("nan")),
        ("long_bid", True),
        ("annual_rate", -1),
        ("available_shares", 5.5),
        ("source", ""),
        ("time", "2027-01-05T21:01:00Z"),
        ("time", "2027-01-05T20:58:59Z"),
        ("loan_time", "2027-01-05T20:00:00"),
        ("loan_time", "2027-01-04T20:00:00Z"),
        ("short", "Unknown"),
    ],
)
def test_invalid_observations(p, field, value):
    q = quote(p)
    event = {"long": q["long"], "short": q["short"]}
    q[field] = value
    with pytest.raises(ValueError):
        check_quotes(p.dates[253], [event], [q])


def test_atomic_quote_rejection(db, p):
    record(db, p, 253)
    with pytest.raises(ValueError):
        record(db, p, 254, [quote(p), quote(p)])
    assert summary(db)["snapshots"] == 1
    record(db, p, 254, [quote(p)])
    assert summary(db)["snapshots"] == 2


def test_no_future_and_missing_marks(p):
    e = scan(p)["events"][0]
    assert outcome(partial(p, 254), e, 1) is None
    assert outcome(partial(p, 257), e, 4) is None
    p.prices[254, 0] = np.nan
    assert outcome(p, e, 4)["status"] == "gap"
    p.prices[253, 0] = np.nan
    assert outcome(p, e, 1)["status"] == "canceled"


def stocklist(p):
    return pd.DataFrame(
        dict(
            date=str(p.dates[251].date()),
            id=[f"BIG{i}" for i in range(1700)] + p.names.tolist(),
            market_cap=[str(v) for v in range(2500, 0, -1)],
        )
    )


def test_stock_membership_and_dates(p):
    from prepare import members

    stocks = stocklist(p)
    np.testing.assert_array_equal(
        members(stocks.sample(frac=1, random_state=0), p.dates[251]), p.names
    )
    with pytest.raises(ValueError):
        members(stocks, p.dates[252])
    with pytest.raises(ValueError):
        members(stocks.iloc[:-1], p.dates[251])
    stocks.iloc[-1, 1] = stocks.id.iloc[0]
    with pytest.raises(ValueError):
        members(stocks, p.dates[251])


def test_csv_panel_and_missing_marks(p):
    from prepare import prepare

    stocks = stocklist(p)
    dates = p.dates.strftime("%Y-%m-%d")
    bars = pd.MultiIndex.from_product([dates, p.names], names=["date", "id"]).to_frame(
        index=False
    )
    bars["total_return"] = p.returns.reshape(-1).astype(str)
    bars["price"] = p.prices.reshape(-1).astype(str)
    bars.loc[4102, "price"] = ""
    result = prepare(stocks, bars.iloc[::-1], dates[-1])
    assert np.isnan(result.prices.ravel()[4102])
    np.testing.assert_allclose(result.returns, p.returns, atol=1e-15)
    with pytest.raises(ValueError):
        prepare(stocks, bars.iloc[1:], dates[-1])
    with pytest.raises(ValueError):
        prepare(stocks, bars, dates[-2])
    with pytest.raises(ValueError):
        prepare(stocks, pd.concat([bars, bars.iloc[:1]]), dates[-1])
