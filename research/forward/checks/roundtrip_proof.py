from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest

from demo import sample, partial, observation
from scanner import scan, CLOCK
from journal import append, summary
from roundtrip import validate, checklist, price


@pytest.fixture
def example():
    p = sample()
    e = scan(partial(p, 253))["events"][0]
    q = [observation(p, i) for i in range(253, 258)]
    return p, e, q


def book(p, e, q):
    return {
        (str(d.date()), e["long"], e["short"]): r
        for d, r in zip(p.dates[253:], q, strict=True)
    }


def test_whole_share_cashflows_and_weekend_loan(example):
    p, e, q = example
    assert e["long_shares"] == 17 and e["short_shares"] == 16
    r = price(p, e, 4, book(p, e, q))
    assert r["status"] == "priced"
    a, b = p.prices[[253, 257]][:, [0, 400]]
    mid = (b - a) @ np.array([17, -16])
    loan = (p.prices[253:257, 400] @ [1, 1, 1, 3]) * 16 * 0.07 / 360
    assert r["borrow"] == pytest.approx(loan)
    assert r["spread"] == pytest.approx(0.66)
    assert r["midpoint_gross"] == pytest.approx(mid)
    assert r["net"] == pytest.approx(mid - 0.66 - loan - 0.001 * r["turnover"])
    assert r["net_fraction"] == pytest.approx(r["net"] / r["opening"])


def test_prefix_is_independent_of_future(example):
    p, e, q = example
    assert not e["approved"]
    first = price(partial(p, 255), e, 1, book(p, e, q))
    p.prices[-1] = np.nan
    q[4]["loan"] = None
    assert price(p, e, 1, book(p, e, q)) == first
    assert scan(partial(p, 253))["events"] == [e]
    with pytest.raises(ValueError):
        price(partial(p, 257), e, 4, book(p, e, q))


@pytest.mark.parametrize(
    "field,value",
    [
        ("short_bid_size", True),
        ("long_bid_size", -1),
        ("long_bid", float("inf")),
        ("short_ask", 1.0),
        ("time", "2027-01-05T21:00:01Z"),
        ("time", "2027-01-05T20:58:59Z"),
        ("time", "2027-01-05T21:00:00"),
        ("source", ""),
        ("loan.shares", 0.1),
        ("loan.status", "available"),
        ("loan.annual_rate", None),
        ("loan.annual_rate", -1.0),
        ("loan.source", "  "),
        ("loan.time", "2027-01-04T20:00:00Z"),
        ("loan.time", "2027-01-05T21:01:00Z"),
    ],
)
def test_invalid_quote(example, field, value):
    p, e, q = example
    if field.startswith("loan."):
        q[0]["loan"][field.split(".")[1]] = value
    else:
        q[0][field] = value
    with pytest.raises(ValueError):
        validate(p.dates[253], [e], q[:1], "replay")


@pytest.mark.parametrize(
    "idx,field,value,reason",
    [
        (0, "long_ask_size", 16, "thin_entry"),
        (0, "short_bid_size", 0, "thin_entry"),
        (4, "long_bid_size", 0, "thin_exit"),
        (4, "short_ask_size", 15, "thin_exit"),
        (0, "loan", None, "missing_loan"),
        (2, "loan", None, "missing_loan"),
        (1, "loan.status", "unknown", "missing_loan"),
        (0, "loan.status", "denied", "loan_denied"),
        (3, "loan.status", "denied", "loan_interrupted"),
        (0, "loan.shares", 15, "insufficient_loan"),
        (3, "loan.shares", 0, "insufficient_loan"),
        (1, "long_ask", 60.0, "quote_basis_review"),
    ],
)
def test_no_silent_zeroes(example, idx, field, value, reason):
    p, e, q = example
    if field.startswith("loan."):
        q[idx]["loan"][field.split(".")[1]] = value
    else:
        q[idx][field] = value
    assert price(p, e, 4, book(p, e, q)) == dict(status=reason)


@pytest.mark.parametrize(
    "idx,stage", [(0, "entry"), (1, "carry"), (3, "carry"), (4, "exit")]
)
def test_incomplete_record(example, idx, stage):
    p, e, q = example
    q[idx] = None
    assert price(p, e, 4, book(p, e, q)) == dict(status="missing_" + stage)


def test_marks_and_unavailable_size(example):
    p, e, q = example
    evidence = book(p, e, q)
    p.prices[254, 0] /= 2
    assert price(p, e, 4, evidence)["status"] == "price_basis_review"
    p.prices[254, 0] = np.nan
    assert price(p, e, 4, evidence)["status"] == "missing_mark"
    assert price(p, dict(e, long_shares=0), 4, evidence)["status"] == "size_rejected"


def test_clock_and_replay_boundary(example):
    p, e, q = example
    day = p.dates[253]
    for events, quotes, mode in [
        ([], [q[0]], "replay"),
        ([e], [q[0]] * 2, "replay"),
        ([e], [q[0]], "paper"),
    ]:
        with pytest.raises(ValueError):
            validate(day, events, quotes, mode)
    assert checklist([e], day)[0]["purpose"] == "entry"
    assert checklist([e], p.dates[-1])[0]["purpose"] == "exit_four"
    assert checklist([e], pd.Timestamp("2027-01-12")) == []


def test_integration(example):
    p, e, q = example
    with closing(sqlite3.connect(":memory:")) as db:
        for i in range(252, 258):
            day = CLOCK.at[p.dates[i], "close"]
            if i == 253:
                with pytest.raises(ValueError):
                    append(db, partial(p, i + 1), [], "replay", day, tape=[q[0]] * 2)
                assert summary(db)["snapshots"] == 1
            state = append(
                db,
                partial(p, i + 1),
                [],
                "replay",
                day,
                tape=[] if i == 252 else [q[i - 253]],
            )
            assert bool(state["next_observations"]) == (i != 257)
        info = summary(db)
        assert info["full_entry_quotes"] == 1 and info["missing_quotes"] == 0
        assert sum(x["priced"] for x in info["groups"]) == 2
        assert sum(x["priced"] for x in info["groups"] if x["approved"]) == 0
        assert state["settled"][0]["quote_test"] == price(p, e, 4, book(p, e, q))


def test_skipped_session_remains_unpriced(example):
    p, e, q = example
    with closing(sqlite3.connect(":memory:")) as db:
        for i in [252, 253, 254, 256, 257]:
            append(
                db,
                partial(p, i + 1),
                [],
                "replay",
                CLOCK.at[p.dates[i], "close"],
                tape=[] if i == 252 else [q[i - 253]],
            )
        info = summary(db)
        assert info["missing_sessions"] == 1
        assert [g["quote_status"] for g in info["groups"] if g["settled"]] == [
            {"priced": 1},
            {"missing_carry": 1},
        ]
