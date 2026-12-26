"""Independent, per-signal quote checks. No routing or portfolio aggregation."""

from collections import Counter
from math import isfinite
import numpy as np
import pandas as pd
from scanner import CLOCK, DATES, require
from portfolio import size, State

FEE_BPS = 10.0
SIDES = ("long_bid", "long_ask", "short_bid", "short_ask")
FIELDS = {
    "long",
    "short",
    "time",
    "source",
    "loan",
    *SIDES,
    *(s + "_size" for s in SIDES),
}


def lot(features):
    """Fix a stand-alone quantity at the signal, before any quote arrives."""
    qty, reason = size(
        State(100000.0, 0.0, 0.0, 0.0, 0),
        (features.price_long, features.price_short),
        (features.beta_long, features.beta_short),
        features.risk,
        reserve=0.5,
        absolute=np.zeros(2),
    )
    return dict(long_shares=qty[0], short_shares=qty[1], sizing=reason)


def timestamp(value):
    require(isinstance(value, str), "Expected a timestamp with offset")
    t = pd.Timestamp(value)
    require(t.tzinfo is not None, "Timestamp requires UTC offset")
    return t.tz_convert("UTC")


def checklist(events, day):
    """Which observations can be submitted at this close?"""
    rows = []
    ix = DATES.get_loc(day)
    for e in events:
        elapsed = ix - DATES.get_loc(e["signal"])
        if elapsed < 1 or elapsed > 5:
            continue
        phase = {1: "entry", 2: "exit_one_and_carry", 5: "exit_four"}.get(
            elapsed, "carry"
        )
        rows.append(
            dict(
                signal=e["signal"],
                long=e["long"],
                short=e["short"],
                approved=e["approved"],
                day=str(day.date()),
                purpose=phase,
                long_shares=e["long_shares"],
                short_shares=e["short_shares"],
            )
        )
    return rows


def source(value, mode):
    require(
        isinstance(value, str)
        and value.strip()
        and (mode == "replay" or value.strip().casefold() != "synthetic"),
        "Invalid or synthetic source",
    )


def number(x):
    return type(x) in (float, int) and isfinite(x)


def validate(day, earlier, tape, mode):
    """Only validate same-day observations for already recorded opportunities."""
    require(isinstance(tape, list), "Expected a list of quotes")
    waiting = {(r["long"], r["short"]) for r in checklist(earlier, day)}
    end = CLOCK.at[day, "close"]
    for q in tape:
        require(
            isinstance(q, dict) and set(q) == FIELDS, "Unexpected quote or depth fields"
        )
        key = q["long"], q["short"]
        require(
            all(isinstance(s, str) for s in key) and key in waiting,
            "Duplicate or unexpected pair",
        )
        waiting.remove(key)
        at = timestamp(q["time"])
        require(
            end - pd.Timedelta(minutes=1) <= at <= end,
            "Quote outside the closing minute",
        )
        source(q["source"], mode)
        for side in SIDES:
            depth = q[side + "_size"]
            require(
                number(q[side]) and q[side] > 0 and type(depth) is int and depth >= 0,
                "Invalid price or depth",
            )
        require(
            q["long_bid"] <= q["long_ask"] and q["short_bid"] <= q["short_ask"],
            "Crossed market",
        )
        loan = q["loan"]
        if loan is None:
            continue
        require(
            isinstance(loan, dict)
            and set(loan) == {"time", "status", "shares", "annual_rate", "source"},
            "Unexpected loan fields",
        )
        source(loan["source"], mode)
        require(
            CLOCK.at[day, "open"] <= timestamp(loan["time"]) <= at,
            "Loan evidence outside session or after quote",
        )
        require(
            loan["status"] in ("confirmed", "denied", "unknown")
            and type(loan["shares"]) is int
            and loan["shares"] >= 0,
            "Invalid loan status or quantity",
        )
        rate = loan["annual_rate"]
        require(
            (rate is None and loan["status"] != "confirmed")
            or (number(rate) and rate >= 0),
            "Invalid annual rate",
        )
    return tape


def price(panel, event, holding, book):
    """Value a single fixed lot using the displayed side of each market."""
    require(holding in (1, 4), "Unsupported holding period")
    start = panel.dates.get_loc(event["signal"])
    days = panel.dates[start + 1 : start + holding + 2]
    require(len(days) == holding + 1, "Horizon has not finished")
    pair = (event["long"], event["short"])
    cols = pd.Index(panel.names).get_indexer(pair)
    require(cols.min() >= 0, "Unknown company")
    long, short = event["long_shares"], event["short_shares"]
    if not (long > 0 and short > 0):
        return dict(status="size_rejected")
    quotes = []
    borrow = 0.0
    for j, day in enumerate(days):
        stage = "entry" if j == 0 else "exit" if j == holding else "carry"
        q = book.get((str(day.date()), *pair))
        if q is None:
            return dict(status="missing_" + stage)
        idx = start + j + 1
        px = panel.prices[idx, cols]
        implied = panel.prices[idx - 1, cols] * (1 + panel.returns[idx, cols])
        if not np.isfinite([px, implied]).all() or (np.minimum(px, implied) <= 0).any():
            return dict(status="missing_mark")
        # Do not infer dividend or split cash flows from total returns.
        if (np.abs(px / implied - 1) > 0.0001).any():
            return dict(status="price_basis_review")
        mid = np.array([(q[s + "_bid"] + q[s + "_ask"]) / 2 for s in ("long", "short")])
        if (np.abs(mid / px - 1) > 0.05).any():
            return dict(status="quote_basis_review")
        if j == 0 and (q["long_ask_size"] < long or q["short_bid_size"] < short):
            return dict(status="thin_entry")
        if j == holding and (q["long_bid_size"] < long or q["short_ask_size"] < short):
            return dict(status="thin_exit")
        if j < holding:
            loan = q["loan"]
            if loan is None or loan["status"] == "unknown":
                return dict(status="missing_loan")
            if loan["status"] == "denied":
                return dict(status="loan_denied" if j == 0 else "loan_interrupted")
            if loan["shares"] < short:
                return dict(status="insufficient_loan")
            borrow += (
                short * mid[1] * loan["annual_rate"] * (days[j + 1] - day).days / 360
            )
        quotes.append(q)
    a, b = quotes[0], quotes[-1]
    gross = long * (b["long_bid"] - a["long_ask"]) + short * (
        a["short_bid"] - b["short_ask"]
    )
    opening = long * a["long_ask"] + short * a["short_bid"]
    turnover = opening + long * b["long_bid"] + short * b["short_ask"]
    costs = FEE_BPS * turnover / 1e4
    spread = sum(
        (
            long * (q["long_ask"] - q["long_bid"])
            + short * (q["short_ask"] - q["short_bid"])
        )
        / 2
        for q in (a, b)
    )
    net = gross - borrow - costs
    return dict(
        status="priced",
        opening=opening,
        turnover=turnover,
        midpoint_gross=gross + spread,
        spread=spread,
        gross=gross,
        borrow=borrow,
        fees=costs,
        net=net,
        net_fraction=net / opening,
    )


def summarize(outcomes):
    counts = Counter(
        t.get("quote_test", {}).get("status", "legacy_record") for t in outcomes
    )
    values = [
        t["quote_test"]["net_fraction"]
        for t in outcomes
        if t.get("quote_test", {}).get("status") == "priced"
    ]
    return dict(
        quote_status=dict(counts),
        priced=len(values),
        mean_priced_fraction=sum(values) / len(values) if values else None,
    )
