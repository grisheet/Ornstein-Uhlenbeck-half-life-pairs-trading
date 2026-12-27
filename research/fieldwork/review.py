"""Reconcile stored forecasts, cash checks and collection gaps. No execution state."""

from collections import Counter
from contextlib import closing
from math import fsum, isclose
import sqlite3
import pandas as pd
from base import require
import ledger
from scanner import DATES, CLOCK
from monitor import key, history as scans, prior, configuration
from roundtrip import validate, checklist


def quote_cash(e, result, book):
    """Separate cash-in/cash-out computation of each priced lot, including weekend carry."""
    q = result["quote_test"]
    long, short = e["long_shares"], e["short_shares"]
    start = DATES.get_loc(e["signal"]) + 1
    days = DATES[start : start + result["holding"] + 1]
    require(result["observed"] == str(days[-1].date()), "Incorrect horizon")
    quotes = [book[(str(d.date()), e["long"], e["short"])] for d in days]
    first, last = quotes[0], quotes[-1]
    require(
        min(first["short_bid_size"], last["short_ask_size"]) >= short > 0
        and min(first["long_ask_size"], last["long_bid_size"]) >= long > 0,
        "Insufficient depth",
    )
    borrow = 0
    for prev, day, tick in zip(days[:-1], days[1:], quotes[:-1], strict=True):
        loan = tick["loan"]
        require(
            loan and loan["status"] == "confirmed" and loan["shares"] >= short,
            "Cannot confirm borrow",
        )
        borrow += (
            (day - prev).days
            * loan["annual_rate"]
            * short
            * (tick["short_ask"] + tick["short_bid"])
            / 720
        )
    paid = long * first["long_ask"] + short * last["short_ask"]
    received = short * first["short_bid"] + long * last["long_bid"]
    opening = long * first["long_ask"] + short * first["short_bid"]
    turn = paid + received
    fee = turn / 1000
    net = received - paid - fee - borrow
    midpoint = fsum(
        (
            last["long_bid"] * long / 2,
            last["long_ask"] * long / 2,
            -first["long_bid"] * long / 2,
            -first["long_ask"] * long / 2,
            first["short_bid"] * short / 2,
            first["short_ask"] * short / 2,
            -last["short_bid"] * short / 2,
            -last["short_ask"] * short / 2,
        )
    )
    for name, amount in dict(
        opening=opening,
        turnover=turn,
        fees=fee,
        borrow=borrow,
        gross=received - paid,
        net=net,
        net_fraction=net / opening,
        midpoint_gross=midpoint,
        spread=midpoint - (received - paid),
    ).items():
        require(
            isclose(q[name], amount, abs_tol=1e-8, rel_tol=1e-12),
            "Quote cash mismatch on " + name,
        )
    return (net - fee - borrow) / opening


def reconcile(rows, mode):
    seen = {}
    book = {}
    outcomes = {}
    required = collected = 0
    with (
        closing(sqlite3.connect(":memory:")) as source,
        closing(sqlite3.connect(":memory:")) as dest,
    ):
        ledger.restore(rows, source, dest)
        source_rows, _ = scans(source, mode)
        forecasts = prior(dest, mode, configuration())
    for r, obs in zip(rows, forecasts, strict=True):
        day = obs["day"]
        chain, s = source_rows[day]
        require(
            chain == obs["chain"] and s["received"] == obs["received"],
            "Observer detached",
        )
        earlier = [v[0] for v in seen.values()]
        date = pd.Timestamp(day)
        required += len({(e["long"], e["short"]) for e in checklist(earlier, date)})
        for q in validate(date, earlier, s["tape"], mode):
            book[day, q["long"], q["short"]] = q
            collected += 1
        for e, f, c in zip(
            s["signals"], obs["forecasts"], r["challenger"], strict=True
        ):
            k = key(e)
            require(
                k not in seen
                and k == key(f) == key(c)
                and e["signal"] == day
                and all(e[n] == f[n] for n in ["long", "short", "window", "approved"])
                and e["approved"] == (f["net"]["one"] > 0)
                and f["fit"] == c["fit"] == str(min(2025, date.year)),
                "Inconsistent decision",
            )
            seen[k] = (e, f, c)
        settled = {}
        for result in s["settled"]:
            k = key(result)
            require(k in seen and result["observed"] <= day, "Out-of-order settlement")
            stress = None
            if result["quote_test"]["status"] == "priced":
                stress = quote_cash(seen[k][0], result, book)
            if result["holding"] == 4:
                require(k not in settled, "Repeated outcome")
                settled[k] = (result, stress)
        for actual in obs["outcomes"]:
            k = key(actual)
            require(k in settled and k not in outcomes, "Duplicate or unlinked outcome")
            result, stress = settled.pop(k)
            require(
                all(
                    actual[n] == result[n]
                    for n in ["net", "status", "held", "observed", "holding"]
                )
                and (actual["change"] is not None) == (actual["status"] == "filled"),
                "Settlement disagreement",
            )
            outcomes[k] = (actual, result["quote_test"], stress)
        require(not settled, "Missed outcomes")
    return seen, outcomes, required - collected, forecasts[-1]["missed_scanner_signals"]


def average(x):
    return fsum(x) / len(x) if x else None


def metrics(seen, outcomes, window):
    payoff = []
    change = {k: [] for k in ["scaled", "prior", "zero"]}
    quotes = Counter()
    base = []
    stress = []
    count = positive = 0
    for k, (e, f, c) in seen.items():
        if e["window"] != window:
            continue
        count += 1
        take = c["candidate"] > 0
        positive += take
        if k not in outcomes:
            continue
        o, quote, test = outcomes[k]
        payoff.append(
            (f["net"]["four"] - o["net"]) ** 2 - (c["candidate"] - o["net"]) ** 2
        )
        if o["change"] is not None:
            for name, bucket in change.items():
                bucket.append(
                    (f["movement"][name] - o["change"]) ** 2
                    - (c["movement"] - o["change"]) ** 2
                )
        quotes[quote["status"]] += 1
        if take and test is not None:
            base.append(quote["net_fraction"])
            stress.append(test)
    return dict(
        signals=count,
        pending=count - len(payoff),
        movements=len(change["zero"]),
        improvement=dict(
            net_four=average(payoff), **{k: average(v) for k, v in change.items()}
        ),
        quote_status=dict(quotes),
        positive=positive,
        priced_positive=len(base),
        mean_lot=average(base),
        stressed_mean_lot=average(stress),
    )


def reasons(mode, stopped, missing, missed, a, b):
    checks = [
        (mode == "paper", "replay_only"),
        (not stopped, "manual_stop"),
        (missing == 0, "incomplete_calendar"),
        (missed == 0, "missed_signals"),
        (a["pending"] + b["pending"] == 0, "pending_outcomes"),
        (a["signals"] == a["movements"], "missing_movement"),
        (a["quote_status"].get("priced", 0) == a["signals"], "unpriced_primary_lots"),
        (a["priced_positive"] >= 30, "fewer_than_30_lots"),
        ((a["stressed_mean_lot"] or 0) > 0, "no_positive_stressed_mean"),
        *(
            (v is not None and v > 0, "no_gain_vs_" + k)
            for k, v in a["improvement"].items()
        ),
    ]
    return [name for ok, name in checks if not ok]


def report(db, mode, anchor=None, stopped=False):
    head, rows = ledger.history(db, mode, ledger.version(), anchor)
    require(rows, "Empty journal")
    seen, outcomes, absent, missed = reconcile(rows, mode)
    dates = pd.DatetimeIndex([r["scanner"][0] for r in rows])
    require(len(set(dates.year)) == 1, "Separate years")
    year = dates[0].year
    sessions = DATES[DATES.year == year]
    missing = sessions.difference(dates)
    if mode == "paper":
        require(year == 2027, "Unexpected paper year")
        expired = missing[CLOCK.loc[missing, "close"] <= pd.Timestamp.now(tz="UTC")]
    else:
        expired = missing[missing < dates[-1]]
    a, b = [metrics(seen, outcomes, window) for window in ("standard", "late")]
    failures = reasons(mode, stopped, len(missing), missed, a, b)
    return dict(
        mode=mode,
        receipt=head,
        year=year,
        sessions=len(dates),
        scheduled=len(sessions),
        last_session=str(dates[-1].date()),
        missing_closed_sessions=expired.strftime("%Y-%m-%d").tolist(),
        missed_signals=missed,
        missing_tape_on_recorded_days=absent,
        standard=a,
        late=b,
        blockers=failures,
        decision="hold" if failures else "independent_review_only",
        capital_authorized=False,
    )
