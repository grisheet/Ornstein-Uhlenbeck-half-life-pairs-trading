"""Offline quarter journal for the later-signal diagnostic. No broker or background jobs."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from paper_compare import BASE, compare
from accounts import account, open_data
from bands import OUT
from paper import digest, write_once
from stability import concurrent

GROUPS = ("rank", "lower")


def validate_schedule(dates):
    c = pd.DatetimeIndex(dates)
    if not (
        45 <= len(c) <= 68
        and c.is_unique
        and c.is_monotonic_increasing
        and c.equals(c.normalize())
        and (c.weekday < 5).all()
        and c.to_period("Q").nunique() == 1
        and c.month.nunique() == 3
        and c[0].day <= 7
        and c[-1].day >= 24
    ):
        raise ValueError("Provide the full published quarter calendar of distinct trading dates")
    return c.strftime("%Y-%m-%d").tolist()


def completed(day):
    ny = pd.Timestamp.now(tz="America/New_York")
    today = str(ny.date())
    if day > today or (day == today and ny.hour < 16):
        raise ValueError("Wait for the session to close and use final prices")
    return day == today and day > "2026-12-24"


def freeze(input_dir, day):
    # Each input directory follows the same contract as the single-group recorder.
    data = {}
    names = set()
    meta = {}
    for book in GROUPS:
        root = input_dir / book
        u = pd.read_csv(root / "members.csv", dtype=str, keep_default_na=False)
        members = u.symbol.tolist()
        if len(set(members)) != 400 or len(members) != 400 or names.intersection(members):
            raise ValueError("Expected two disjoint, complete groups of 400 unique security IDs")
        if u.known_date.nunique() != 1 or any(x != x.strip() or not x for x in members):
            raise ValueError("Invalid membership record")
        names.update(members)
        days = pd.read_csv(root / "sessions.csv", parse_dates=["date"]).date
        sessions = validate_schedule(days)
        if book == "rank":
            meta["sessions"] = sessions
        if meta["sessions"] != sessions or day not in sessions[:-22]:
            raise ValueError("Mismatched calendar or outside signal window")

        def panel(key):
            v = pd.read_csv(
                root / (key + ".csv"),
                index_col=0,
                parse_dates=True,
                float_precision="round_trip",
            )
            if set(v.columns) != set(members) or str(v.index[-1].date()) != day:
                raise ValueError("Require a complete price grid ending exactly on the signal day")
            return v

        adj, last = panel("adjusted"), panel("last")
        if not adj.index.equals(last.index) or ((last <= 0) & last.notna()).any().any():
            raise ValueError(
                "Use positive closing prices and explicit blanks for unavailable marks"
            )
        snap = compare(adj, last, members, days, u.known_date.iloc[0], day)
        for order, row in enumerate(snap["forecasts"], 1):
            # The earlier engine emits events in formation order. Only relative priority matters.
            row["priority"] = order
            row["signal_last"] = {
                k: float(last.at[pd.Timestamp(day), k]) for k in [row["a"], row["b"]]
            }
        data[book] = snap
        meta[book] = dict(
            known=snap["membership_known"],
            members=digest(json.dumps(sorted(members)).encode()),
            timing=snap["models_hash"],
            selector=snap["selector_hash"],
        )
    meta["engine"] = engine()
    return meta, data


def engine():
    return {
        p.name: digest(p.read_bytes())
        for p in [
            Path(__file__),
            BASE / "paper_compare.py",
            BASE / "code/panel.py",
            BASE / "code/selector.py",
            BASE / "code/touch.py",
            BASE / "code/accounts.py",
            BASE / "code/stability.py",
            BASE.parent / "src/portfolio.py",
            BASE.parent / "src/trades.py",
            BASE.parent / "src/signals.py",
            BASE.parent / "src/paper.py",
            BASE.parent / "src/forecast.py",
        ]
    }


def advance(day, groups, trigger):
    # Use the state at yesterday's close. No same-day or future approval qualifies.
    eligible = trigger is not None and trigger < day
    if trigger is None and any(row["comparison"]["passes"] for row in groups["rank"]["forecasts"]):
        trigger = day
    return eligible, trigger


def read_prefix(root, policy, count):
    days = policy["sessions"]
    if validate_schedule(pd.to_datetime(days)) != days or not 0 <= count <= len(days) - 22:
        raise ValueError("Inconsistent calendar")
    expected = {d + ".json" for d in days[:count]}
    if {p.name for p in root.glob("*.json")} != expected:
        raise ValueError("Expected every eligible session in sequence, including quiet days")
    previous = trigger = None
    snapshots = []
    for j, day in enumerate(days[:count]):
        raw = (root / (day + ".json")).read_bytes()
        item = json.loads(raw)
        if (
            item["as_of"] != day
            or item["previous"] != previous
            or item["policy"] != policy
            or item["orders_enabled"] is not False
        ):
            raise ValueError("Changed history, membership, calendar or model")
        groups = item["groups"]
        for book in GROUPS:
            snap = groups[book]
            if (
                snap["as_of"] != day
                or snap["orders_enabled"] is not False
                or snap["next_sessions"] != days[j + 1 : j + 23]
                or snap["models_hash"] != policy[book]["timing"]
                or snap["selector_hash"] != policy[book]["selector"]
                or snap["membership_known"] != policy[book]["known"]
                or snap["quarter"] != days[0]
                or snap["coverage"] != 400
            ):
                raise ValueError("Snapshot and study specification differ")
        active, trigger = advance(day, groups, trigger)
        if item["active"] != active or item["first_approval"] != trigger:
            raise ValueError("Signal was not knowable on its recorded day")
        previous = digest(raw)
        snapshots.append(item)
    return snapshots, trigger, previous


def record(input_dir, day, root):
    current = completed(day)
    policy, groups = freeze(input_dir, day)
    ix = policy["sessions"].index(day)
    _, trigger, previous = read_prefix(root, policy, ix)
    active, trigger = advance(day, groups, trigger)
    payload = dict(
        as_of=day,
        orders_enabled=False,
        active=active,
        first_approval=trigger,
        retrospective_demo=not current,
        policy=policy,
        groups=groups,
        previous=previous,
    )
    write_once(root / (day + ".json"), payload)
    print("Saved paired research record", day)


def load_quotes(raw):
    bars = pd.read_csv(
        BytesIO(raw),
        dtype={"symbol": str, "date": str},
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
    if bars.duplicated(["date", "symbol"]).any() or bars[["date", "symbol"]].isna().any().any():
        raise ValueError("Expected unique symbol-date rows")
    for k in ["last", "volume", "adj"]:
        values = bars[k].to_numpy(float)
        if np.isinf(values).any() or (values < 0).any() or (k != "volume" and (values == 0).any()):
            raise ValueError("Use blanks for unavailable quotes and positive prices")
    return bars.set_index(["date", "symbol"])


def path_from_quotes(bars, row, days):
    legs = [row["a"], row["b"]]
    if row["gap"] > 0:
        legs.reverse()
    idx = pd.MultiIndex.from_product([days, legs], names=["date", "symbol"])
    if not idx.isin(bars.index).all():
        raise ValueError("Missing rows. Mark unavailable quotes with explicit blanks")
    match = bars.reindex(idx)
    adj = match.adj.to_numpy(float).reshape(23, 2)
    last = match["last"].to_numpy(float).reshape(23, 2)
    volume = match.volume.to_numpy(float).reshape(23, 2)
    last = np.where(volume > 0, last, np.nan)
    original = [row["signal_last"][k] for k in legs]
    if not np.isfinite(adj[0]).all() or not np.allclose(
        last[0], original, atol=1.0e-6, rtol=1.0e-7
    ):
        raise ValueError("Outcome series does not match the signal close")
    return np.column_stack([adj[1:] / adj[:-1] - 1, last[1:]])


def opportunities(days, items, fetch):
    rec = []
    paths = []
    ix = pd.DatetimeIndex(days)
    seen = {}
    for j, item in enumerate(items):
        day = days[j]
        if day != item["as_of"]:
            raise ValueError("Missing decision date")
        for i, row in enumerate(item["groups"]["lower"]["forecasts"], 1):
            pair = (row["a"], row["b"])
            if (
                pair[0] == pair[1]
                or row["priority"] != i
                or any(j - seen.get(n, -22) < 22 for n in pair)
            ):
                raise ValueError("Invalid priority or repeated instrument in cooldown")
            seen.update({n: j for n in pair})
            rec.append(
                dict(
                    signal=ix[j],
                    quarter=ix[0],
                    gap=row["gap"],
                    id_a=pair[0],
                    id_b=pair[1],
                    rank=i,
                    p5=row["p5"],
                    p10=row["p10"],
                    p20=row["p20"],
                    deadline=row["research_deadline"],
                    eid=len(rec),
                    chosen=item["active"],
                    accept=row["passes_filter"],
                    expected_net=row["comparison"]["net_estimate"],
                    est_ret10=np.nan,
                )
            )
            paths.append(fetch(row, days[j : j + 23]))
    return pd.DataFrame(rec), ix, np.asarray(paths)


def review(f, ix, path):
    if not len(f):
        return dict(
            signals=0,
            joint_trades=0,
            unfilled=0,
            denied=0,
            missing_exit=0,
            approved=0,
            sessions=len(ix),
            trades=[],
            totals={k: 0.0 for k in ["standard", "all", "double", "late", "joint"]},
            daily=[dict(date=str(d.date()), standard=0.0, gross_exposure=0.0) for d in ix],
        )
    out = dict(signals=len(f), approved=int(f.chosen.sum()), sessions=len(ix), totals={})
    for rule in ["new", "all", "double", "late"]:
        r, t, summary, ex = account(f, ix, path, rule)
        out["totals"]["standard" if rule == "new" else rule] = float(summary["total"])
        if rule == "new":
            verify, count = concurrent(f, ix, path, 1, 10, 200)
            np.testing.assert_allclose(r, verify, atol=1.0e-12)
            assert count == len(t)
            out["daily"] = [
                dict(date=str(d.date()), standard=float(change), gross_exposure=float(e))
                for d, change, e in zip(ix, r, ex, strict=True)
            ]
            out.update(
                unfilled=int(summary["unfilled"]),
                denied=int(summary["denied_cap"]),
                missing_exit=int(summary["missing_exit"]),
            )
            out["trades"] = [
                dict(
                    signal=str(a.signal.date()),
                    entry=str(a.entry.date()),
                    exit=str(a.exit.date()),
                    long=a.long,
                    short=a.short,
                    gross_at_entry=10000 * a.notional,
                    net_dollars=10000 * a.net_dollars,
                    reason=a.reason,
                )
                for a in t.itertuples()
            ]
    joint, n = concurrent(f, ix, path)
    out["totals"]["joint"] = float((1 + joint).prod() - 1)
    out["joint_trades"] = n
    return out


def finish(root, quotes, destination):
    files = sorted(root.glob("*.json"))
    if not files:
        raise ValueError("Journal is empty")
    policy = json.loads(files[0].read_bytes())["policy"]
    if policy["engine"] != engine():
        raise ValueError("Use the same engine for recording and review")
    days = policy["sessions"]
    completed(days[-1])
    snaps, trigger, end = read_prefix(root, policy, len(days) - 22)
    raw = quotes.read_bytes()
    bars = load_quotes(raw)
    f, ix, path = opportunities(days, snaps, lambda row, cal: path_from_quotes(bars, row, cal))
    out = review(f, ix, path)
    out.update(
        orders_enabled=False,
        first_approval=trigger,
        journal_hash=end,
        quotes_hash=digest(raw),
        retrospective_demo=any(t["retrospective_demo"] for t in snaps),
        independent_timestamp_verified=False,
    )
    write_once(destination, out)
    print("Quarter review saved", destination)


def demo():
    # Reconstruction from the original historical event records. No present-day fit is used.
    ev, c, marks = open_data()
    e = ev.loc[ev.quarter.eq("2020-04-01") & ev.kind.eq("ou") & ev.book.isin(GROUPS)]
    days = c.loc[c.book.eq("rank") & c.date.between("2020-04-01", "2020-06-30"), "date"]
    cal = validate_schedule(days)
    history = []
    trigger = None
    for day in cal[:-22]:
        groups = {}
        for book in GROUPS:
            calls = e[e.book.eq(book) & e.signal.eq(day)].sort_values("rank")
            rows = [
                dict(
                    a=r.id_a,
                    b=r.id_b,
                    priority=j,
                    source_eid=r.eid,
                    gap=r.gap,
                    p5=r.p5,
                    p10=r.p10,
                    p20=r.p20,
                    research_deadline=r.deadline,
                    passes_filter=r.accept,
                    comparison=dict(passes=r.chosen, net_estimate=r.expected_net),
                )
                for j, r in enumerate(calls.itertuples(), 1)
            ]
            groups[book] = dict(forecasts=rows)
        active, trigger = advance(day, groups, trigger)
        history.append(dict(as_of=day, active=active, groups=groups))
    f, ix, path = opportunities(cal, history, lambda row, _: marks[row["source_eid"]])
    r = review(f, ix, path)
    saved = pd.read_csv(OUT / "calendar_quarters.csv")
    expected = saved.loc[saved.group.eq("lower") & saved.quarter.eq(cal[0])].iloc[0]
    assert len(r["trades"]) == expected.trades and trigger == expected.trigger
    np.testing.assert_allclose(r["totals"]["standard"], expected.total, atol=1.0e-11)
    r.update(
        orders_enabled=False,
        first_approval=trigger,
        retrospective_demo=True,
        independent_timestamp_verified=False,
    )
    return r


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--record", type=Path)
    group.add_argument("--review", action="store_true")
    p.add_argument("--as-of")
    p.add_argument("--journal", type=Path)
    p.add_argument("--quotes", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.demo:
        print(json.dumps(demo(), indent=2, allow_nan=False))
        return
    if not args.journal:
        p.error("Use --journal PATH for a single complete quarter")
    if args.record:
        if not args.as_of:
            p.error("Use --as-of YYYY-MM-DD")
        record(args.record, pd.Timestamp(args.as_of).strftime("%Y-%m-%d"), args.journal)
    else:
        if not args.quotes or not args.out:
            p.error("Use --quotes PATH and --out FILE")
        finish(args.journal, args.quotes, args.out)


if __name__ == "__main__":
    main()
