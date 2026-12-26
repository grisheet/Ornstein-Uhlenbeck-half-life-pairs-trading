"""Daily research ledger using only trailing histories. No broker or network interface."""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
from policy import IN, OUT, review
from formation import form, FEATURES, CONTEXT

GROUPS = {
    "rank": ("501-900",),
    "cross": ("501-900", "901-1300"),
    "upper": ("101-500", "501-900"),
    "lower": ("901-1300", "1301-1700"),
    "recent": ("MDY",),
}
EXAMPLES = {
    "rank": "rank-200810",
    "upper": "upper",
    "recent": "recent-202604",
    "cross": "cross",
    "quiet": "rank-201904",
    "later": "recent-202607",
}


def date(d):
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def engine_id():
    src = Path(__file__).resolve().parent
    return digest(
        b"".join((src / x).read_bytes() for x in ("formation.py", "policy.py", "forward.py"))
    )


@dataclass
class Panel:
    group: str
    names: np.ndarray
    dates: pd.DatetimeIndex
    returns: np.ndarray
    prices: np.ndarray

    def __post_init__(self):
        ensure(self.group in GROUPS, "Unknown group")
        n = len(self.names)
        ensure(
            n == len(set(self.names))
            and all(isinstance(x, str) and x.strip() == x and x for x in self.names),
            "Ambiguous identifiers",
        )
        ensure(
            n == 400 * len(GROUPS[self.group]) if self.group != "recent" else n >= 100,
            "Check group size",
        )
        ensure(
            self.returns.shape == self.prices.shape and self.returns.shape[1] == n,
            "Check quote dimensions",
        )
        ensure(
            253 <= len(self.returns) <= len(self.dates),
            "Supply 252 formation returns and every close so far",
        )
        ensure(
            self.dates.is_unique
            and self.dates.is_monotonic_increasing
            and self.dates.tz is None
            and (self.dates.dayofweek < 5).all()
            and self.dates.normalize().equals(self.dates),
            "Invalid session dates",
        )
        q = self.dates[252:].to_period("Q")
        ensure(
            q.nunique() == 1 and q[0] == self.dates[251].to_period("Q") + 1 and 45 <= len(q) <= 70,
            "Expected one scheduled quarter",
        )
        ensure(
            not np.isinf(self.returns).any() and not np.isinf(self.prices).any(), "Nonfinite input"
        )
        ensure(not (self.returns < -1.0).any(), "Return below -100%")

    def prefix(self, n):
        ensure(1 <= n <= len(self.returns) - 252, "Invalid observed session count")
        return replace(
            self, returns=self.returns[: 252 + n].copy(), prices=self.prices[: 252 + n].copy()
        )

    def metadata(self):
        return dict(
            group=self.group,
            names=self.names.tolist(),
            sessions=list(map(date, self.dates)),
            formation=date(self.dates[251]),
        )

    def events(self):
        end = min(len(self.returns), len(self.dates) - 22)
        upper = set(self.names[:400]) if len(GROUPS[self.group]) == 2 else None
        # No price from any later session is required by form. The calendar is fixed.
        t, _, info = form(
            self.dates[:end],
            self.names,
            self.returns[:end],
            self.prices[:end],
            self.group,
            upper,
            self.dates[end - 1],
        )
        return t, info["core"]


def example(case):
    code = EXAMPLES[case]
    with np.load(IN / ("example_" + code + ".npz")) as z:
        return Panel(
            code.split("-")[0],
            z["names"],
            pd.DatetimeIndex(z["dates"]).as_unit("ns"),
            z["returns"],
            z["prices"],
        )


def export(panel, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    buckets = GROUPS[panel.group]
    q = [buckets[0]] * len(panel.names) if len(buckets) == 1 else np.repeat(buckets, 400)
    pd.DataFrame(
        dict(group=panel.group, symbol=panel.names, bucket=q, known_date=date(panel.dates[251]))
    ).to_csv(folder / "members.csv", index=False)
    pd.DataFrame(dict(date=panel.dates[252:])).to_csv(folder / "sessions.csv", index=False)
    for name, v in [("returns", panel.returns), ("prices", panel.prices)]:
        pd.DataFrame(v.astype(float), index=panel.dates[: len(v)], columns=panel.names).to_csv(
            folder / (name + ".csv"), index_label="date"
        )


def read(folder):
    folder = Path(folder)
    m = pd.read_csv(folder / "members.csv", dtype=str, keep_default_na=False)
    ensure(
        list(m.columns) == ["group", "symbol", "bucket", "known_date"], "Invalid membership header"
    )
    ensure(m.group.nunique() == 1 and m.group.iloc[0] in GROUPS, "Supply exactly one group")
    name = m.group.iloc[0]
    bins = GROUPS[name]
    if len(bins) == 2:
        ensure(list(m.bucket) == list(np.repeat(bins, 400)), "Expected ordered size groups")
    else:
        ensure(m.bucket.eq(bins[0]).all(), "Check membership bucket")

    def grid(file):
        x = pd.read_csv(folder / file, index_col=0, float_precision="round_trip")
        ensure(x.index.name == "date", "Missing date header")
        ensure(list(x.columns) == list(m.symbol), "Mismatched or duplicate quote columns")
        return pd.DatetimeIndex(pd.to_datetime(x.index, format="%Y-%m-%d")), x.to_numpy("f4")

    d, r = grid("returns.csv")
    u, p = grid("prices.csv")
    ensure(d.equals(u), "Unequal return and price calendars")
    schedule = pd.read_csv(folder / "sessions.csv")
    ensure(list(schedule.columns) == ["date"], "Invalid calendar header")
    sessions = pd.DatetimeIndex(pd.to_datetime(schedule.date, format="%Y-%m-%d"))
    ensure(len(d) > 252 and d[252:].equals(sessions[: len(d) - 252]), "Skipped or extra close")
    ensure(m.known_date.eq(date(d[251])).all(), "Membership must be fixed at the prior close")
    return Panel(name, m.symbol.to_numpy(dtype=str), d[:252].append(sessions), r, p)


def predict(row, model, path):
    x = pd.DataFrame([{key: row[key] for key in [*FEATURES, *CONTEXT, "gap", "innovation"]}])
    marks = np.array(path, dtype=float)[None, :, :] if len(path) else None
    v = review(model[str(len(path))], x, marks)[0]
    ensure(np.isfinite(v), "Unavailable conditional forecast")
    return float(v)


def observed(p, i, j):
    r = p.returns[i, j]
    price = p.prices[i, j]
    return bool(np.isfinite(r) and r > -1 and np.isfinite(price) and price != 0)


def path_hash(h, ret, px):
    a = np.array([ret, px], dtype="<f4")
    a[np.isnan(a)] = np.nan
    h.update(a.tobytes())


def simulate(panel):
    year = panel.dates[252].year
    vintage = min(year, 2026)
    ensure(vintage >= 1985, "Forecast model unavailable for year")
    model = json.loads((OUT / "models.json").read_text())[str(vintage)]
    rules = "four_sessions" if panel.group in ("upper", "lower") else "reviews"
    info = panel.metadata()
    info.update(model_year=vintage, model=digest(canonical(model)), engine=engine_id(), rule=rules)
    identity = digest(canonical(info))
    h = hashlib.sha256(canonical(info))
    for rr, px in zip(panel.returns[:252], panel.prices[:252], strict=True):
        path_hash(h, rr, px)
    universe = {s: i for i, s in enumerate(panel.names)}
    signals, n_pairs = panel.events()
    by_date = {}
    for s in signals:
        by_date.setdefault(s["signal"], []).append(s)
    records = []
    prev = "0" * 64
    live = []
    queue = []
    equity = 10000.0
    for i in range(252, len(panel.returns)):
        today = panel.dates[i]
        r = panel.returns[i].astype(float)
        px = panel.prices[i].astype(float)
        path_hash(h, r, px)
        events = []
        retained = []
        for pos in live:
            age = i - pos["start"]
            a, b = pos["legs"]
            ok_l, ok_s = observed(panel, i, a), observed(panel, i, b)
            old_l, old_s = pos["long"], pos["short"]
            pos["long"] *= 1 + (r[a] if ok_l else -0.30)
            pos["short"] *= 1 + (r[b] if ok_s else 0.30)
            carry = old_s * 0.02 / 252
            equity += pos["long"] - old_l + old_s - pos["short"] - carry
            pos["cost"] += carry
            exit_now = "gap" if not (ok_l and ok_s) else pos.get("pending")
            if exit_now:
                fee = 0.001 * (pos["long"] + pos["short"])
                equity -= fee
                pnl = pos["long"] - pos["short"] - pos["cost"] - fee
                events.append(
                    dict(action="exit_fill", key=pos["key"], reason=exit_now, net=round(pnl, 8))
                )
                continue
            pos["path"].append([r[a], r[b], px[a], px[b]])
            retained.append(pos)
        live = retained
        for pos in queue:
            a, b = pos["legs"]
            if not (observed(panel, i, a) and observed(panel, i, b)):
                events.append(dict(action="unfilled", key=pos["key"], reason="missing"))
                continue
            size = min(0.05 * equity, equity - sum(x["long"] + x["short"] for x in live))
            if size < 1.0e-6 or len(live) >= 20:
                events.append(dict(action="unfilled", key=pos["key"], reason="capacity"))
                continue
            pos.update(
                long=size / 2, short=size / 2, cost=size * 0.001, path=[[r[a], r[b], px[a], px[b]]]
            )
            equity -= size * 0.001
            live.append(pos)
            events.append(dict(action="entry_fill", key=pos["key"], size=round(size, 8)))
        queue = []
        for pos in live:
            row = pos["signal"]
            path = pos["path"]
            age = len(path)
            assert age == i - pos["start"]
            reason = None
            if rules == "four_sessions":
                if age == 4:
                    reason = "timeout"
            else:
                lr = np.log1p(np.asarray(path)[:, :2])
                progress = (lr[:, 0] - lr[:, 1]).sum() / abs(row["gap"])
                if progress >= 0.5:
                    reason = "target"
                elif progress <= -0.5:
                    reason = "stop"
                elif age == 20:
                    reason = "timeout"
                elif age in (5, 10):
                    score = predict(row, model, path)
                    events.append(
                        dict(
                            action="review",
                            key=pos["key"],
                            age=age,
                            score=round(score, 12),
                            hold=score > 0,
                        )
                    )
                    if score <= 0:
                        reason = "timeout"
            if reason:
                pos["pending"] = reason
                events.append(
                    dict(action="exit_next_close", key=pos["key"], age=age, reason=reason)
                )
        for row in by_date.get(today, []):
            score = predict(row, model, [])
            key = date(today) + "-" + str(row["rank"])
            a, b = row["id_a"], row["id_b"]
            if row["gap"] > 0:
                a, b = b, a
            events.append(
                dict(
                    action="signal",
                    key=key,
                    long=str(a),
                    short=str(b),
                    approved=score > 0,
                    score=round(score, 12),
                    gap=round(float(row["gap"]), 12),
                )
            )
            if score > 0:
                queue.append(dict(key=key, signal=row, legs=(universe[a], universe[b]), start=i))
        record = dict(
            date=date(today),
            group=panel.group,
            rule=rules,
            quarter=date(panel.dates[252]),
            eligible_close=i < len(panel.dates) - 22,
            vintage=vintage,
            model=info["model"],
            version=identity,
            history=h.hexdigest(),
            previous=prev,
            events=events,
            pairs=n_pairs,
            balance=round(float(equity), 8),
            queued=len(queue),
            positions=len(live),
            gross=round(float(sum(x["long"] + x["short"] for x in live)), 8),
        )
        records.append(record)
        prev = digest(canonical(record))
    if len(panel.dates) == len(panel.returns):
        ensure(not live and not queue, "Quarter ended with outstanding positions")
    return records


def confirm(records, journal):
    folder = Path(journal)
    files = sorted(folder.glob("*.json"))
    expected = [r["date"] + ".json" for r in records]
    ensure(
        [f.name for f in files] == expected,
        "Journal is incomplete, has extra dates or dates are out of sequence",
    )
    for path, record in zip(files, records, strict=True):
        ensure(
            path.read_bytes() == canonical(record),
            "Previous decisions, source quotes, code or model changed on " + record["date"],
        )


def record_one(panel, as_of, journal):
    folder = Path(journal)
    today = date(panel.dates[len(panel.returns) - 1])
    ensure(today == as_of, "The last supplied mark must be the specified date")
    series = simulate(panel)
    folder.mkdir(parents=True, exist_ok=True)
    confirm(series[:-1], folder)
    target = folder / (today + ".json")
    data = canonical(series[-1])
    with target.open("xb") as f:
        f.write(data)
    return dict(record=str(target), sha256=digest(data), summary=series[-1])


def summary(records):
    def count(action):
        return sum(e["action"] == action for r in records for e in r["events"])

    return dict(
        first=records[0]["date"],
        through=records[-1]["date"],
        sessions=len(records),
        group=records[-1]["group"],
        signals=count("signal"),
        entries=count("entry_fill"),
        reviews=count("review"),
        exits=count("exit_fill"),
        balance=records[-1]["balance"],
        open_positions=records[-1]["positions"],
        last_record_id=digest(canonical(records[-1])),
    )


def validate_examples():
    from accounts import books
    from short import additional
    from engine import Fills

    sources = {b.name: b for b in books()}
    models = json.loads((OUT / "models.json").read_text())
    for b in additional(models, sources["rank"].days):
        sources[b.name] = b
    checks = []
    for key in EXAMPLES:
        p = example(key)
        name = p.group
        b = sources[name]
        active = (b.signals.quarter == p.dates[252]).to_numpy()
        t = b.signals.loc[active].reset_index(drop=True)
        if name == "upper":
            t = t.assign(deadline=4)
        q = p.dates[252:]
        from engine import Book

        single = Book(
            name, q, t, b.paths[active], pd.Series([pd.NaT], index=q[:1]), timed=name == "upper"
        )
        result = Fills(single).schedule()
        r = simulate(p)
        prior = np.array([a["balance"] for a in r])
        expected = (1 + result.daily).cumprod() * 10000
        np.testing.assert_allclose(prior, expected, atol=1e-7, rtol=0.0)
        events = [e for day in r for e in day["events"] if e["action"] == "signal"]
        assert len(t) == len(events) and all(
            bool(row.direct_approval) == e["approved"] and abs(row.score0 - e["score"]) < 1e-9
            for row, e in zip(t.itertuples(), events, strict=True)
        )
        for cut in [1, len(r) // 2, len(r) - 22]:
            assert simulate(p.prefix(cut)) == r[:cut]
        info = summary(r)
        assert result.stats["trades"] == info["entries"] == info["exits"]
        checks.append(dict(example=key, **info, max_difference=abs(prior - expected).max()))
    return pd.DataFrame(checks)


if __name__ == "__main__":
    check = validate_examples()
    print(
        check[["example", "signals", "entries", "balance", "max_difference"]].to_string(
            index=False
        )
    )
    # A digest includes source bytes and is intended for each installation only.
    check.drop(columns="last_record_id").to_csv(OUT / "paper_check.csv", index=False)
