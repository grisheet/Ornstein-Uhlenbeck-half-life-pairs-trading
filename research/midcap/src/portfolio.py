"""Fixed shares between entry and exit. No cash interest. All account results after explicit costs."""

import numpy as np
import pandas as pd

from signals import CACHE, OUT
from trades import simulate

RULES = [
    "candidate",
    "fixed",
    "timing",
    "filter10",
    "double",
    "late",
    "lower",
    "zero_gap",
    "full_gap",
    "gross",
    "fixed_double",
]


def metrics(series):
    r = np.asarray(series)
    eq = np.r_[1.0, (1.0 + r).cumprod()]
    assert np.isfinite(eq).all() and min(eq) > 0
    vol = r.std(ddof=1) * np.sqrt(252)
    return dict(
        total=eq[-1] - 1,
        cagr=eq[-1] ** (252 / len(r)) - 1,
        ann_sd=vol,
        annual_avg=r.mean() * 252,
        sharpe=(r.mean() * 252 / vol if vol else np.nan),
        drawdown=(eq / np.maximum.accumulate(eq)).min() - 1,
    )


def positions(df, cal, path, rule, omit=None):
    # Signal dates and formation priority determine entry order. Outcome records never control priority.
    fixed = rule in ("fixed", "fixed_double", "filter10")
    take = (
        np.ones(len(df), bool)
        if rule in ("fixed", "fixed_double", "timing")
        else (df.est_ret10 > 0 if rule == "filter10" else df.accept).to_numpy()
    )
    if omit is not None:
        take = take & (~df.eid.isin(omit).to_numpy())
    limits = np.full(len(df), 10) if fixed else df.deadline.to_numpy()
    fee, borrow = {
        "lower": (5.0, 50.0),
        "double": (20.0, 400.0),
        "fixed_double": (20.0, 400.0),
        "gross": (0.0, 0.0),
    }.get(rule, (10.0, 200.0))
    lag = 2 if rule == "late" else 1
    shock = {"zero_gap": 0.0, "full_gap": 1.0}.get(rule, 0.30)
    stats, changes, exposure = simulate(
        path, abs(df.gap.to_numpy()), limits, fee, borrow, lag, shock
    )
    at = cal.get_indexer(df.signal)
    assert (at >= 0).all() and np.all(at + 22 < len(cal))
    end = at + stats.exit_day.to_numpy()
    entry = at + lag
    n = len(cal)
    daypnl = np.zeros(n)
    gross = np.zeros(n)
    nopen = np.zeros(n, dtype=int)
    notional = np.zeros(len(df))
    equity_at = np.zeros(len(df))
    reject = np.zeros(len(df), dtype=bool)
    for j in np.flatnonzero(take & stats.filled.to_numpy()):
        i = entry[j]
        equity = 1.0 + daypnl[: i + 1].sum()
        gross_allowed = min(equity * 0.05, equity - gross[i])
        if nopen[i] >= 20 or gross_allowed < 1e-10:
            reject[j] = True
            continue
        idx = slice(at[j] + 1, at[j] + 23)
        notional[j] = gross_allowed
        equity_at[j] = equity
        daypnl[idx] += changes[j] * gross_allowed
        gross[idx] += exposure[j] * gross_allowed
        nopen[i : end[j]] += 1
        assert gross[i] <= equity + 1e-10
    eq = 1.0 + np.cumsum(daypnl)
    assert eq.min() > 0 and nopen.max() <= 20 and gross[-1] == 0
    r = daypnl / np.r_[1.0, eq[:-1]]
    np.testing.assert_allclose(eq, (1 + r).cumprod(), atol=1e-10)
    ok = notional > 0
    line = df[
        [
            "eid",
            "signal",
            "id_a",
            "id_b",
            "quarter",
            "rank",
            "p5",
            "p10",
            "p20",
            "est_ret10",
            "est_net",
        ]
    ].copy()
    line["long"] = np.where(df.gap < 0, df.id_a, df.id_b)
    line["short"] = np.where(df.gap < 0, df.id_b, df.id_a)
    line["entry"] = cal[entry]
    line["exit"] = cal[end]
    line["days"] = end - entry
    line["deadline"] = limits
    line["notional"] = notional
    line["account_before_order"] = equity_at
    for key in ["gross", "fees", "borrow", "net"]:
        line[key + "_return_on_gross"] = stats[key].to_numpy()
        line[key + "_dollars"] = stats[key].to_numpy() * notional
    line["reason"] = stats.reason.to_numpy()
    line["midpoint"] = stats.midpoint.to_numpy()
    line["rule"] = rule
    ledger = line[ok].copy()
    assert abs(ledger.net_dollars.sum() - (eq[-1] - 1)) < 1e-9
    trades = len(ledger)
    record = dict(
        rule=rule,
        start=cal[0],
        end=cal[-1],
        sessions=len(r),
        signals=len(df),
        approved=int(take.sum()),
        denied_cap=int(reject.sum()),
        unfilled=int((take & ~stats.filled.to_numpy()).sum()),
        trades=trades,
        wins=int((ledger.net_dollars > 0).sum()),
        days_in_market=int((nopen > 0).sum()),
        missing_exit=int((ledger.reason == "gap").sum()),
        midpoint_trades=int(ledger.midpoint.sum()),
        max_open=nopen.max(),
        peak_gross=np.max(gross / eq),
        avg_gross=np.mean(gross / eq),
        net_per_gross=ledger.net_return_on_gross.mean(),
        median_days=ledger.days.median(),
        **metrics(r),
    )
    assert record["trades"] + record["denied_cap"] + record["unfilled"] == record["approved"]
    return r, ledger, record, gross / eq


def read_all():
    p = pd.read_csv(
        OUT / "predictions.csv",
        parse_dates=["signal", "quarter"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    c = pd.read_csv(OUT / "calendar.csv", parse_dates=["date"])
    return p, c, np.load(CACHE / "future.npz")["v"]


def sample(name, p, c, paths):
    q = p[p["sample"] == name].sort_values(["signal", "rank"]).reset_index(drop=True)
    dates = c[c.book == q.book.iloc[0]].date
    if name == "main":
        dates = dates[dates.dt.year >= 2005]
    if name == "early":
        dates = dates[(dates.dt.year >= 1995) & (dates.dt.year < 2005)]
    idx = pd.DatetimeIndex(dates)
    assert idx.is_unique and idx.is_monotonic_increasing
    return q, idx, paths[q.eid.to_numpy()]


def run():
    p, c, paths = read_all()
    logs = []
    daily = []
    tables = []
    years = []
    stress = []
    for name in ["early", "main", "fund", "recent"]:
        q, idx, path = sample(name, p, c, paths)
        d = pd.DataFrame(dict(sample=name, date=idx))
        for rule in RULES:
            v, t, k, g = positions(q, idx, path, rule)
            d[rule] = v
            if rule == "candidate":
                d["exposure"] = g
                if len(t):
                    for label, col in [
                        ("top_trade", "eid"),
                        ("top_pair", None),
                        ("top_year", "year"),
                    ]:
                        key = (
                            t.id_a + "|" + t.id_b
                            if col is None
                            else (t.entry.dt.year if col == "year" else t.eid)
                        )
                        best = t.net_dollars.groupby(key).sum().idxmax()
                        rv, _, summary, _ = positions(
                            q, idx, path, rule, omit=t.loc[key == best, "eid"]
                        )
                        stress.append(
                            dict(sample=name, excluded=label, identifier=best, **summary)
                        )
            tables.append(dict(sample=name, **k))
            logs.append(t.assign(sample=name))
            for yr in sorted(set(idx.year)):
                a = t[t.entry.dt.year == yr]
                years.append(
                    dict(
                        sample=name,
                        rule=rule,
                        year=yr,
                        trades=len(a),
                        wins=(a.net_dollars > 0).sum(),
                        **metrics(v[idx.year == yr]),
                    )
                )
        daily.append(d)
    table = pd.DataFrame(tables)
    table.to_csv(OUT / "performance.csv", index=False)
    pd.DataFrame(years).to_csv(OUT / "years.csv", index=False)
    pd.DataFrame(stress).to_csv(OUT / "influence.csv", index=False)
    alltr = pd.concat(logs, ignore_index=True)
    alltr.to_csv(
        OUT / "all_trades.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    alltr[alltr.rule == "candidate"].to_csv(OUT / "candidate_trades.csv", index=False)
    pd.concat(daily).to_csv(OUT / "daily.csv", index=False)
    print(
        table[table.rule.isin(["candidate", "double", "late", "fixed"])][
            ["sample", "rule", "trades", "total", "cagr", "sharpe", "drawdown"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
