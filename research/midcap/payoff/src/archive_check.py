"""Optional reconciliation of the recorder against every 2005-2024 quarter.

Requires the original quarterly member, return and price caches. Use the delivered
example panels and forward.py instead for the smaller standalone replay.
"""

import json
import numpy as np
import pandas as pd
from accounts import books
from extra import read, join_panels
from forward import Panel, date, simulate, summary
from policy import OUT
from short import additional

PAIRS = {
    "rank": ("rank",),
    "cross": ("rank", "lower"),
    "upper": ("large", "rank"),
    "lower": ("lower", "small"),
}


def panel(group, start):
    sources = [read(k, start.strftime("%Y%m")) for k in PAIRS[group]]
    z = sources[0] if len(sources) == 1 else join_panels(*sources)
    return Panel(
        group,
        z["names"],
        pd.DatetimeIndex(z["dates"]).as_unit("ns"),
        z["returns"],
        z["prices"],
    )


def reconcile(p, signals, orders, daily, initial):
    r = simulate(p)
    q = p.dates[252:]
    assert list(map(date, q)) == list(daily.date)
    assert simulate(p.prefix(len(q) // 2)) == r[: len(q) // 2]
    est = (1 + daily.standard.to_numpy()).cumprod() * 10000
    balances = np.array([x["balance"] for x in r])
    np.testing.assert_allclose(balances, est, atol=1e-7, rtol=0.0)
    events = [(d["date"], e) for d in r for e in d["events"]]
    seen = [(d, e) for d, e in events if e["action"] == "signal"]
    assert len(seen) == len(signals)
    for row, (d, e) in zip(signals.itertuples(), seen, strict=True):
        assert date(row.signal) == d and e["key"] == f"{d}-{row.rank}"
        legs = (row.id_a, row.id_b) if row.gap < 0 else (row.id_b, row.id_a)
        assert legs == (e["long"], e["short"])
        assert bool(row.direct_approval) == e["approved"] and abs(row.score0 - e["score"]) < 1e-9
    fills = {(e["key"], e["action"]): (d, e) for d, e in events if e["action"].endswith("_fill")}
    assert len(fills) == 2 * len(orders)
    for row in orders.itertuples():
        key = f"{row.signal}-{row.rank}"
        enter, x = fills[key, "entry_fill"]
        leave, y = fills[key, "exit_fill"]
        assert (row.entry, row.exit, row.reason) == (enter, leave, y["reason"])
        assert abs(x["size"] - row.size / initial) < 1e-7
        assert abs(y["net"] - row.net / initial) < 1e-7
    s = summary(r)
    assert s["entries"] == s["exits"] == len(orders) and s["open_positions"] == 0
    s.pop("last_record_id")
    s["max_dollar_error"] = abs(balances - est).max()
    return s


def run():
    models = json.loads((OUT / "models.json").read_text())
    source = {b.name: b for b in books() if b.name in PAIRS}
    for b in additional(models, source["rank"].days):
        source[b.name] = b
    checks = []
    for name, b in source.items():
        prefix = "short_" if name in ["upper", "lower"] else ""
        d = pd.read_csv(OUT / (prefix + "daily.csv.gz"), float_precision="round_trip")
        d = d[d.group == name].reset_index(drop=True)
        o = pd.read_csv(OUT / (prefix + "trades.csv"), float_precision="round_trip")
        o = o[o.group == name]
        initial = 1.0
        assert len(b.quarters) == 80
        for start in b.quarters:
            p = panel(name, start)
            assert start == p.dates[252]
            dates = d[d.date.between(date(start), date(p.dates[-1]))]
            trades = o[o.quarter == date(start)]
            f = b.signals[b.signals.quarter == start]
            result = reconcile(p, f, trades, dates, initial)
            checks.append(result)
            initial *= (1 + dates.standard).prod()
            if start.month == 10 and start.year % 5 == 4:
                print(name, start.year, len(checks), flush=True)
        hist = pd.DataFrame(checks)
        h = hist[hist.group == name]
        assert (
            h.entries.sum() == len(o)
            and h.signals.sum() == len(b.signals)
            and h.sessions.sum() == len(d)
        )
        assert abs((h.balance / 10000).prod() - initial) < 1e-10
    assert len(hist) == 320
    print(hist.groupby("group")[["signals", "entries", "sessions", "reviews"]].sum())
    print("Maximum absolute dollar error", hist.max_dollar_error.max())
    hist.to_csv(OUT / "quarter_check.csv", index=False)


if __name__ == "__main__":
    run()
