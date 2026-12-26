"""Descriptive checks specified in CHECKS.md. All observed trades stay fixed."""

import numpy as np
import pandas as pd
from accounts import books
from policy import IN, OUT


def opening(trades, paths):
    mapping = pd.read_csv(IN / "links.csv.gz", dtype={"id": str}, keep_default_na=False)
    matched = mapping[mapping.ticker != ""]
    assert (
        (matched.observations >= 120)
        & (matched.agreement.astype(float) >= 0.98)
        & (matched["corr"].astype(float) >= 0.999)
    ).all()
    names = mapping.set_index(["book", "quarter", "id"]).ticker.to_dict()
    a = pd.concat(
        [
            pd.read_csv(IN / name, float_precision="round_trip")
            for name in ["opens.csv.gz", "extra_opens.csv"]
        ]
    )
    common = a[a.duplicated(["ticker", "date"], keep=False)]
    assert common.groupby(["ticker", "date"]).ratio.nunique().max() <= 1
    prints = {(x.ticker, x.date): (x.ratio, x.ret) for x in a.itertuples()}
    logs = []
    for t in trades[
        trades.group.isin(["rank", "fund", "recent"]) & trades.signal.ge("2015-01-01")
    ].itertuples():
        symbols = [names[t.group, t.quarter, i] for i in [t.long, t.short]]
        result = dict(
            group=t.group,
            eid=t.eid,
            signal=t.signal,
            long_symbol=symbols[0],
            short_symbol=symbols[1],
            close=t.net,
            status="unmapped",
        )
        logs.append(result)
        if not all(symbols):
            continue
        if t.reason == "gap":
            result["status"] = "missing"
            continue
        p = paths[t.eid, : t.days + 1, :2]
        rows = [prints.get((s, d), (np.nan, np.nan)) for d in [t.entry, t.exit] for s in symbols]
        v = np.array(rows).reshape(2, 2, 2)
        if (
            not np.isfinite(v).all()
            or (v[:, :, 0] <= 0).any()
            or (abs(v[:, :, 1] - p[[0, -1]]) > 0.001).any()
        ):
            result["status"] = "inconsistent"
            continue
        change = np.vstack([np.ones(2), (1 + p[1:]).cumprod(axis=0)])

        def simulate(entry, exit, fee):
            units = t.size * 0.5 / entry
            out = units * change[-1] * exit
            gain = out[0] - out[1]
            carry = units[1] * change[:-1, 1].sum() * 0.02 / 252
            return gain - carry - fee * (t.size + out.sum())

        one = np.ones(2)
        np.testing.assert_allclose(simulate(one, one, 0.001), t.net, atol=1e-9)
        x, y = v[:, :, 0]
        result.update(
            status="verified",
            open_entry=simulate(x, one, 0.001),
            both_open=simulate(x, y, 0.001),
            extra=simulate(x, y, 0.002),
        )
    t = pd.DataFrame(logs)
    s = (
        t[t.status.eq("verified")]
        .groupby("group")[["close", "open_entry", "both_open", "extra"]]
        .sum()
    )
    s["matched"] = t.status.eq("verified").groupby(t.group).sum()
    s["available"] = t.groupby("group").size()
    s["unmatched_close"] = t.groupby("group").close.sum() - s.close
    t.to_csv(OUT / "open_trades.csv", index=False)
    s.to_csv(OUT / "open_summary.csv")


def progress(b):
    r = b.paths[:, :20, :2]
    px = b.paths[:, :20, 2:]
    valid = (np.isfinite(r) & (r > -1) & np.isfinite(px) & (px != 0)).all(axis=(1, 2))
    for label, ok in [("all", valid), ("approved", valid & b.active)]:
        x = r[ok]
        first = (x[:, 0, 0] - x[:, 0, 1]) / 2
        for h in (1, 5, 10, 20):
            a = np.prod(1 + x[:, :h], axis=1)
            y = np.prod(1 + x[:, 1:h], axis=1)
            yield dict(
                group=b.name,
                sample=label,
                n=len(first),
                day=h,
                before_entry=first.mean(),
                gross_from_signal=((a[:, 0] - a[:, 1]) / 2).mean(),
                gross_from_entry=((y[:, 0] - y[:, 1]) / 2).mean(),
            )


def run():
    trades = pd.read_csv(
        OUT / "trades.csv", dtype={"long": str, "short": str}, float_precision="round_trip"
    )
    with np.load(IN / "marks.npz") as z:
        opening(trades, z["path"])
    years = pd.read_csv(OUT / "years.csv")
    reduced = []
    for (name, case), x in years.groupby(["group", "case"]):
        if len(x) != 20:
            continue
        exclusions = [(y, y + 4) for y in range(x.year.min(), x.year.max(), 5)]
        if name == "prior":
            exclusions.append((2000, 2002))
        for start, end in exclusions:
            mask = x.year.between(start, end)
            reduced.append(
                dict(
                    group=name,
                    case=case,
                    first=start,
                    last=end,
                    trades_left=x.trades[~mask].sum(),
                    removed=(1 + x.total[mask]).prod() - 1,
                    remaining=(1 + x.total[~mask]).prod() - 1,
                )
            )
    pd.DataFrame(reduced).to_csv(OUT / "omit_period.csv", index=False)
    trajectory = []
    for b in books():
        trajectory.extend(progress(b))
    pd.DataFrame(trajectory).to_csv(OUT / "price_path.csv", index=False)
    f = pd.read_csv(OUT / "forecasts.csv.gz", float_precision="round_trip").set_index("eid")
    x = trades.join(f[["score0", "net10", "score5", "score10"]], on="eid")
    x["fixed10"] = x["size"] * x.net10
    x["incremental"] = x.net - x.fixed10
    x["predicted"] = x["size"] * x.score0
    x["outcome"] = np.where(x.reason == "timeout", "review_" + x.deadline.astype(str), x.reason)
    s = x.groupby(["group", "outcome"]).agg(
        trades=("net", "size"),
        forecast=("predicted", "sum"),
        gross=("gross_pnl", "sum"),
        fees=("fees", "sum"),
        borrow=("borrow", "sum"),
        net=("net", "sum"),
        fixed10=("fixed10", "sum"),
        incremental=("incremental", "sum"),
    )
    s.to_csv(OUT / "exit_breakdown.csv")
    print("Checked exit contributions and opening marks", len(x))


if __name__ == "__main__":
    run()
