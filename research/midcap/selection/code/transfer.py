"""Out-of-sample checks of the change in execution prices on unchanged past ledgers."""

import numpy as np
import pandas as pd
from bands import IN, OUT
from inference import sums
from opening import replay_case


def replay():
    ledger = pd.read_csv(
        IN / "past_orders.csv.gz",
        parse_dates=["block", "entry_date", "signal_date", "exit_date", "exit_signal_date"],
        float_precision="round_trip",
    )
    prints = pd.read_csv(
        IN / "past_opens.csv.gz", parse_dates=["date"], float_precision="round_trip"
    )
    marks = {(t.ticker, t.date): (t.ratio, t.ret) for t in prints.itertuples()}
    with np.load(IN / "past_prices.npz") as a:
        q = a["prices"]
        offsets = a["offsets"]
    assert len(offsets) == len(ledger) + 1 and offsets[-1] == len(q)
    results = []
    for i, t in enumerate(ledger.itertuples()):
        a, b = t.pair.split("/")
        part = q[offsets[i] : offsets[i + 1]]
        rel = part[1:] / part[1]
        test = (part[1:] / part[:-1] - 1)[[0, -1]]
        side = 1 if t.direction == "long_spread" else -1
        weights = t.gross_notional * side * np.array([1.0, -t.beta]) / (1.0 + abs(t.beta))
        obs = dict(
            source=t.source,
            block=t.block,
            signal=t.signal_date,
            entry=t.entry_date,
            exit=t.exit_date,
            id=i,
            size=t.gross_notional,
            pair=t.pair,
        )
        for fee, rate in [(5, 50), (10, 200)]:
            entry = replay_case(
                obs, marks, [a, b], weights, rel, test, t.exit_reason == "end_of_sample", fee, rate
            )
            if fee == 5:
                assert abs(entry["close"] - t.net_pnl) < 1.0e-10
            results.append(entry)
    out = pd.DataFrame(results)
    assert len(out) == 2 * len(ledger)
    for fee in [5, 10]:
        recent = out[(out.source == "later") & (out.fee == fee)].sort_values("id")
        prior = pd.read_csv(OUT / "opening_orders.csv.gz")
        cmp = prior[(prior.group == "prior") & (prior.fee == fee)].sort_values(
            "eid", ascending=False
        )
        for key in ("close", "entry_open", "both_open", "open_stress"):
            np.testing.assert_allclose(recent[key], cmp[key], atol=1e-11)
    return out


def run():
    data = replay()
    cal = pd.read_csv(IN / "past_dates.csv.gz", parse_dates=["date"])
    amounts = ["close", "entry_open", "both_open", "open_stress"]
    results = []
    tests = []
    for (source, fee, block), v in data.groupby(["source", "fee", "block"]):
        sel = v[v.status == "verified"]
        results.append(
            dict(
                source=source,
                fees=fee,
                start=block,
                trades=len(v),
                matched=len(sel),
                all_close=v.close.sum(),
                **{key: sel[key].sum(min_count=1) for key in amounts},
            )
        )
    for i, source in enumerate(["earlier", "later", "stocks"]):
        sel = data[(data.source == source) & (data.fee == 10) & (data.status == "verified")].copy()
        dates = pd.DatetimeIndex(cal.loc[cal.source.eq(source), "date"])
        assert dates.is_monotonic_increasing and dates.is_unique
        u = pd.DataFrame(dict(date=sel.signal, n=1.0))
        for k in amounts[1:]:
            u[k] = (sel[k] - sel.close) / sel["size"]
        mat = u.groupby("date").sum().reindex(dates, fill_value=0.0).to_numpy()
        assert mat[:, 0].sum() == len(sel)
        for k in [126, 252]:
            draws = sums(mat, k, np.random.default_rng(17234 + 1000 * i + k), n=30000)
            assert (draws[:, 0] > 0).all()
            for j, name in enumerate(amounts[1:], 1):
                lo, hi, lower, upper = np.quantile(
                    draws[:, j] / draws[:, 0], [0.025, 0.975, 0.025 / 9, 1 - 0.025 / 9]
                )
                tests.append(
                    dict(
                        source=source,
                        method=name,
                        sessions=len(dates),
                        trades=len(sel),
                        block=k,
                        delta=mat[:, j].sum() / len(sel),
                        lo95=lo,
                        hi95=hi,
                        adjusted_lo=lower,
                        adjusted_hi=upper,
                    )
                )
    pd.DataFrame(results).to_csv(OUT / "past_execution.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "past_intervals.csv", index=False)
    data.to_csv(
        OUT / "past_replay.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
