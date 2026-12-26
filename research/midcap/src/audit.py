"""Independent per-leg ledger, raw-price and information-set checks."""

import sys

import numpy as np
import pandas as pd
from ou import fit_ou_ols

from panels import IN
from signals import CACHE, OUT, load


def raw():
    f = load()
    details = []
    positions = np.load(CACHE / "future.npz")["v"]
    for (book, date), z in f.groupby(["book", "quarter"]):
        q = np.load(CACHE / (book + "-" + date.strftime("%Y%m") + ".npz"))
        dates = pd.DatetimeIndex(q["dates"])
        names = list(q["names"])
        ret = q["returns"].astype(float)
        differences = []
        for row in z.itertuples():
            j = dates.get_loc(row.signal)
            a = names.index(row.id_a)
            b = names.index(row.id_b)
            u = ret[j - 251 : j + 1, [a, b]]
            spread = np.cumsum(np.log1p(u[:, 0]) - np.log1p(u[:, 1]))
            ref = fit_ou_ols(spread)
            assert dates[j + 22] == row.mature and dates[j + 1] == row.first_fill
            zscore = (spread[-1] - ref.mu) / ref.stationary_sd
            dif = np.max(
                abs(
                    np.array(
                        [
                            zscore - row.z,
                            ref.half_life - row.half_life_entry
                            if hasattr(row, "half_life_entry")
                            else ref.half_life - row.half_life,
                            ref.sigma_daily - row.innovation,
                            spread[-1] - ref.mu - row.gap,
                        ]
                    )
                )
            )
            assert dif < 1e-7
            expected = ret[j + 1 : j + 23, [a, b] if zscore < 0 else [b, a]]
            np.testing.assert_allclose(
                positions[row.eid, :, :2], expected, rtol=1e-9, atol=1e-12, equal_nan=True
            )
            differences.append(dif)
        details.append(dict(sample=book, start=date, n=len(z), maxdiff=max(differences)))
    pd.DataFrame(details).to_csv(OUT / "source_checks.csv", index=False)
    print(
        "Recomputed",
        len(f),
        "OU estimates from trailing levels. Largest discrepancy",
        max(t["maxdiff"] for t in details),
    )


def ledger():
    days = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
    t = pd.read_csv(OUT / "all_trades.csv.gz", parse_dates=["signal", "entry", "exit"])
    p = pd.read_csv(OUT / "performance.csv")
    s = load().set_index("eid")
    future = np.load(CACHE / "future.npz")["v"]
    r = []
    for (name, rule), g in t.groupby(["sample", "rule"]):
        account = days[days["sample"] == name].set_index("date")
        actual = np.zeros(len(account))
        fee, borrow = {
            "lower": (0.0005, 0.005),
            "double": (0.002, 0.04),
            "fixed_double": (0.002, 0.04),
            "gross": (0.0, 0.0),
        }.get(rule, (0.001, 0.02))
        wait = 2 if rule == "late" else 1
        haircut = {"full_gap": 1.0, "zero_gap": 0.0}.get(rule, 0.3)
        errors = []
        for z in g.itertuples():
            # Independent forward loop on the two legs for each closed position.
            path = future[z.eid]
            start = account.index.get_loc(z.signal)
            assert z.entry == account.index[start + wait]
            dist = abs(s.at[z.eid, "gap"])
            reason = None
            stop = None
            L = S = None
            for j, (retl, rets, lastl, lasts) in enumerate(path, 1):
                ml = not (np.isfinite(retl + lastl) and lastl != 0 and retl > -1)
                ms = not (np.isfinite(rets + lasts) and lasts != 0 and rets > -1)
                if j <= wait:
                    assert not ml and not ms
                if not (ml or ms):
                    dist -= np.log1p(retl) - np.log1p(rets)
                if j < wait:
                    continue
                if j == wait:
                    L = S = z.notional / 2
                    total_fee = z.notional * fee
                    total_borrow = 0.0
                    actual[start + j] -= total_fee
                else:
                    b = borrow * S / 252
                    total_borrow += b
                    dL = L * (-haircut if ml else retl)
                    dS = S * (haircut if ms else rets)
                    L += dL
                    S += dS
                    actual[start + j] += dL - dS - b
                if ml or ms:
                    reason = "gap"
                    stop = j
                if stop is None:
                    orig = abs(s.at[z.eid, "gap"])
                    if dist <= orig / 2:
                        reason = "target"
                    elif dist >= 1.5 * orig:
                        reason = "stop"
                    elif j >= z.deadline:
                        reason = "timeout"
                    if reason:
                        stop = j + wait
                if j == stop:
                    total_fee += (L + S) * fee
                    actual[start + j] -= (L + S) * fee
                    assert z.exit == account.index[start + j] and reason == z.reason
                    net = L - S - total_fee - total_borrow
                    errors.append(
                        max(
                            abs(net - z.net_dollars),
                            abs(total_fee - z.fees_dollars),
                            abs(total_borrow - z.borrow_dollars),
                        )
                    )
                    break
            else:
                raise AssertionError("Incomplete order lifecycle")
        eq = np.cumprod(1 + account[rule].to_numpy())
        err = np.max(abs(eq - 1 - np.cumsum(actual)))
        assert err < 1e-10 and max(errors) < 1e-10
        assert len(g) == p[(p["sample"] == name) & (p.rule == rule)].trades.item()
        r.append(
            dict(
                sample=name,
                rule=rule,
                rows=len(g),
                max_trade_error=max(errors),
                max_account_error=err,
            )
        )
    result = pd.DataFrame(r)
    assert len(result) == len(p)
    result.to_csv(OUT / "ledger_checks.csv", index=False)
    print(
        "Independent ledger rows",
        result.rows.sum(),
        "worst account difference",
        result.max_account_error.max(),
    )


def quality():
    f = pd.read_csv(OUT / "fits.csv", parse_dates=["mature", "before", "first_test"])
    assert (f.mature < f.before).all() and (f.before <= f.first_test).all()
    q = pd.read_csv(
        OUT / "quarter_coverage.csv", parse_dates=["cutoff", "start", "filing", "asof"]
    )
    assert (q.cutoff < q.start).all()
    h = q[q.filing.notna()]
    assert (h.filing <= h.cutoff).all() and (h["asof"] < h.filing).all()
    x = pd.read_csv(OUT / "pairs.csv.gz")
    for _, g in x.groupby(["book", "start"]):
        assert len(g) <= 80 and len(set(g.id_a) | set(g.id_b)) == 2 * len(g)
    pred = pd.read_csv(OUT / "predictions.csv")
    assert (
        (pred.p5 <= pred.p10) & (pred.p10 <= pred.p20) & (pred.p20 <= 1) & (pred.p5 >= 0)
    ).all()
    d = pd.read_csv(OUT / "decisions.csv")
    assert len(d) == 7
    tr = pd.read_csv(OUT / "candidate_trades.csv")
    assert np.all(tr.notional <= tr.account_before_order * 0.05 + 1e-10)
    assert np.all(tr.est_net > 0)
    t = pd.read_csv(OUT / "prior_daily.csv", index_col=0)
    np.testing.assert_allclose(
        t.unchanged_5, pd.read_csv(IN / "prior_returns.csv").iloc[:, 1], atol=1e-11
    )
    print("Chronology, disjoint pairs, limits, and old ledger verified")


if __name__ == "__main__":
    if "--raw" in sys.argv:
        raw()
    ledger()
    quality()
