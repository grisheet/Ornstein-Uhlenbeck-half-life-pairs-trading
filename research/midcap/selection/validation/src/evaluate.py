"""Predefined economic and statistical comparisons. See PLAN.md for scope."""

import numpy as np
import pandas as pd
from study import OUT, load, reconcile, scenario


def randomized(b, ref, seed, n=10_000):
    q = b.quarters
    ix = b.days
    tr = b.triggers
    timing = ix.get_indexer(tr) - ix.get_indexer(q)
    timing[tr.isna()] = 999
    order = np.arange(len(q))
    rng = np.random.default_rng(seed)
    perm = np.zeros((n, len(q)), int)
    blocks = (q.year - q.year.min()) // 5
    for k in np.unique(blocks):
        members = order[blocks == k]
        shuffle = np.argsort(rng.random((n, len(members))), axis=1)
        perm[:, members] = timing[members][shuffle]
    assert np.array_equal(np.sort(perm[0]), np.sort(timing))
    # Equal $1 initial pair value. All actual books are accounted separately.
    value = np.zeros(n)
    count = np.zeros(n, int)
    positions = ix.get_indexer(b.signals.signal) - ix.get_indexer(b.signals.quarter)
    for i, d in enumerate(q):
        mask = b.signals.quarter.eq(d).to_numpy() & ref.fills.filled
        allowed = positions[mask][None, :] > perm[:, i, None]
        value += allowed @ ref.net[mask]
        count += allowed.sum(axis=1)
    good = count > 0
    values = value[good] / count[good]
    used = b.active & ref.fills.filled
    observed = ref.net[used].mean() if used.any() else np.nan
    if not len(values):
        return dict(group=b.name, draws=0)
    # Numerical ties count as a match.
    return dict(
        group=b.name,
        draws=len(values),
        observed=observed,
        observed_trades=used.sum(),
        mean=values.mean(),
        mean_count=count[good].mean(),
        low=np.quantile(values, 0.025),
        high=np.quantile(values, 0.975),
        equal_or_better=(values >= observed - 1.0e-14).mean() if used.any() else np.nan,
    )


def break_even(fill):
    # Search in basis points for a zero final return, leaving short borrow at 2%.
    def test(c):
        return fill.schedule(c, borrow=2, fast=True)

    lo, hi = 0.0, 200.0
    z = test(lo)
    y = test(hi)
    if z <= 0:
        return z, np.nan, "loss_at_zero" if z < 0 else "no_edge"
    if y >= 0:
        return z, np.nan, "above_range"
    for _ in range(23):
        mid = 0.5 * (lo + hi)
        trial = test(mid)
        if trial > 0:
            lo = mid
        else:
            hi = mid
    return z, 0.5 * (lo + hi), "solved"


def controls(book, s):
    a = s["standard"]
    other = s["all"]
    base = a.stats
    raw = other.stats
    scale = base["mean_exposure"] / raw["mean_exposure"] if raw["mean_exposure"] else 0.0
    cash_return = (1 + other.daily * scale).prod() - 1
    matched_value = (
        raw["total"] * base["initiated"] / raw["initiated"] if raw["initiated"] else 0.0
    )
    return dict(
        group=book.name,
        start=book.days[0],
        end=book.days[-1],
        sessions=len(book.days),
        quarters=len(book.quarters),
        trigger_quarters=book.triggers.notna().sum(),
        trades=base["trades"],
        all_trades=raw["trades"],
        standard=base["total"],
        all=raw["total"],
        mean_exposure=base["mean_exposure"],
        all_exposure=raw["mean_exposure"],
        multiplier=scale,
        matched_exposure=cash_return,
        exposure_difference=base["total"] - cash_return,
        initial_amount=base["initiated"],
        all_initial=raw["initiated"],
        matched_initial=matched_value,
        initial_difference=base["total"] - matched_value,
        annual_mean=base["annual"],
        annual_vol=base["annual_sd"],
        drawdown=base["drawdown"],
        relative_net=base["relative_net"],
    )


def decompose(book, s):
    v = {k: a.stats["total"] for k, a in s.items()}
    effect = v["late"] - v["entry"] - v["exit"] + v["standard"]
    return dict(
        group=book.name,
        **v,
        entry_effect=v["entry"] - v["standard"],
        exit_effect=v["exit"] - v["standard"],
        interaction=effect,
        delay_effect=v["late"] - v["standard"],
        cost_after_delay=v["joint"] - v["late"],
        cancel_effect=v["cancel"] - v["late"],
        cancel_joint_effect=v["cancel_joint"] - v["joint"],
    )


def robustness(book, a):
    y = (1 + pd.Series(a.daily, index=book.days)).groupby(book.days.year).prod() - 1
    rows = []
    for yr, v in y.items():
        t = book.signals.signal.dt.year.eq(yr).to_numpy()
        rows.append(
            dict(
                group=book.name,
                year=yr,
                total=v,
                trades=int((t & (a.sizes > 0)).sum()),
                removed=(1 + a.stats["total"]) / (1 + v) - 1,
            )
        )
    high = y.idxmax()
    if a.stats["trades"] == 0:
        return rows, dict(group=book.name)
    biggest = np.argmax(np.where(a.sizes > 0, a.sizes * a.net, -np.inf))
    use = book.active.copy()
    use[biggest] = False
    missing = a.fills.schedule(allow=use, fast=True)
    # Daily balances are flat between quarters. Omitting an entire year is exact.
    mask = book.active & book.signals.signal.dt.year.ne(high).to_numpy()
    ex = a.fills.schedule(allow=mask, fast=True)
    assert abs(ex - ((1 + a.stats["total"]) / (1 + y.max()) - 1)) < 1.0e-9
    return rows, dict(
        group=book.name,
        best_year=high,
        year_gain=y.max(),
        without_year=ex,
        positive_years=int((y > 0).sum()),
        active_years=sum(r["trades"] > 0 for r in rows),
        best_id=book.signals.eid.iloc[biggest],
        best_signal=book.signals.signal.iloc[biggest],
        best_profit=a.sizes[biggest] * a.net[biggest],
        without_trade=missing,
    )


def weighted(res):
    fields = ["standard", "all", "joint", "cancel_joint"]
    ds = res["band1"]["standard"].fills.book.days
    assert ds.equals(res["band2"]["standard"].fills.book.days)
    a = pd.DataFrame(index=ds)
    for key in fields:
        for name, attr in [("r", "daily"), ("x", "gross")]:
            a[key + "_" + name] = sum(getattr(res[k][key], attr) for k in ["band1", "band2"]) * 0.5
    a["sessions"] = 1
    ratio = a.standard_x.mean() / a.all_x.mean()
    a["match_r"] = a.all_r * ratio
    return a


def inference(d, n=30_000):
    frame = d[
        ["standard_r", "standard_x", "all_r", "all_x", "joint_r", "cancel_joint_r", "sessions"]
    ]
    q = frame.groupby(frame.index.to_period("Q")).sum().to_numpy()
    assert len(q) == 80

    def quantities(values):
        r, x, z, y, j, c, m = values.T
        assert np.min(y) > 0 and np.min(m) > 0
        return np.column_stack([r, r - z * x / y, j, c - j]) * 252 / m[:, None]

    observed = quantities(q.sum(axis=0, keepdims=True))[0]
    rows = []
    for k in [4, 8]:
        # Draw aligned quarter blocks across both accounts and all scenarios.
        rng = np.random.default_rng(51401 + k)
        blocks = np.stack([np.roll(q, -i, axis=0) for i in range(k)]).sum(axis=0)
        starts = rng.integers(0, len(q), size=(n, len(q) // k))
        sim = quantities(blocks[starts].sum(axis=1))
        for j, measure in enumerate(["net", "over_matched", "joint", "cancel_improvement"]):
            v = sim[:, j]
            lo, hi, adj_low, adj_high = np.quantile(v, [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
            rows.append(
                dict(
                    measure=measure,
                    block=k,
                    draws=n,
                    annual=observed[j],
                    low=lo,
                    high=hi,
                    adjusted_low=adj_low,
                    adjusted_high=adj_high,
                )
            )
    return pd.DataFrame(rows)


def windows(books):
    result = dict(books)
    for key in ["prior", "reference"]:
        b = books[key]
        for yr in (b.days[0].year, b.days[0].year + 10):
            name = f"period{yr}"
            result[name] = b.restrict(name, yr, yr + 9)
    return result


def run(books):
    stats = []
    control = []
    delays = []
    years = []
    influence = []
    fees = []
    perm = []
    ledgers = []
    daily = []
    cancels = []
    stress = []
    results = {}
    for i, (name, b) in enumerate(windows(books).items()):
        s = scenario(b)
        if name in ("band1", "band2"):
            results[name] = s
        if name in ("prior", "reference"):
            print(
                "Confirmed all fields for",
                reconcile(b, s["standard"]),
                "reference positions in",
                name,
                flush=True,
            )
        for key, a in s.items():
            stats.append(dict(group=name, case=key, **a.stats))
        control.append(controls(b, s))
        delays.append(decompose(b, s))
        annual, check = robustness(b, s["standard"])
        years.extend(annual)
        influence.append(check)
        perm.append(randomized(b, s["standard"], 62735 + i))
        sessions = pd.DataFrame(dict(group=name, date=b.days))
        for key, a in s.items():
            sessions[key] = a.daily
            if key in ("standard", "all", "joint", "cancel_joint"):
                sessions[key + "_gross"] = a.gross
        daily.append(sessions)
        for key in ("standard", "late"):
            f = s[key].fills
            z, root, status = break_even(f)
            fees.append(
                dict(group=name, timing=key, fee_zero=z, break_even_bps=root, status=status)
            )
            if name in books:
                for cost in (5, 10, 15, 20, 30):
                    for borrow in (2, 4, 8):
                        stress.append(
                            dict(
                                group=name,
                                timing=key,
                                fee_bps=cost,
                                annual_borrow_pct=borrow,
                                total=f.schedule(cost, borrow, fast=True),
                            )
                        )
        if name in books:
            for key in ("standard", "entry", "exit", "late", "joint", "cancel_joint", "all"):
                ledgers.append(s[key].orders().assign(group=name, case=key))
            for k in ("target", "stop", "open", "no_quote"):
                mask = s["joint"].fills.stale == k
                a = s["joint"]
                use = mask & (a.sizes > 0)
                cancels.append(
                    dict(
                        group=name,
                        first_close=k,
                        queued=int((mask & b.active).sum()),
                        filled=use.sum(),
                        wins=int((use & (a.net > 0)).sum()),
                        account_contribution=a.net[use] @ a.sizes[use],
                        mean_net=a.net[use].mean() if use.any() else np.nan,
                    )
                )
        print("Evaluated", name, flush=True)
    OUT.mkdir(exist_ok=True)
    for name, rows in [
        ("accounts", stats),
        ("matched", control),
        ("delays", delays),
        ("years", years),
        ("influence", influence),
        ("cost_limits", fees),
        ("price_grid", stress),
        ("shuffle", perm),
        ("first_close", cancels),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    w = weighted(results)
    w.to_csv(
        OUT / "combined.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0}
    )
    ci = inference(w)
    ci.to_csv(OUT / "intervals.csv", index=False)
    z = (
        ci.groupby("measure")
        .agg(
            annual=("annual", "first"), low=("adjusted_low", "min"), high=("adjusted_high", "max")
        )
        .reset_index()
    )
    z["decision"] = np.select(
        [z.low > 0, z.high < 0], ["supported", "negative"], default="inconclusive"
    )
    z.to_csv(OUT / "decisions.csv", index=False)
    t = pd.concat(ledgers, ignore_index=True)
    t.to_csv(OUT / "ledger.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    t[t.case.eq("standard")].to_csv(OUT / "standard_trades.csv", index=False)
    pd.concat(daily).to_csv(
        OUT / "daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Evaluated all comparisons.", flush=True)


if __name__ == "__main__":
    run(load())
