"""Calendar concentration, joint execution stresses and exploratory cross-group evidence."""

import numpy as np
import pandas as pd
from accounts import account
from bands import OUT
from calendar_check import BOOKS
from inference import sums
from replication import reference, windows
from trades import simulate


def concurrent(f, days, path, lag=2, fee=20, borrow=400):
    # Replay one session at a time. Apply existing trades' changes, then new fills.
    assert f.signal.is_monotonic_increasing
    t, delta, ex = simulate(path, abs(f.gap.to_numpy()), f.deadline.to_numpy(), fee, borrow, lag)
    day = days.get_indexer(f.signal)
    assert (day >= 0).all() and (day + 22 < len(days)).all()
    selected = f.chosen.to_numpy() & t.filled.to_numpy()
    schedule = {}
    for j in np.flatnonzero(selected):
        schedule.setdefault(day[j] + lag, []).append(j)
    last = day + t.exit_day.to_numpy()
    active = {}
    equity = 1.0
    changes = []
    sizes = np.zeros(len(f))
    for i in range(len(days)):
        opening = equity
        for j, amount in active.items():
            equity += delta[j, i - day[j] - 1] * amount
        active = {j: size for j, size in active.items() if last[j] > i}
        gross = sum(size * ex[j, i - day[j] - 1] for j, size in active.items())
        for j in schedule.get(i, []):
            size = min(0.05 * equity, equity - gross)
            if size < 1.0e-10 or len(active) >= 20:
                break
            equity += delta[j, lag - 1] * size
            active[j] = sizes[j] = size
            gross += size
        assert len(active) <= 20 and equity > 0
        changes.append(equity / opening - 1)
    assert not active
    np.testing.assert_allclose(sizes @ t.net.to_numpy(), equity - 1, atol=1.0e-11)
    return np.asarray(changes), int((sizes > 0).sum())


def check_ranges(d):
    frame = pd.DataFrame(d)
    assert frame.notna().all().all() and len(frame.columns) == 8
    arr = frame.assign(days=1).groupby(frame.index.to_period("Q")).sum().to_numpy()
    assert arr.shape == (80, 9)
    rows = []
    for k in (4, 8):
        res = sums(arr, k, np.random.default_rng(7400 + k), n=30000)
        for i, (book, key) in enumerate(d):
            x = res[:, i] * 252 / res[:, -1]
            lo, hi = np.quantile(x, [0.025 / 8, 1 - 0.025 / 8])
            rows.append(
                dict(
                    group=book,
                    measure=key,
                    block=k,
                    point=arr[:, i].sum() * 252 / arr[:, -1].sum(),
                    adjusted_low=lo,
                    adjusted_high=hi,
                )
            )
    return rows


def run():
    samples, years, ledgers = [], [], []
    d = {}
    for window, book, f, ix, path in windows():
        if book not in BOOKS:
            continue
        _, original = reference(window, book)
        f = f.assign(chosen=f.later)
        r, t, stats, _ = account(f, ix, path, "new")
        baseline, n = concurrent(f, ix, path, 1, 10, 200)
        np.testing.assert_allclose(r, baseline, atol=1.0e-12)
        assert n == len(t) and abs(stats["total"] - original) < 1.0e-10
        stressed, n2 = concurrent(f, ix, path)
        all_ret, _, all_stats, _ = account(f, ix, path, "all")
        daily = pd.DataFrame(dict(standard=r, joint=stressed, all=all_ret), index=ix)
        by_year = (1 + daily).groupby(daily.index.year).prod() - 1
        if window == "2005-2024":
            d[book, "net_annual"] = daily.standard
            d[book, "vs_all"] = daily.standard - daily["all"]
        by_year["without_year"] = (1 + original) / (1 + by_year.standard) - 1
        by_year["trades"] = t.groupby(t.entry.dt.year).size().reindex(by_year.index, fill_value=0)
        years.append(by_year.assign(window=window, group=book, year=by_year.index))
        win = t.net_dollars.idxmax()
        _, _, minus, _ = account(f, ix, path, "new", {int(t.loc[win, "eid"])})
        samples.append(
            dict(
                window=window,
                group=book,
                trades=len(t),
                baseline=original,
                annual=stats["annual_avg"],
                all=all_stats["total"],
                joint_trades=n2,
                joint=(1 + stressed).prod() - 1,
                best_year=by_year.standard.idxmax(),
                year_result=by_year.standard.max(),
                without_year=by_year.without_year.min(),
                without_best_trade=minus["total"],
                best_entry=t.loc[win, "entry"],
                best_contribution=t.loc[win, "net_dollars"],
                active_years=int((by_year.trades > 0).sum()),
                up_years=int((by_year.standard > 0).sum()),
                missing_exit=stats["missing_exit"],
                midpoint_trades=stats["midpoint_trades"],
            )
        )
        z = t.copy()
        for key in [
            "notional",
            "account_before_order",
            "net_dollars",
            "gross_dollars",
            "fees_dollars",
            "borrow_dollars",
        ]:
            z[key] *= 10000
        assert abs(z.net_dollars.sum() - 10000 * original) < 1.0e-7
        ledgers.append(z.assign(group=book, window=window, rule="calendar"))
    pd.DataFrame(samples).to_csv(OUT / "stability.csv", index=False)
    pd.concat(years, ignore_index=True).to_csv(OUT / "calendar_years.csv", index=False)
    pd.DataFrame(check_ranges(d)).to_csv(OUT / "stability_intervals.csv", index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(OUT / "calendar_orders.csv", index=False)
    print(
        "Replayed eight separate calendar accounts including the combined cost and delay stress."
    )


if __name__ == "__main__":
    run()
