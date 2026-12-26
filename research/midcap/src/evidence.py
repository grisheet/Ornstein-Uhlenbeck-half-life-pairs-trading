"""Descriptive follow-ups. Match risk or entries before attributing a change in profit."""

import numpy as np
import pandas as pd

from inference import sums
from panels import OUT, source
from portfolio import metrics, positions, read_all, sample
from trades import remaining


def evidence():
    p, c, paths = read_all()
    rows = []
    detail = []
    breakdown = []
    replay = []
    forecastpath = []
    bench = source("adj")
    for name in ["main", "early", "fund", "recent"]:
        q, cal, path = sample(name, p, c, paths)
        first, main, _, a = positions(q, cal, path, "candidate")
        fixed, _, _, b = positions(q, cal, path, "fixed")
        matched, same, _, s = positions(q, cal, path, "fixed", omit=set(q.loc[~q.accept, "eid"]))
        assert main.eid.to_list() == same.eid.to_list()
        normal = fixed * (a.mean() / b.mean())
        x = np.column_stack([first, matched, normal, first - matched, first - normal])
        draws = sums(x, 252, np.random.default_rng(66228)) * 252 / len(x)
        for j, which in enumerate(
            [
                "candidate",
                "same_entries_10",
                "equal_avg_exposure_10",
                "timing_delta",
                "exposure_matched_delta",
            ]
        ):
            lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
            rows.append(
                dict(
                    sample=name,
                    check=which,
                    ann_mean=x[:, j].mean() * 252,
                    lo95=lo,
                    hi95=hi,
                    total=metrics(x[:, j])["total"] if j < 3 else np.nan,
                )
            )
        for group, g in main.groupby("reason"):
            detail.append(
                dict(
                    sample=name,
                    exit=group,
                    n=len(g),
                    win_rate=(g.net_dollars > 0).mean(),
                    gross=g.gross_dollars.sum(),
                    fees=g.fees_dollars.sum(),
                    borrow=g.borrow_dollars.sum(),
                    net=g.net_dollars.sum(),
                )
            )
        est = main.net_dollars.sum()
        breakdown.append(
            dict(
                sample=name,
                gross=main.gross_dollars.sum(),
                fees=main.fees_dollars.sum(),
                borrow=main.borrow_dollars.sum(),
                net=est,
                avg_exposure=a.mean(),
                fixed_exposure=b.mean(),
                avg_days=main.days.mean(),
                profit_factor=main.net_dollars.clip(lower=0).sum()
                / (-main.net_dollars.clip(upper=0).sum()),
                best_trade=main.net_dollars.max(),
                worst_trade=main.net_dollars.min(),
            )
        )
        if name == "recent":
            for sym in ["MDY", "BIL", "SPY"]:
                x = bench.loc[cal, sym]
                assert x.notna().all()
                ret = x.pct_change(fill_method=None).fillna(0.0).to_numpy()
                ret[0] = 1 / 1.001 - 1
                ret[-1] = (1 + ret[-1]) * 0.999 - 1
                replay.append(
                    dict(sample=name, alternative=sym, start=cal[0], end=cal[-1], **metrics(ret))
                )
        left = remaining(path, abs(q.gap.to_numpy()))
        for h in range(1, 21):
            v = q.observed20.to_numpy()
            forecastpath.append(
                dict(
                    sample=name,
                    day=h,
                    n=v.sum(),
                    mean_left=left[v, h - 1].mean(),
                    median_left=np.median(left[v, h - 1]),
                    predicted=np.exp(-h * q.theta[v]).mean(),
                    hit_rate=np.mean(left[v, :h].min(axis=1) <= 0.5),
                )
            )
    for file, records in [
        ("matched", rows),
        ("by_exit", detail),
        ("attribution", breakdown),
        ("recent_funds", replay),
        ("forecast_curve", forecastpath),
    ]:
        pd.DataFrame(records).to_csv(OUT / (file + ".csv"), index=False)
    # Random path checks for the predeclared forecasts using fresh seeds and more simulation paths.
    from forecast import simul
    from inference import err

    u = p[(p["sample"] == "main") & p.observed20].reset_index(drop=True)
    sims = simul(
        abs(u.gap.to_numpy()) / u.innovation.to_numpy(), u.theta.to_numpy(), seed=281009, n=16384
    )
    rec = []
    for what in ["ou", "walk"]:
        old = err(u, what).mean()
        z = u.copy()
        for h in [5, 10, 20]:
            z[what + str(h)] = sims[what + str(h)]
        rec.append(
            dict(
                control=what,
                original=old,
                more_paths=err(z, what).mean(),
                model=err(u, "p").mean(),
            )
        )
    pd.DataFrame(rec).to_csv(OUT / "mc_check.csv", index=False)


if __name__ == "__main__":
    evidence()
