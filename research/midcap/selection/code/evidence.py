"""Score signals without treating overlapping trades as independent observations."""

import numpy as np
import pandas as pd
from accounts import PERIODS, cohort, open_data
from bands import OUT
from inference import sums
from sklearn.metrics import roc_auc_score

COUNTS = 10_000
TESTS = 8


def random_comparison(x, seed):
    """Sample without replacement, matching each quarter's chosen filled count."""
    rng = np.random.default_rng(seed)
    result = np.zeros(COUNTS)
    n = int(x.chosen.sum())
    if n == 0:
        return dict(draws=0)
    for _, g in x.groupby("quarter"):
        k = int(g.chosen.sum())
        if k == 0:
            continue
        y = g.net.to_numpy()
        if k == len(y):
            result += y.sum()
        else:
            for j in range(0, COUNTS, 500):
                # All k-subsets have equal inclusion probability.
                keys = rng.random((500, len(y)))
                result[j : j + 500] += y[np.argpartition(keys, k - 1, axis=1)[:, :k]].sum(axis=1)
    result /= n
    actual = x.loc[x.chosen, "net"].mean()
    lo, hi = np.quantile(result, [0.025, 0.975])
    return dict(
        draws=COUNTS,
        chosen_mean=actual,
        random_mean=result.mean(),
        lo95=lo,
        hi95=hi,
        fraction_at_least_as_good=(1 + int((result >= actual - 1e-14).sum())) / (1 + COUNTS),
    )


def summary(x):
    n = len(x)
    rate = (x.net > 0).mean()
    result = dict(
        n=n,
        win_rate=rate,
        mean_net=x.net.mean(),
        median=x.net.median(),
        gross=x.gross.mean(),
        fee=x.fees.mean(),
        borrow=x.borrow.mean(),
        mean_win=x.loc[x.net > 0, "net"].mean(),
        mean_loss=-x.loc[x.net <= 0, "net"].mean(),
    )
    if x.win_prob.notna().any():
        y = (x.net > 0).to_numpy(float)
        result.update(
            forecast=x.expected_net.mean(),
            win_prediction=x.win_prob.mean(),
            previous_prediction=x.est_net.mean(),
            baseline_rate=x.base_prob.mean(),
            brier=np.mean((y - x.win_prob) ** 2),
            brier_prior=np.mean((y - x.base_prob) ** 2),
            rmse=np.sqrt(np.mean((x.net - x.expected_net) ** 2)),
            zero_rmse=np.sqrt(np.mean(x.net**2)),
            old_rmse=np.sqrt(np.mean((x.net - x.est_net) ** 2)),
            auc=roc_auc_score(y, x.win_prob) if len(set(y)) == 2 else np.nan,
            net_rank=x.net.rank().corr(x.expected_net.rank()) if n > 2 else np.nan,
        )
    return result


def evidence_matrix(x, r, kind):
    # Pairs attached to the same signal date always enter the same block.
    assert x.filled.all()
    y = (x.net > 0).astype(float)
    p = pd.DataFrame(
        {
            "date": x.signal,
            "n": 1.0,
            "accepted": x.chosen.astype(float),
            "approved_pnl": x.net * x.chosen,
            "declined_pnl": x.net * ~x.chosen,
        }
    )
    if kind == "ou":
        p["probability"] = (x.base_prob - y) ** 2 - (x.win_prob - y) ** 2
        p["return_error"] = x.net**2 - (x.net - x.expected_net) ** 2
    else:
        p["probability"] = p["return_error"] = 0.0
    z = p.groupby("date").sum().reindex(r.index, fill_value=0.0)
    assert z.n.sum() == len(x) and r.index.is_monotonic_increasing and r.index.is_unique
    z["net"] = r.new
    z["delta"] = r.new - r["old" if kind == "ou" else "all"]
    z["double"] = r.double
    z["late"] = r.late
    return z.to_numpy()


def effects(a, sessions):
    n, chosen, plus, minus, prob, neterr, returns, delta, double, late = a.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.column_stack(
            [
                prob / n,
                neterr / n,
                plus / chosen - minus / (n - chosen),
                returns * 252 / sessions,
                delta * 252 / sessions,
                double * 252 / sessions,
                late * 252 / sessions,
                plus / chosen,
                minus / (n - chosen),
            ]
        )


def intervals(x, r, kind, group, seed):
    measures = [
        "probability_skill",
        "net_forecast_skill",
        "selection_spread",
        "net_annual",
        "delta_annual",
        "double_annual",
        "late_annual",
        "chosen_mean",
        "skipped_mean",
    ]
    mat = evidence_matrix(x, r, kind)
    obs = effects(mat.sum(axis=0, keepdims=True), len(r))[0]
    output = []
    for k in [63, 126, 252] if group == "decision" else [126]:
        draws = effects(sums(mat, k, np.random.default_rng(seed + k), n=30000), len(r))
        for j, measure in enumerate(measures):
            if j < 2 and kind == "shock":
                continue
            family = group == "decision" and j < 5
            v = draws[np.isfinite(draws[:, j]), j]
            q = (
                np.quantile(v, [0.025, 0.975, 0.025 / TESTS, 1 - 0.025 / TESTS])
                if len(v) > 29000
                else [np.nan] * 4
            )
            output.append(
                dict(
                    group=group,
                    kind=kind,
                    measure=measure,
                    block=k,
                    point=obs[j],
                    lo=q[0],
                    hi=q[1],
                    adjusted_lo=q[2] if family else np.nan,
                    adjusted_hi=q[3] if family else np.nan,
                    primary=family,
                    valid=len(v),
                )
            )
    return output


def run():
    ev, cal, paths = open_data()
    daily = pd.read_csv(OUT / "daily.csv.gz", parse_dates=["date"])
    scores = []
    ranges = []
    matched = []
    bins = []
    timing = []
    for g, group in enumerate(PERIODS):
        for j, kind in enumerate(["ou", "shock"]):
            base = 77777 + 1000 * g + 500 * j
            z, ix = cohort(ev, cal, group, kind)
            sub = daily[(daily.group == group) & (daily.kind == kind)].set_index("date")
            assert sub.index.equals(ix)
            x = z.loc[z.filled].copy()
            spec = dict(group=group, kind=kind)
            splits = {"all": np.ones(len(x), bool), "chosen": x.chosen, "declined": ~x.chosen}
            if kind == "ou":
                splits["old_yes"] = x.accept
                splits["old_no"] = ~x.accept
                for axis in ["win_prob", "expected_net"]:
                    for i, part in x.groupby(pd.qcut(x[axis], 5, labels=False, duplicates="drop")):
                        bins.append(
                            dict(
                                **spec,
                                axis=axis,
                                quintile=i + 1,
                                minimum=part[axis].min(),
                                maximum=part[axis].max(),
                                **summary(part),
                            )
                        )
            for key, w in splits.items():
                u = x.loc[w]
                scores.append(dict(**spec, choice=key, **summary(u)))
                # Diagnostic only. The signal-to-entry move cannot be booked.
                p = paths[u.eid.to_numpy()]
                before = (p[:, 0, 0] - p[:, 0, 1]) / 2
                use = u.reason != "gap"
                for_exit = p[use.to_numpy(), 1:, :2]
                dt = u[use].exit_day.to_numpy().astype(int)
                marks = np.concatenate(
                    [np.ones((len(dt), 1, 2)), np.cumprod(1 + for_exit, axis=1)], axis=1
                )
                old = marks[np.arange(len(dt)), dt - 2]
                last = marks[np.arange(len(dt)), dt - 1]
                trigger = (old[:, 0] - old[:, 1]) * 0.5
                fill = (last[:, 0] - last[:, 1]) * 0.5
                np.testing.assert_allclose(fill, u[use].gross, atol=1e-12)
                timing.append(
                    dict(
                        **spec,
                        choice=key,
                        n=len(u),
                        n_no_gap=len(dt),
                        move_before_entry=before.mean(),
                        gross_through_trigger=trigger.mean(),
                        final_session=(fill - trigger).mean(),
                        final_gross=fill.mean(),
                        charges=(u[use].fees + u[use].borrow).mean(),
                        net=u[use].net.mean(),
                    )
                )
            matched.append(dict(**spec, **random_comparison(x, base)))
            ranges += intervals(x, sub, kind, group, base)
            print("Scored", group, kind, flush=True)
    limits = pd.DataFrame(ranges)
    decisions = []
    for (kind, name), q in limits[limits.primary].groupby(["kind", "measure"], sort=False):
        assert len(q) == 3
        lo = q.adjusted_lo.min(skipna=False)
        hi = q.adjusted_hi.max(skipna=False)
        decisions.append(
            dict(
                kind=kind,
                measure=name,
                point=q.point.iloc[0],
                low=lo,
                high=hi,
                result="supported" if lo > 0 else "opposite" if hi < 0 else "uncertain",
            )
        )
    assert len(decisions) == TESTS
    for name, data in [
        ("selection", scores),
        ("random", matched),
        ("calibration", bins),
        ("timing", timing),
        ("intervals", ranges),
        ("decisions", decisions),
    ]:
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
