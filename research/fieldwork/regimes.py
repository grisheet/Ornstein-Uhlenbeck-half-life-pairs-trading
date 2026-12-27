"""Study 12. One fixed interaction model, chronological refits, paired quarterly inference."""

import argparse
import json
import numpy as np
import pandas as pd
from base import H, OUT, REF, guard, check_inputs, require, save
from estimation import historical_inputs, fund_inputs, training_mask, predict, learn
from core import GROUPS, PREDICTORS, fit, score, label
from measurement import by_quarter, expected, PRIMARY, replay
from transfer_run import subset
from calibration import sample, annual
from uncertainty import resample, LENGTHS, DRAWS

FLAGS = ["turbulent", "unstable"]
INTERACTIONS = ["raw_move", "jump", "risk"]
FEATURES = (
    PREDICTORS
    + ["raw_move"]
    + FLAGS
    + [a + "_" + v for a in FLAGS for v in INTERACTIONS]
)
ENDPOINTS = [
    "payoff_vs_four",
    "move_vs_scaled",
    "move_vs_prior",
    "move_vs_zero",
    "annual",
    "stress",
    "matched",
]
FIELDS = (
    ["n", "complete"]
    + ENDPOINTS[:4]
    + ["normal", "delayed", "gross", "control", "gross_control"]
)
TAIL = 0.05 / (2 * len(ENDPOINTS) * len(PRIMARY) * len(LENGTHS))


def design(t):
    x = t[PREDICTORS].copy()
    x["raw_move"] = expected(t.gap, np.exp(t.speed))[1]
    x["turbulent"] = t.market_stress.ge(1.5).astype(float)
    x["unstable"] = (t.corr_change.le(-0.25) | t.slope_change.abs().gt(3)).astype(float)
    for a in FLAGS:
        for v in INTERACTIONS:
            x[a + "_" + v] = x[a] * x[v]
    require(np.isfinite(x[FEATURES]).all().all(), "Invalid decision inputs")
    return x


def train(t, p, dates):
    require(t.book.eq("rank").all(), "Training group")
    old, meta = learn(t, p, dates)
    adjustment = annual(t, p, dates).set_index("year")
    x = design(t)
    y = label(p, 4)
    movement = sample(t, p).observed.to_numpy() / 2
    models = {}
    for year in old:
        use, cutoff = training_mask(t, dates, year)
        full = use & np.isfinite(movement)
        require(
            t.mature[use].max() < cutoff and use.sum() >= 250 and full.sum() > 0,
            "Training leak",
        )
        models[year] = dict(
            net=fit(x[use], y[use], t.signal[use], FEATURES),
            change=fit(x[full], movement[full], t.signal[full], FEATURES),
            factor=float(adjustment.at[year, "factor"]),
            prior=float(adjustment.at[year, "prior"]),
        )
    return old, models


def forecast(t, old, models):
    q = predict(t, old, "ou")
    x = design(q)
    q[FLAGS] = x[FLAGS]
    years = q.signal.dt.year.clip(upper=2025)
    for year in years[q.eligible].unique():
        current = years.eq(year)
        ref = models[year]
        q.loc[current, "candidate"] = score(ref["net"], x[current])
        q.loc[current, "movement"] = 2 * score(ref["change"], x[current])
        q.loc[current, "scaled"] = ref["factor"] * x.raw_move[current]
        q.loc[current, "prior"] = ref["prior"]
    np.testing.assert_array_equal(q.candidate.notna(), q.eligible)
    return q


def check_models(models):
    frozen = json.loads((REF / "challenger.json").read_text())
    for year in [2024, 2025]:
        for k in ["net", "change"]:
            r = frozen[str(year)][k]
            require(
                r["inputs"] == models[year][k]["inputs"] == FEATURES,
                "Changed model columns",
            )
            for field in ["center", "scale", "coef"]:
                np.testing.assert_allclose(
                    models[year][k][field], r[field], atol=1e-10, rtol=0
                )
        for k in ["factor", "prior"]:
            np.testing.assert_allclose(
                models[year][k], frozen[str(year)][k], atol=1e-12, rtol=0
            )


def samples(verify=False):
    guard()
    tr, data = historical_inputs()
    old, models = train(*tr)
    if verify:
        check_models(models)
    OUT.mkdir(exist_ok=True)
    (OUT / "annual_models.json").write_text(
        json.dumps(models, allow_nan=False, indent=2)
    )
    fund, days, _ = fund_inputs()
    for records, clock, eras, groups in [
        (data, tr[2], [1985, 2005], GROUPS),
        (fund, days, [2025], ["fund"]),
    ]:
        t, p = records["ou"]
        q = forecast(t, old, models)
        for start in eras:
            dates = clock[(clock.year >= start) & (clock.year < start + 20)]
            for group in groups:
                for segment in ["standard", "late"]:
                    part = subset(q[q.window.eq(segment)], group, start)
                    yield (
                        dict(group=group, segment=segment, start=start),
                        part.reset_index(drop=True),
                        p[part.index],
                        dates,
                    )


def scorecard(t, p):
    q = t[t.eligible].copy().reset_index(drop=True)
    marks = p[t.eligible.to_numpy()]
    q["n"] = 1
    q["net"] = label(marks, 4)
    q["actual"] = sample(q, marks).observed
    q["complete"] = q.actual.notna().astype(int)
    q["payoff_vs_four"] = (q.net - q.four) ** 2 - (q.net - q.candidate) ** 2
    q["zero"] = 0.0
    for tag in ["zero", "scaled", "prior"]:
        q["move_vs_" + tag] = (q.actual - q[tag]) ** 2 - (q.actual - q.movement) ** 2
    return q


def totals(a):
    f = dict(zip(FIELDS, a.T, strict=True))

    def ratio(n, d):
        return np.divide(n, d, out=np.full(n.shape, np.nan), where=d > 0)

    scale = ratio(f["gross"], f["gross_control"])
    return np.column_stack(
        [
            ratio(f["payoff_vs_four"], f["n"]),
            *[ratio(f[k], f["complete"]) for k in ENDPOINTS[1:4]],
            f["normal"] / 20,
            f["delayed"] / 20,
            np.where(f["gross"] > 0, (f["normal"] - scale * f["control"]) / 20, np.nan),
        ]
    )


def inference(blocks, counts):
    rows = []
    for group in PRIMARY:
        q = blocks[blocks.group.eq(group)]
        np.testing.assert_array_equal(
            q.quarter, pd.period_range("2005Q1", "2024Q4", freq="Q").astype(str)
        )
        a = q[FIELDS].to_numpy(float)
        point = totals(a.sum(axis=0, keepdims=True))[0]
        for width in LENGTHS:
            draws = resample(a, width, statistic=totals)
            for i, name in enumerate(ENDPOINTS):
                bad = (~np.isfinite(draws[:, i])).sum()
                eligible = (
                    bad == 0
                    and np.isfinite(point[i])
                    and (i < 4 or counts[group][i - 4] >= 30)
                )
                lo, hi = (
                    np.quantile(draws[:, i], [TAIL, 1 - TAIL])
                    if not bad
                    else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        group=group,
                        block=width,
                        endpoint=name,
                        estimate=point[i],
                        lower=lo,
                        upper=hi,
                        draws=DRAWS,
                        invalid=bad,
                        eligible=eligible,
                        passed=eligible and lo > 0,
                        adverse=eligible and hi < 0,
                    )
                )
    return pd.DataFrame(rows)


def run(verify=False):
    check_inputs(verify)
    accounts = []
    scores = []
    blocks = []
    counts = {}
    ref = pd.read_csv(H / "reference/accounts.csv")
    for key, t, p, dates in samples(verify):
        print(key, flush=True)
        rows = scorecard(t, p)
        for bucket, part in [
            ("all", rows),
            ("turbulent", rows[rows.turbulent.eq(1)]),
            ("unstable", rows[rows.unstable.eq(1)]),
            ("neither", rows[(rows.turbulent + rows.unstable).eq(0)]),
        ]:
            scores.append(
                dict(
                    **key,
                    bucket=bucket,
                    n=len(part),
                    complete=part.complete.sum(),
                    **part[ENDPOINTS[:4]].mean().to_dict(),
                    mse_net=(part.net - part.candidate).pow(2).mean(),
                    mse_move=(part.actual - part.movement).pow(2).mean(),
                )
            )
        primary = (
            key["start"] == 2005
            and key["group"] in PRIMARY
            and key["segment"] == "standard"
        )
        periods = dates.to_period("Q").unique()
        block = by_quarter(rows, "signal", FIELDS[:6], periods)
        trades = []
        for policy, case in [("candidate", "normal"), ("candidate", "joint")] + (
            [("four", "normal")] if primary else []
        ):
            rec, d, _, _ = replay(key, policy, case, t, p, dates)
            if policy == "four":
                g = ref[
                    (ref.policy == "four")
                    & (ref.group == key["group"])
                    & (ref.start == 2005)
                    & (ref.segment == "standard")
                    & (ref.case == "normal")
                ]
                np.testing.assert_allclose(
                    rec["profit"], g.profit.item(), atol=1e-7, rtol=0
                )
            accounts.append(rec)
            a = by_quarter(d, "date", ["ret", "gross"], periods)
            trades.append(rec["trades"])
            if policy == "four":
                block["control"], block["gross_control"] = a.ret, a.gross
            elif case == "normal":
                block["normal"], block["gross"] = a.ret, a.gross
            else:
                block["delayed"] = a.ret
        if primary:
            counts[key["group"]] = [trades[0], trades[1], min(trades[0], trades[2])]
            blocks.append(block.assign(group=key["group"], quarter=periods.astype(str)))
    table = pd.concat(blocks, ignore_index=True)
    i = inference(table, counts)
    for k, v in dict(
        regime_accounts=pd.DataFrame(accounts),
        regime_scores=pd.DataFrame(scores),
        blocks=table,
        intervals=i,
    ).items():
        save(k, v, verify)
    print(i.groupby("endpoint")[["passed", "adverse"]].sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
