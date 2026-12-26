"""Execution sensitivity of the fixed four-session accounts in Study 08."""

from pathlib import Path
import argparse
import itertools
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT.parent / "transfer"
sys.path.insert(0, str(TRANSFER))
from core import require, digest, ERAS  # noqa:E402
from prediction import load, annual  # noqa:E402
from calendar_test import late_sample, apply  # noqa:E402
from clockbook import CASES, stream, compare  # noqa:E402
from transfer_run import subset  # noqa:E402

REF = ROOT / "reference"
RUN = ROOT / "runs"
CAPITAL = 100000.0
DRAWS = 50000
FILLED = ("filled", "gap")


def assess(tape, n, width):
    q = tape.groupby(tape.date.dt.to_period("Q")).ret.sum().to_numpy()
    require(
        q.size == 80 and np.isfinite(q).all() and width in (4, 8),
        "Invalid quarter series",
    )
    block = sum(np.roll(q, -j) for j in range(width))
    idx = np.random.default_rng(9300 + width).integers(0, 80, (DRAWS, 80 // width))
    draws = block[idx].sum(1) / 20
    tail = 0.05 / (2 * 16)
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return dict(
        width=width,
        draws=DRAWS,
        trades=n,
        annual=q.sum() / 20,
        low=lo,
        high=hi,
        passed=n >= 30 and lo > 0,
    )


def concentrations(trades):
    days = (
        trades.groupby("fill_date")
        .net.sum()
        .sort_values(ascending=False, kind="stable")
    )
    net = days.sum()
    require(len(days) >= 5, "Insufficient entry dates")
    required = (
        0
        if net <= 0
        else int(np.flatnonzero(days.cumsum().to_numpy() >= net - 1.0e-8)[0]) + 1
    )
    retained = net - np.fromiter(
        (sum(t) for t in itertools.combinations(days, 3)), float
    )
    return days, dict(
        dates=len(days),
        required=required,
        top3_trades=(net - trades.net.nlargest(3).sum()) / CAPITAL,
        triples=len(retained),
        nonpositive=(retained <= 1.0e-8).sum(),
        min_fixed=retained.min() / CAPITAL,
        median_fixed=np.median(retained) / CAPITAL,
        max_fixed=retained.max() / CAPITAL,
    )


def attribution(t, marks, case):
    costs = CASES[case]
    lag = costs.lag
    rows = []
    for tr in t.itertuples():
        series = marks[tr.index]
        px = series[lag, 2:]
        shares = np.array([tr.qty_long, -tr.qty_short])
        legs = shares * px
        entry = costs.charge(legs)
        move = np.zeros((4, 2))
        loan = 0.0
        basis = False
        gap = False
        for j in range(4):
            r = series[lag + j + 1]
            good = np.isfinite(r[:2]) & (r[:2] > -1) & np.isfinite(r[2:]) & (r[2:] > 0)
            loan -= legs[1] * costs.loan / 252
            change = np.where(good, r[:2], [-0.30, 0.30])
            move[j] = legs * change
            legs += move[j]
            if not good.all():
                gap = True
                break
            basis |= bool((abs(r[2:] / (legs / shares) - 1) > 0.01).any())
        exit_fee = costs.charge(legs)
        net = move.sum() - entry - exit_fee - loan
        require(gap == (tr.status == "gap"), "Gap handling changed")
        np.testing.assert_allclose(
            [net, loan, entry + exit_fee],
            [tr.net, tr.borrow, tr.fee],
            rtol=0,
            atol=1e-7,
        )
        rows.append(
            dict(
                long_pnl=move[:, 0].sum(),
                short_pnl=move[:, 1].sum(),
                entry_fee=entry,
                exit_fee=exit_fee,
                loan=loan,
                shares=2 * abs(shares).sum(),
                gaps=int(gap),
                basis=int(basis),
                under10=int(px.min() < 10),
                under10_net=net if px.min() < 10 else 0.0,
                **{f"day{j + 1}": v for j, v in enumerate(move.sum(axis=1))},
            )
        )
    return pd.DataFrame(rows).sum().to_dict()


def replay(q, dates, path, case, mask=None):
    if mask is not None:
        # A fill-time failure on one leg cancels both. T-0 variables remain unchanged.
        path = path.copy()
        path[mask, CASES[case].lag, 3] = np.nan
    d, o = stream(q, dates, path, case, holding=4)
    compare(q, dates, path, d, o, case, 4, False)
    t = o[o.status.isin(FILLED)]
    np.testing.assert_allclose(t.net.sum(), d.nav.iat[-1] - CAPITAL, rtol=0, atol=1e-7)
    return d, t, int(o.status.eq("canceled").sum())


def study(key, q, dates, path, controls, output):
    case = key["scenario"]
    lag = CASES[case].lag
    when = dates[dates.get_indexer(q.signal) + lag]
    prices = path[:, lag, 2:]
    d, t, n = replay(q, dates, path, case)
    baseline = controls.loc[
        key["window"], key["start"], "base" if case == "normal" else "joint"
    ]
    np.testing.assert_allclose(
        [len(t), t.net.sum(), n],
        [baseline.trades, baseline.profit, baseline.canceled],
        atol=1e-7,
        rtol=0,
    )
    days, conc = concentrations(t)
    attribution_data = attribution(t, path, case)
    net = t.net.sum()
    turnover = t.turnover.sum()
    shares = attribution_data["shares"]
    output["summary"].append(
        dict(
            **key,
            trades=len(t),
            profit=net,
            total=net / CAPITAL,
            turnover=turnover,
            extra_bps=1e4 * net / turnover,
            extra_cents=100 * net / shares,
            one_cent=(net - 0.01 * shares) / CAPITAL,
            **attribution_data,
            **conc,
        )
    )
    for width in [4, 8]:
        output["intervals"].append(dict(**key, **assess(d, len(t), width)))

    def stress(mask):
        new, filled, canceled = replay(q, dates, path, case, mask)
        orig = t[t["index"].isin(np.flatnonzero(mask))]
        return dict(
            missed=len(orig),
            fixed=(net - orig.net.sum()) / CAPITAL,
            replayed=new.nav.iat[-1] / CAPITAL - 1,
            trades=len(filled),
            canceled=canceled,
            drawdown=(new.nav / new.nav.cummax() - 1).min(),
        )

    masks = {f"best_{k}": when.isin(days.index[:k]) for k in [1, 3, 5]}
    for price in [5, 10]:
        masks[f"short_under_{price}"] = prices[:, 1] < price
        masks[f"either_under_{price}"] = prices.min(axis=1) < price
    if key["start"] == 2005:
        masks["window_2008"] = (when >= "2008-09-19") & (when <= "2008-10-08")
    for name, mask in masks.items():
        output["scenarios"].append(dict(**key, omission=name, **stress(mask)))
    for rank, (day, pnl) in enumerate(days.items(), 1):
        output["omissions"].append(
            dict(**key, rank=rank, date=str(day.date()), pnl=pnl, **stress(when == day))
        )


def run(verify):
    require(
        digest(ROOT / "PLAN.md") == (ROOT / "PLAN.sha256").read_text().split()[0],
        "Plan changed",
    )
    f, p, d = load()
    t, _, models = annual(f, p, d)
    late, m = late_sample(d)
    controls = pd.read_csv(TRANSFER / "reference/calendar_accounts.csv")
    controls = controls[controls.group == "bridge"].set_index(
        ["segment", "start", "rule"]
    )
    output = {k: [] for k in ["summary", "intervals", "scenarios", "omissions"]}
    for window, events, path in [("standard", t, p), ("late", apply(late, models), m)]:
        for start in ERAS:
            q = subset(events, "bridge", start)
            marks = path[q.index]
            q = q.reset_index(drop=True)
            dates = d[(d.year >= start) & (d.year < start + 20)]
            for scenario in ["normal", "joint"]:
                key = dict(window=window, start=start, scenario=scenario)
                study(key, q, dates, marks, controls, output)
                s = output["summary"][-1]
                print(
                    window,
                    start,
                    scenario,
                    "dates",
                    s["dates"],
                    "net",
                    round(s["profit"], 2),
                    "erase",
                    s["required"],
                    flush=True,
                )
    RUN.mkdir(exist_ok=True)
    for name, rows in output.items():
        file = RUN / (name + ".csv")
        pd.DataFrame(rows).to_csv(file, index=False)
        if verify:
            pd.testing.assert_frame_equal(
                pd.read_csv(file), pd.read_csv(REF / file.name), rtol=1e-8, atol=1e-10
            )
    (RUN / "manifest.json").write_text(
        json.dumps(
            {
                str(file.relative_to(ROOT.parent)): digest(file)
                for file in [
                    ROOT / "PLAN.md",
                    TRANSFER / "inputs/hashes.json",
                    TRANSFER / "inputs/late_hashes.json",
                    TRANSFER / "reference/calendar_accounts.csv",
                    *sorted(RUN.glob("*.csv")),
                    *sorted(ROOT.glob("*.py")),
                ]
            },
            indent=2,
        )
    )
    print(
        "Checked",
        len(output["omissions"]),
        "individual entry dates and",
        len(output["scenarios"]),
        "scenarios.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
