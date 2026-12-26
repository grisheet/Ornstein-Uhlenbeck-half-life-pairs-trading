"""Signal accuracy and portfolio outcomes. The prediction time is the signal close."""

import numpy as np
import pandas as pd
from foundation import require, POLICIES, TRANSFER, GZIP, RUN
from core import label, summary, GROUPS, verify_subsets
from forecast import valid
from clockbook import stream, compare
from transfer_run import subset

PRIMARY = ("bridge", "combined")


def expected(gap, theta):
    decay = np.exp(-theta)
    ar = 1 - theta
    return gap * (1 - decay), gap * (decay - decay**5), gap * (ar - ar**5)


def losses(t, path):
    """Per-signal diagnostics. Never filter on realized outcomes for net-payoff scores."""
    mask = t.eligible.to_numpy()
    q = t[mask].reset_index(drop=True)
    p = path[mask]
    y = label(p, 4)
    theta = np.exp(q.speed)
    pre, held, ar = expected(q.gap, theta)
    ok = valid(p[:, 1:6]).all(1)
    observed = np.full((len(q), 2), np.nan)
    changes = np.log1p(p[ok, 1:6, 0]) - np.log1p(p[ok, 1:6, 1])
    observed[ok, 0] = changes[:, 0]
    observed[ok, 1] = changes[:, 1:].sum(1)
    actual = observed[:, 1]
    ou_error = (actual - held) ** 2
    error = (y - q.four) ** 2
    return pd.DataFrame(
        dict(
            signal=q.signal,
            n=1,
            complete=ok.astype(int),
            half=np.log(2) / theta,
            net=y,
            one=q.one,
            four=q.four,
            reduced=q.reduced,
            mse_one=(y - q.one) ** 2,
            mse_four=error,
            mse_reduced=(y - q.reduced) ** 2,
            gain_one=(y - q.one) ** 2 - error,
            gain_reduced=(y - q.reduced) ** 2 - error,
            pre_expected=pre.where(ok),
            pre_observed=observed[:, 0],
            expected=held.where(ok),
            observed=actual,
            discrete=ar.where(ok),
            mse_zero=actual**2,
            mse_ou=ou_error,
            gain_ou=actual**2 - ou_error,
            gain_discrete=actual**2 - (actual - ar) ** 2,
        )
    )


def report_scores(key, t, rows):
    for name, g in [
        ("all", rows),
        ("2–10", rows[rows.half <= 10]),
        ("10–20", rows[rows.half.gt(10) & rows.half.le(20)]),
        ("20–60", rows[rows.half.gt(20)]),
    ]:
        if name != "all" and g.empty:
            continue
        stats = g.drop(columns=["signal", "n", "complete"]).mean().to_dict()
        yield dict(
            **key,
            band=name,
            signals=len(t) if name == "all" else len(g),
            scored=len(g),
            complete=g.complete.sum(),
            **stats,
        )


def by_quarter(frame, dcol, fields, periods):
    block = frame[fields].groupby(frame[dcol].dt.to_period("Q")).sum()
    require(block.index.isin(periods).all(), "Dates outside test")
    return block.reindex(periods, fill_value=0)


def replay(key, policy, case, t, p, clock):
    all_pairs = policy in ["rolling", "all_ou"]
    q = t.assign(full=1.0 if all_pairs else t[policy])
    d, ledger = stream(q, clock, p, case, 4, all_pairs)
    compare(q, clock, p, d, ledger, case, 4, all_pairs)
    stats = summary(d, ledger)
    net = stats["spread"] + stats["common"] - stats["fees"] - stats["borrow"]
    np.testing.assert_allclose(net, stats["profit"], atol=1e-7, rtol=0)
    require(len(ledger) == (q.eligible & q.full.gt(0)).sum(), "Lost approvals")
    annual = (1 + d.ret).groupby(d.date.dt.year).prod() - 1
    best = annual.idxmax()
    other_years = annual.drop(index=best)
    record = dict(
        **key,
        policy=policy,
        case=case,
        signals=len(q),
        scored=int(q.eligible.sum()),
        sessions=len(d),
        subsets=verify_subsets(ledger, q, p, clock),
        turnover=ledger.turnover.sum(),
        positive_years=annual.gt(0).sum(),
        best_year=best,
        without_best=(1 + other_years).prod() - 1,
        **stats,
    )
    years = [
        dict(**key, policy=policy, case=case, year=yr, total=net)
        for yr, net in annual.items()
    ]
    return record, d, ledger, years


def legacy_checks(accounts):
    old = pd.read_csv(TRANSFER / "reference/calendar_accounts.csv")
    old = old[old.rule.isin(["base", "joint", "all"])].copy()
    old["case"] = np.where(old.rule.eq("joint"), "joint", "normal")
    old["policy"] = np.where(old.rule.eq("all"), "all_ou", "one")
    key = ["segment", "group", "start", "policy", "case"]
    old = old.set_index(key)
    new = accounts.set_index(key).loc[old.index]
    require(len(old) == 48 and new.index.is_unique, "Control accounts")
    cols = [
        "signals",
        "scored",
        "trades",
        "declined",
        "canceled",
        "gaps",
        "basis_flags",
        "active",
        "wins",
    ]
    np.testing.assert_array_equal(new[cols], old[cols])
    cols = [
        "total",
        "exposure",
        "profit",
        "turnover",
        "spread",
        "common",
        "fees",
        "borrow",
        "drawdown",
    ]
    np.testing.assert_allclose(new[cols], old[cols], rtol=0, atol=1e-7)


def experiment(sets, dates, starts, outputs, save_orders=False):
    for start in starts:
        clock = dates[(dates.year >= start) & (dates.year < start + 20)]
        periods = clock.to_period("Q").unique()
        for segment in ["standard", "late"]:
            for group in ["fund"] if start == 2025 else GROUPS:
                print(start, segment, group, flush=True)
                key = dict(start=start, segment=segment, group=group)
                primary = start == 2005 and segment == "standard" and group in PRIMARY
                samples = {}
                for kind, (t, p) in sets.items():
                    q = subset(t[t.window.eq(segment)], group, start)
                    samples[kind] = (q.reset_index(drop=True), p[q.index])
                ou, op = samples["ou"]
                rows = losses(ou, op)
                outputs["scores"].extend(report_scores(key, ou, rows))
                blocks = by_quarter(
                    rows,
                    "signal",
                    ["n", "complete", "gain_one", "gain_reduced", "gain_ou"],
                    periods,
                )
                for policy in POLICIES:
                    q, p = samples["rolling" if policy == "rolling" else "ou"]
                    for case in ["normal", "joint"]:
                        rec, d, ledger, annual = replay(key, policy, case, q, p, clock)
                        outputs["accounts"].append(rec)
                        outputs["years"].extend(annual)
                        if primary and (case == "normal" or policy == "four"):
                            tag = policy if case == "normal" else "joint"
                            chunk = by_quarter(d, "date", ["ret", "gross"], periods)
                            blocks[tag] = chunk.ret
                            blocks[tag + "_gross"] = chunk.gross
                        if save_orders:
                            file = (
                                RUN
                                / f"orders/{start}_{segment}_{group}_{policy}_{case}.csv.gz"
                            )
                            ledger.to_csv(file, index=False, compression=GZIP)
                if primary:
                    outputs["quarters"].extend(
                        blocks.assign(group=group, quarter=periods.astype(str)).to_dict(
                            "records"
                        )
                    )
