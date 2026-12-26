"""Whole-account results, controls and removal checks. Different periods never share capital."""

from dataclasses import replace
import numpy as np
import pandas as pd
from policy import IN, OUT, GZIP, as_book, inputs
from engine import OPTIONS, Fills

NAMES = ["rank", "cross", "prior", "fund", "recent"]
LEGACY = ["rank", "fund", "recent"]


def books():
    t, p, ix = inputs()
    z = pd.read_csv(
        OUT / "forecasts.csv.gz",
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    assert np.array_equal(z.eid, t.eid)
    ref = pd.read_csv(IN / "previous.csv").set_index("eid")
    z = z.join(
        ref.rename(columns={"direct_approval": "old_yes", "deadline": "old_limit"}), on="eid"
    )
    for name in NAMES:
        key = "rank" if name == "prior" else name
        a = ix[key]
        if name == "rank":
            a = a[a.year >= 2005]
        if name == "prior":
            a = a[(a.year >= 1985) & (a.year <= 2004)]
        use = z[z.book.eq(key) & z.primary & z.signal.isin(a)].sort_values(["signal", "rank"])
        assert use.score0.notna().all() and (use.direct_approval == (use.score0 > 0)).all()
        if name in LEGACY:
            assert use.old_yes.notna().all()
        yield as_book(name, a, use, p[use.eid.to_numpy()])


def variants(b):
    f = b.signals
    yield "standard", b, OPTIONS["standard"]
    for key in ("gross", "double", "late", "joint"):
        op = OPTIONS[key]
        copy = replace(b, signals=f.assign(deadline=f.late_deadline)) if op.entry == 2 else b
        yield key, copy, op
    yield "all", replace(b, signals=f.assign(direct_approval=True)), OPTIONS["standard"]
    yield "fixed", replace(b, signals=f.assign(deadline=10)), OPTIONS["standard"]
    if b.name in LEGACY:
        for key, old_entry, old_exit in [
            ("previous", True, True),
            ("exit_only", True, False),
            ("entry_only", False, True),
        ]:
            tab = f.assign(
                direct_approval=f.old_yes.astype(bool) if old_entry else f.direct_approval,
                deadline=f.old_limit.astype(int) if old_exit else f.deadline,
            )
            yield key, replace(b, signals=tab), OPTIONS["standard"]


def compare_old(b, orders):
    x = pd.read_csv(
        IN / "previous_trades.csv",
        parse_dates=["signal", "entry", "exit"],
        dtype={"id_a": str, "id_b": str},
    )
    x = x[x.group == b.name]
    cols = ["signal", "entry", "exit", "id_a", "id_b", "reason", "days", "deadline"]
    m = x.merge(orders, on=cols, how="outer", indicator=True, validate="one_to_one")
    assert m._merge.eq("both").all() and len(m) == len(x)
    for key in ["size", "net", "gross_pnl", "borrow", "fees"]:
        np.testing.assert_allclose(m[key + "_x"], m[key + "_y"], atol=1.0e-8)
    print("Confirmed previous trades", b.name, len(m), flush=True)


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


def pressure(a, case):
    b = a.fills.book
    f = b.signals
    held = a.sizes > 0
    rows = []
    for y in np.unique(b.days.year):
        select = f.signal.dt.year.eq(y).to_numpy()
        r = (1 + a.daily[b.days.year == y]).prod() - 1
        rows.append(
            dict(
                group=b.name,
                case=case,
                year=y,
                signals=select.sum(),
                trades=(select & held).sum(),
                total=r,
            )
        )
    high = max(rows, key=lambda x: x["total"])
    value = a.sizes * a.net
    best = np.where(held, value, -np.inf).argmax()

    def without(mask):
        return a.fills.schedule(a.fee, a.borrow, allow=b.active & ~mask, fast=True)

    omit = without(f.signal.dt.year.eq(high["year"]).to_numpy())
    np.testing.assert_allclose(omit, (1 + a.stats["total"]) / (1 + high["total"]) - 1, atol=1e-11)
    z, fee, code = break_even(a.fills)
    influence = dict(
        group=b.name,
        case=case,
        fee_zero=z,
        break_even_bps=fee,
        status=code,
        years=len(rows),
        positive_years=sum(row["total"] > 0 for row in rows),
        best_year=high["year"],
        without_year=omit,
        best_trade=f.eid.iloc[best] if held.any() else None,
        without_trade=without(np.arange(len(f)) == best) if held.any() else 0.0,
        signals_on_best_date=0,
        without_date=0.0,
    )
    if held.any():
        day = pd.Series(value[held], index=f.signal[held]).groupby(level=0).sum().idxmax()
        remove = f.signal.eq(day).to_numpy()
        influence.update(
            best_date=day, signals_on_best_date=(held & remove).sum(), without_date=without(remove)
        )
    return rows, influence


def stage_outcomes(b):
    f = b.signals
    for stage in (0, 5, 10):
        x = f["score" + str(stage)]
        y = {0: f.net, 5: f.extend5_net - f.net5, 10: f.net20 - f.net10}[stage]
        for cohort in ("available", "selected"):
            use = f.filled & x.notna()
            if cohort == "selected":
                use = use & b.active
                if stage == 10:
                    use = use & f.score5.gt(0)
            for pick, state in [("positive", x > 0), ("negative", x <= 0), ("both", x.notna())]:
                v = use & state
                yield dict(
                    group=b.name,
                    stage=stage,
                    cohort=cohort,
                    decision=pick,
                    n=v.sum(),
                    forecast=x[v].mean(),
                    actual=y[v].mean(),
                    mse=((x[v] - y[v]) ** 2).mean(),
                    zero_mse=(y[v] ** 2).mean(),
                    win=(y[v] > 0).mean(),
                )


def run():
    stats, ledgers, curves, annual, checks, quality, summary = [], [], [], [], [], [], []
    for b in books():
        s = {}
        d = pd.DataFrame(dict(group=b.name, date=b.days))
        for case, u, op in variants(b):
            a = Fills(u, op.entry, op.exit).schedule(op.fee, op.borrow)
            s[case] = a
            stat = dict(a.stats)
            for k in ("cancel_target", "cancel_stop"):
                assert stat.pop(k) == 0
            stats.append(dict(group=b.name, case=case, **stat))
            t = a.orders().drop(columns=["activation"])
            if case == "previous":
                compare_old(b, t)
            if case == "standard":
                assert np.array_equal(a.fills.filled, b.signals.filled)
                np.testing.assert_allclose(
                    a.net[b.signals.filled], b.signals.net[b.signals.filled], atol=1.0e-13
                )
            if case in ("standard", "joint"):
                yrs, infl = pressure(a, case)
                annual.extend(yrs)
                checks.append(infl)
            d[case] = a.daily
            d[case + "_gross"] = a.gross
            ledgers.append(t.assign(group=b.name, case=case))
        assert np.array_equal(s["standard"].sizes > 0, s["fixed"].sizes > 0)
        ratio = d.standard_gross.mean() / d.all_gross.mean()
        d["matched"] = d["all"] * ratio
        curves.append(d)
        v = s["standard"].stats
        summary.append(
            dict(
                group=b.name,
                first=b.days[0],
                last=b.days[-1],
                signals=v["signals"],
                trades=v["trades"],
                wins=v["wins"],
                exposure=v["mean_exposure"],
                drawdown=v["drawdown"],
                **{k: a.stats["total"] for k, a in s.items()},
                ratio=ratio,
                matched=(1 + d.matched).prod() - 1,
                annual_mean=v["annual"],
            )
        )
        quality.extend(stage_outcomes(b))
    for name, rows in [
        ("accounts", stats),
        ("summary", summary),
        ("years", annual),
        ("influence", checks),
        ("predictions", quality),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    t = pd.concat(ledgers, ignore_index=True)
    t.to_csv(OUT / "ledger.csv.gz", index=False, compression=GZIP)
    t[t.case == "standard"].to_csv(OUT / "trades.csv", index=False)
    pd.concat(curves).to_csv(OUT / "daily.csv.gz", index=False, compression=GZIP)
    print("Account scenarios", len(stats), "positions", len(t))


if __name__ == "__main__":
    run()
