"""Perturb one year of training at a time, preserving every test path and decision date."""

from dataclasses import replace
import numpy as np
import pandas as pd
from policy import OUT, inputs, labels, annual
from accounts import books
from short import additional
from engine import Fills


def case(b, formal):
    if formal:
        b = replace(b, signals=b.signals.assign(deadline=4), timed=True)
    return Fills(b).schedule()


def run():
    t, p, cal = inputs()
    y = labels(t, p, cal)
    original = {b.name: b for b in books() if b.name in ("rank", "cross")}
    base = {}
    votes = {}
    rows = []
    for year in [None, *range(1970, 2025)]:
        events, windows, models = annual(t, p, cal["rank"], y, omit=year, delayed=False)
        samples = {}
        for name, b in original.items():
            f = events.loc[b.signals.eid].reset_index(drop=True)
            if year is None:
                np.testing.assert_array_equal(f.deadline, b.signals.deadline)
                np.testing.assert_array_equal(f.direct_approval, b.active)
            samples[name] = replace(b, signals=f)
        for b in additional(models, original["rank"].days):
            samples[b.name] = b
        outcomes = {}
        for name, b in samples.items():
            a = case(b, name in ("upper", "lower"))
            outcomes[name] = a
            if year is None:
                base[name] = a
                votes[name] = np.zeros(len(b.signals), int)
                continue
            old = base[name]
            original_b = old.fills.book
            np.testing.assert_array_equal(original_b.signals.eid, b.signals.eid)
            before = b.signals.signal.dt.year.le(year).to_numpy()
            assert np.array_equal(b.active[before], original_b.active[before])
            assert np.array_equal(a.fills.end[before], old.fills.end[before])
            switch = b.active != original_b.active
            votes[name] += switch
            common = (a.sizes > 0) & (old.sizes > 0)
            rows.append(
                dict(
                    omitted=year,
                    group=name,
                    changed=int(switch.sum()),
                    shared=int(common.sum()),
                    changed_exit=int((common & (old.fills.end != a.fills.end)).sum()),
                    trades=a.stats["trades"],
                    total=a.stats["total"],
                    base=old.stats["total"],
                    fallback=int(windows.default.sum()),
                )
            )
        value = (1 + (outcomes["upper"].daily + outcomes["lower"].daily) / 2).prod() - 1
        if year is None:
            original_total = value
        else:
            rows.append(
                dict(
                    omitted=year,
                    group="combined",
                    total=value,
                    base=original_total,
                    **{
                        k: rows[-1][k] + rows[-2][k]
                        for k in ("changed", "shared", "changed_exit", "trades")
                    },
                )
            )
        if year is None or year % 5 == 0:
            print("Training omission", year, flush=True)
    table = pd.DataFrame(rows)
    refs = pd.read_csv(OUT / "summary.csv").set_index("group")
    short = pd.read_csv(OUT / "short_summary.csv").set_index("group")
    summary = []
    for name, g in table.groupby("group"):
        changed = np.r_[votes["upper"], votes["lower"]] if name == "combined" else votes[name]
        expected = (refs if name in original else short).loc[name, "standard"]
        np.testing.assert_allclose(g.base, expected, atol=1e-11)
        summary.append(
            dict(
                group=name,
                signals=len(changed),
                sensitive=int((changed > 0).sum()),
                mean_changed=g.changed.mean(),
                max_changed=g.changed.max(),
                max_exit_change=g.changed_exit.max(),
                trials=len(g),
                positive=(g.total > 0).sum(),
                original=expected,
                lowest=g.total.min(),
                median=g.total.median(),
                highest=g.total.max(),
            )
        )
    table.to_csv(OUT / "training_years.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "training_stability.csv", index=False)


if __name__ == "__main__":
    run()
