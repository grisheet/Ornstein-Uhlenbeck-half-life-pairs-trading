"""Account for every dollar of the combined result using the realized daily allocations."""

from dataclasses import replace
import numpy as np
import pandas as pd
from study import OUT, Fills, load, scenario


def combine(a, b):
    assert a.fills.book.days.equals(b.fills.book.days)
    daily = (a.daily + b.daily) / 2
    start = np.r_[1.0, (1 + daily).cumprod()[:-1]]
    return start, (1 + daily).prod() - 1


def split(acct, start, case):
    f = acct.fills
    balance = np.r_[1.0, (1 + acct.daily).cumprod()[:-1]]
    scale = 10000 * start / (2 * balance)
    ix = f.book.at[:, None] + np.arange(1, 23)
    weights = acct.sizes[:, None] * scale[ix]
    post = np.arange(1, 23)[None, :] > f.trigger_day[:, None]
    assert np.isfinite(weights).all()
    for how in ("target", "stop", "timeout", "gap"):
        used = (acct.sizes > 0) & (f.reason == how)
        w = weights[used]
        gross = w * f.gross[used]
        wait = gross[post[used]].sum() if how != "gap" else 0.0
        fees = (w * f.fees[used]).sum() * acct.fee
        carry = (w * f.carry[used]).sum() * acct.borrow
        yield dict(
            group=f.book.name,
            case=case,
            reason=how,
            trades=int(used.sum()),
            wins=int((used & (acct.net > 0)).sum()),
            through_signal=gross.sum() - wait,
            wait=wait,
            fees=fees,
            borrow=carry,
            net=gross.sum() - fees - carry,
        )


def combine_deadlines(books, predictions, key, case):
    out = []
    for b in books:
        t = predictions.loc[b.signals.eid]
        assert np.array_equal(t.index, b.signals.eid)
        if key == "fixed10":
            limit = np.full(len(t), 10)
        else:
            cols = ["touch_" + key + str(h) for h in (5, 10)]
            limit = np.where(t[cols[0]].ge(0.4), 5, np.where(t[cols[1]].ge(0.4), 10, 20))
        if key == "learned":
            np.testing.assert_array_equal(limit, b.signals.deadline)
        new = replace(b, signals=b.signals.assign(deadline=limit))
        out.append(
            Fills(new).schedule() if case == "standard" else Fills(new, 2, 2).schedule(20, 4)
        )
    return out


def run():
    data = load()
    books = [data[k] for k in ("band1", "band2")]
    a, b = map(scenario, books)
    daily = pd.read_csv(OUT / "combined.csv.gz", float_precision="round_trip")
    rows, totals = [], []
    for key in a:
        start, value = combine(a[key], b[key])
        if key + "_r" in daily:
            np.testing.assert_allclose((1 + daily[key + "_r"]).prod() - 1, value, atol=1e-12)
        attribution = [row for s in (a[key], b[key]) for row in split(s, start, key)]
        np.testing.assert_allclose(
            sum(row["net"] for row in attribution), 10000 * value, atol=1e-8, rtol=1e-11
        )
        rows.extend(attribution)
        totals.append(
            dict(
                case=key,
                method="original",
                trades=sum(r["trades"] for r in attribution),
                total=value,
                end_dollars=(1 + value) * 10000,
            )
        )
    pred = pd.read_csv(OUT / "passage.csv.gz", float_precision="round_trip").set_index("eid")
    for case in ("standard", "joint"):
        for key in ("learned", "ou", "normal", "student", "fixed10"):
            x, y = combine_deadlines(books, pred, key, case)
            for original, new in ((a[case], x), (b[case], y)):
                assert np.array_equal(original.sizes > 0, new.sizes > 0)
                if key == "learned":
                    np.testing.assert_allclose(new.daily, original.daily, atol=1e-12)
            _, value = combine(x, y)
            totals.append(
                dict(
                    case=case,
                    method=key,
                    trades=x.stats["trades"] + y.stats["trades"],
                    total=value,
                    end_dollars=(1 + value) * 10000,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "attribution.csv", index=False)
    pd.DataFrame(totals).to_csv(OUT / "combined_totals.csv", index=False)
    print("Reconciled all combined account changes.")


if __name__ == "__main__":
    run()
