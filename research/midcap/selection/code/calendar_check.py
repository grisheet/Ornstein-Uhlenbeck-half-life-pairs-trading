"""Does a prior approval signal a favorable window for later trades? See CALENDAR.md."""

import numpy as np
import pandas as pd
from accounts import account, open_data
from bands import OUT
from inference import sums

BOOKS = ["rank", "large", "lower", "small"]
PERIODS = {"first": (2005, 2014), "decision": (2015, 2024), "full": (2005, 2024)}


def opening_days(frame):
    # This lookup may inspect the full history for efficiency. The strict inequality
    # below makes every flag depend only on the available prefix of its quarter.
    use = frame.book.eq("rank") & frame.kind.eq("ou") & frame.chosen
    return frame[use].groupby("quarter").signal.min()


def flags(frame, openings):
    return frame.signal.gt(frame.quarter.map(openings))


def session_match(frame, dates):
    # Count the elapsed session, with the first day of the quarter at offset zero.
    offset = dates.get_indexer(frame.signal) - dates.get_indexer(frame.quarter)
    assert (offset >= 0).all()
    opportunities = frame.assign(offset=offset).loc[frame.filled]
    marked = opportunities.loc[opportunities.chosen]
    comparison = opportunities.loc[~opportunities.chosen].groupby("offset").net.mean()
    control = marked.offset.map(comparison)
    return dict(
        flagged_filled=len(marked),
        flagged_mean=marked.net.mean(),
        unflagged_mean=opportunities.loc[~opportunities.chosen].net.mean(),
        unmatched=int(control.isna().sum()),
        matched_flagged=marked.loc[control.notna(), "net"].mean(),
        matched_control=control.mean(),
        matched_change=(marked.net - control).mean(),
    )


def ranges(traces):
    # Both comparison portfolios are observed on precisely the same dates.
    x = pd.DataFrame(traces)[BOOKS]
    assert not x.isna().any().any() and x.index.is_unique
    daily = pd.DataFrame(dict(midcap=x["rank"], others=x[BOOKS[1:]].mean(axis=1)))
    periods = x.index.to_period("Q")
    m = daily.assign(days=1).groupby(periods).sum()
    assert len(m) == 40
    q = (1 + daily).groupby(periods).prod() - 1
    rows = []
    for block in (4, 8):
        s = sums(m.to_numpy(), block, np.random.default_rng(13197 + block), n=30000)
        for j, name in enumerate(daily):
            annual = s[:, j] * 252 / s[:, -1]
            lower, upper = np.quantile(annual, [0.0125, 0.9875])
            total = (1 + daily[name]).prod() - 1
            rest = (1 + total) / (1 + q[name]) - 1
            rows.append(
                dict(
                    portfolio=name,
                    quarters_per_block=block,
                    total=total,
                    annual=252 * daily[name].mean(),
                    adjusted_low=lower,
                    adjusted_high=upper,
                    lowest_after_omission=rest.min(),
                    omit_for_low=str(rest.idxmin()),
                    highest_after_omission=rest.max(),
                    omit_for_high=str(rest.idxmax()),
                )
            )
    return rows


def run():
    ev, cal, marks = open_data()
    triggers = opening_days(ev)
    summary, detail = [], []
    traces = {}
    for label, (first, last) in PERIODS.items():
        for book in BOOKS:
            ix = pd.DatetimeIndex(
                cal.loc[cal.book.eq(book) & cal.date.dt.year.between(first, last), "date"]
            )
            assert ix.is_unique and ix.is_monotonic_increasing
            original = ev.loc[
                ev.kind.eq("ou") & ev.book.eq(book) & ev.signal.dt.year.between(first, last)
            ]
            f = original.sort_values(["signal", "rank"]).reset_index(drop=True)
            f["chosen"] = flags(f, triggers)
            assert (f.signal.dt.to_period("Q") == f.quarter.dt.to_period("Q")).all()
            paths = marks[f.eid.to_numpy()]
            rec = dict(
                window=label,
                group=book,
                quarters=f.loc[f.chosen, "quarter"].nunique(),
                signals=len(f),
                flagged=f.chosen.sum(),
                **session_match(f, ix),
            )
            for rule in ["new", "double", "late"]:
                r, t, a, _ = account(f, ix, paths, rule)
                assert (t.signal > t.quarter.map(triggers)).all()
                np.testing.assert_allclose(t.net_dollars.sum(), a["total"], atol=1.0e-12)
                series = pd.Series(r, index=ix)
                if rule == "new":
                    if label == "decision":
                        traces[book] = series
                    rec.update(
                        trades=a["trades"],
                        wins=a["wins"],
                        missing_exit=a["missing_exit"],
                        unfilled=a["unfilled"],
                        denied=a["denied_cap"],
                        avg_gross=a["avg_gross"],
                        drawdown=a["drawdown"],
                    )
                    if label == "full":
                        for period, returns in series.groupby(ix.to_period("Q")):
                            d = returns.index[0]
                            batch = f.loc[f.quarter.eq(d)]
                            chosen = batch.loc[batch.chosen]
                            detail.append(
                                dict(
                                    group=book,
                                    quarter=d,
                                    trigger=triggers.get(d),
                                    first_later_signal=chosen.signal.min(),
                                    opportunities=len(batch),
                                    flagged=len(chosen),
                                    trades=t.quarter.eq(d).sum(),
                                    total=(1 + returns).prod() - 1,
                                )
                            )
                rec["standard" if rule == "new" else rule] = a["total"]
            summary.append(rec)
    result = pd.DataFrame(summary)
    for rule in ["standard", "double", "late"]:
        tab = result.pivot(index="group", columns="window", values=rule)
        np.testing.assert_allclose(
            (1 + tab["first"]) * (1 + tab["decision"]), 1 + tab["full"], atol=1.0e-10
        )
    assert len(detail) == 320
    result.to_csv(OUT / "calendar_test.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "calendar_quarters.csv", index=False)
    b = pd.DataFrame(ranges(traces))
    b.to_csv(OUT / "calendar_intervals.csv", index=False)
    print("Evaluated later signals in", len(detail), "size-group quarters.")


if __name__ == "__main__":
    run()
