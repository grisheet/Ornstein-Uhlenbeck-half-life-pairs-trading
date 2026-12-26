"""Diagnostic concentration by date, trade, and position. No re-selection."""

import pandas as pd
from bands import OUT


def run():
    past = pd.read_csv(OUT / "past_replay.csv.gz", parse_dates=["entry"])
    stats = []
    for (source, block), rows in past.query("fee==10 & status=='verified'").groupby(
        ["source", "block"]
    ):
        for key in ["entry_open", "both_open", "open_stress"]:
            difference = rows[key] - rows.close
            best = difference.idxmax()
            month = difference.groupby(rows.entry.dt.strftime("%Y-%m")).sum()
            stats.append(
                dict(
                    source=source,
                    start=block,
                    method=key,
                    count=len(rows),
                    close=rows.close.sum(),
                    replay=rows[key].sum(),
                    delta=difference.sum(),
                    best_pair=rows.loc[best, "pair"],
                    best_date=rows.loc[best, "entry"],
                    best_change=difference.loc[best],
                    excluding_largest=difference.drop(best).sum(),
                    best_month=month.idxmax(),
                    month_change=month.max(),
                    excluding_top_month=month.sum() - month.max(),
                    median_change_per_gross=(difference / rows["size"]).median(),
                )
            )
    pd.DataFrame(stats).to_csv(OUT / "opening_influence.csv", index=False)
    a = pd.read_csv(
        OUT / "scored_events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["signal", "quarter"],
    )
    f = a.loc[a.book.eq("rank") & a.kind.eq("ou") & (a.signal.dt.year >= 2015)].copy()
    f["pair"] = f.id_a + "/" + f.id_b

    def calculate(g):
        return {
            "signals": len(g),
            "trades": int(g.chosen.sum()),
            "old": int(g.accept.sum()),
            "both": int((g.chosen & g.accept).sum()),
            "n_days": g.loc[g.chosen, "signal"].nunique(),
            "net_chosen": g.loc[g.chosen, "net"].mean(),
            "net_all": g.net.mean(),
            "expected_chosen": g.loc[g.chosen, "expected_net"].mean(),
        }

    q = pd.DataFrame([dict(quarter=s, **calculate(g)) for s, g in f.groupby("quarter")])
    q.to_csv(OUT / "counts_by_quarter.csv", index=False)
    n = q.trades.sum()
    # Exact expectation of an equal-count, within-quarter draw, with no Monte Carlo noise.
    expected = (q.net_all * q.trades).sum() / n
    accepted = f.loc[f.chosen, "net"].mean()
    global_mean = f.net.mean()
    detail = dict(
        actual=accepted,
        matched_random_expectation=expected,
        all_mean=global_mean,
        timing_composition=expected - global_mean,
        within_quarter=accepted - expected,
        total_difference=accepted - global_mean,
        days=f.loc[f.chosen, "signal"].nunique(),
        quarters=(q.trades > 0).sum(),
        available_quarters=len(q),
        prior_and_new=(f.chosen & f.accept).sum(),
    )
    pd.DataFrame([detail]).to_csv(OUT / "selection_attribution.csv", index=False)
    assert (
        abs(detail["timing_composition"] + detail["within_quarter"] - detail["total_difference"])
        < 1e-12
    )
    # Convenient stand-alone ledger for both periods, sized independently in each decade.
    from accounts import account, cohort, open_data

    e, c, paths = open_data()
    ledger = []
    for key in ["decision", "first"]:
        x, ix = cohort(e, c, key, "ou")
        _, orders, _, _ = account(x, ix, paths[x.eid.to_numpy()], "new")
        fields = ["eid", "mean_gain", "mean_loss", "base_prob", "win_prob", "breakeven", "accept"]
        t = orders.merge(x[fields], on="eid", validate="one_to_one").assign(group=key)
        ledger.append(t)
    df = pd.concat(ledger, ignore_index=True)
    for col in [
        "notional",
        "account_before_order",
        "gross_dollars",
        "fees_dollars",
        "borrow_dollars",
        "net_dollars",
    ]:
        df[col] *= 10000
    df.rename(columns={"accept": "approved_by_previous_filter"}).to_csv(
        OUT / "trades_on_10000.csv", index=False
    )


if __name__ == "__main__":
    run()
