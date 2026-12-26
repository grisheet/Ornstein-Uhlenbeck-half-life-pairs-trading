"""Post-study attribution. No trade is reselected, repriced or replaced."""

import numpy as np
import pandas as pd

from inference import sums
from signals import OUT


def estimate_errors():
    # 'timing' uses the candidate deadline for all available signals. Isolate
    # the economics of the forecast on fills, including the ones screened out.
    orders = pd.read_csv(OUT / "all_trades.csv.gz", parse_dates=["signal"])
    actual = orders[orders.rule.eq("candidate")].set_index("eid")
    allfills = orders[orders.rule.eq("timing")].set_index("eid")
    selected = allfills.loc[allfills.est_net > 0]
    # The predeclared portfolio limit was never binding on these signals.
    np.testing.assert_array_equal(selected.index, actual.index)
    for field in ["net_return_on_gross", "est_net", "deadline"]:
        np.testing.assert_allclose(selected[field], actual[field], atol=1.0e-12)
    days = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
    rows, uncertainty = [], []
    for sample, frame in allfills.groupby("sample"):
        cal = pd.DatetimeIndex(days.loc[days["sample"].eq(sample), "date"])
        subsets = {
            "accepted": frame[frame.est_net > 0],
            "declined": frame[frame.est_net <= 0],
            "all": frame,
        }
        for subset, z in subsets.items():
            guess = z.est_net.to_numpy()
            outcome = z.net_return_on_gross.to_numpy()
            rows.append(
                dict(
                    sample=sample,
                    group=subset,
                    n=len(z),
                    predicted=guess.mean(),
                    observed=outcome.mean(),
                    bias=(guess - outcome).mean(),
                    rmse=np.sqrt(np.mean((guess - outcome) ** 2)),
                    rmse_zero=np.sqrt(np.mean(outcome**2)),
                    win_rate=np.mean(outcome > 0),
                    gross=z.gross_return_on_gross.mean(),
                    fees=z.fees_return_on_gross.mean(),
                    borrow=z.borrow_return_on_gross.mean(),
                )
            )
        if sample != "main":
            continue
        # Descriptive intervals for a diagnosis chosen after the primary test.
        # Resample dates rather than assuming that every pair is independent.
        daily = []
        for g in ["accepted", "declined"]:
            z = subsets[g]
            a = pd.DataFrame(
                {
                    "signal": z.signal,
                    "n": 1.0,
                    "net": z.net_return_on_gross,
                    "error": z.est_net - z.net_return_on_gross,
                }
            )
            daily.append(a.groupby("signal").sum().reindex(cal, fill_value=0.0).to_numpy())
        x = np.column_stack(daily)

        def quantities(a):
            assert np.all(a[:, 0] > 0) and np.all(a[:, 3] > 0)
            return np.column_stack(
                [a[:, 1] / a[:, 0], a[:, 2] / a[:, 0], a[:, 1] / a[:, 0] - a[:, 4] / a[:, 3]]
            )

        point = quantities(x.sum(axis=0, keepdims=True))[0]
        for k in [63, 252, 504]:
            draws = quantities(sums(x, k, np.random.default_rng(10101 + k)))
            for j, claim in enumerate(
                ["accepted_net", "forecast_minus_result", "accepted_minus_declined"]
            ):
                lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
                uncertainty.append(
                    dict(
                        sample=sample, measure=claim, block=k, estimate=point[j], lo95=lo, hi95=hi
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "trade_estimates.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(OUT / "trade_estimate_ranges.csv", index=False)
    print(t[t["sample"].eq("main")].round(6).to_string(index=False))


def prior_contributions():
    trades = pd.read_csv(OUT / "prior_order_audit.csv").query("rule == 'unchanged'").copy()
    trades["legs"] = np.where(trades.beta < 0, "same direction", "opposite directions")
    group = (
        trades.groupby(["fee_bp", "borrow_bp", "legs"])
        .agg(n=("pnl", "size"), pairs=("pair", "nunique"), net_contribution=("pnl", "sum"))
        .reset_index()
    )
    old = pd.read_csv(OUT / "prior_overlay.csv").query("rule == 'unchanged'").set_index("fee_bp")
    for fee, z in group.groupby("fee_bp"):
        assert z.n.sum() == 160
        np.testing.assert_allclose(z.net_contribution.sum(), old.at[fee, "total"], atol=1e-12)
    group.to_csv(OUT / "prior_contributions.csv", index=False)


if __name__ == "__main__":
    estimate_errors()
    prior_contributions()
