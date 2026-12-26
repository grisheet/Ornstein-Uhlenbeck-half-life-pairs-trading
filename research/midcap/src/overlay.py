"""Diagnostic on the existing orders. Fixed historical dollar allocations, no freeing/re-use of capital."""

import numpy as np
import pandas as pd

from inference import sums
from panels import IN, OUT, source
from portfolio import metrics


def run():
    ledger = pd.read_csv(
        IN / "prior_ledger.csv", parse_dates=["signal_date", "entry_date", "exit_date"]
    )
    pred = pd.read_csv(OUT / "predictions.csv", parse_dates=["signal"])
    pred = pred[pred.book == "old"].sort_values("eid", ascending=False).reset_index(drop=True)
    old = pd.read_csv(IN / "old_signals.csv")
    daily = pd.read_csv(IN / "prior_returns.csv", parse_dates=True, index_col=0).iloc[:, 0]
    assert len(ledger) == len(pred) == 160
    assert (
        (ledger.signal_date == pred.signal).all()
        and (ledger.pair == pred.id_a + "/" + pred.id_b).all()
        and (ledger.pair == old.pair).all()
    )
    px = source("old_prices").loc[daily.index]
    eq0 = pd.DataFrame(index=daily.index)
    data = []
    orders = []
    for rate, annual in [(5, 50), (10, 200), (20, 400)]:
        for spec in ["unchanged", "deadline", "net_gate", "both"]:
            pnl = pd.Series(0.0, index=px.index)
            exposure = pnl.copy()
            g = pnl.copy()
            count = 0
            early = 0
            for i, t in enumerate(ledger.itertuples()):
                if spec in ("net_gate", "both") and not pred.accept.iloc[i]:
                    continue
                a, b = t.pair.split("/")
                start = px.index.get_loc(t.entry_date)
                end = px.index.get_loc(t.exit_date)
                assert px.index[start - 1] == t.signal_date and end > start
                if spec in ("deadline", "both"):
                    # Trigger at signal + h, fill next close, unless original liquidation came first.
                    new_end = min(end, start + int(pred.deadline.iloc[i]))
                    early += new_end < end
                    end = new_end
                q = px[[a, b]].iloc[start : end + 1].to_numpy()
                assert np.isfinite(q).all()
                beta = old.beta.iloc[i]
                size = (
                    (1 if t.direction == "long_spread" else -1)
                    * np.array([1.0, -beta])
                    * (t.gross_notional / (1 + abs(beta)))
                )
                values = size * (q / q[0])
                fee = np.abs(values[[0, -1]]).sum(axis=1) * rate * 1.0e-4
                borrow = np.maximum(-values[:-1], 0.0).sum(axis=1) * annual * 1.0e-4 / 252
                monetary = np.r_[-fee[0], np.diff(values.sum(axis=1)) - borrow]
                monetary[-1] -= fee[1]
                if spec == "unchanged" and rate == 5:
                    assert abs(monetary.sum() - t.net_pnl) < 1e-10
                pnl.iloc[start : end + 1] += monetary
                exposure.iloc[start:end] += values.sum(axis=1)[:-1]
                g.iloc[start:end] += np.abs(values).sum(axis=1)[:-1]
                count += 1
                orders.append(
                    dict(
                        rule=spec,
                        fee_bp=rate,
                        borrow_bp=annual,
                        pair=t.pair,
                        signal=t.signal_date,
                        entry=t.entry_date,
                        exit=px.index[end],
                        pnl=monetary.sum(),
                        beta=beta,
                        gross=t.gross_notional,
                    )
                )
            eq = 1 + pnl.cumsum()
            r = pnl / eq.shift(fill_value=1.0)
            if rate == 5 and spec == "unchanged":
                np.testing.assert_allclose(r, daily, atol=1e-11)
            eq0[spec + "_" + str(rate)] = r
            data.append(
                dict(
                    rule=spec,
                    fee_bp=rate,
                    borrow_bp=annual,
                    trades=count,
                    capped=early,
                    mean_net_exposure=(exposure / eq).mean(),
                    max_gross=(g / eq).max(),
                    **metrics(r),
                )
            )
    ranges = []
    for k in (63, 252):
        x = eq0.to_numpy()
        d = sums(x, k, np.random.default_rng(3654 + k)) * 252 / len(eq0)
        for i, key in enumerate(eq0):
            j = i - i % 4
            low, high = np.quantile(d[:, i] - d[:, j], [0.025, 0.975])
            ranges.append(
                dict(
                    rule=key, block=k, delta=(x[:, i] - x[:, j]).mean() * 252, lo95=low, hi95=high
                )
            )
    pd.DataFrame(ranges).to_csv(OUT / "prior_differences.csv", index=False)
    results = pd.DataFrame(data)
    results.to_csv(OUT / "prior_overlay.csv", index=False)
    trades = pd.DataFrame(orders)
    trades.to_csv(OUT / "prior_order_audit.csv", index=False)
    eq0.to_csv(OUT / "prior_daily.csv")
    print(
        results[["rule", "fee_bp", "trades", "capped", "mean_net_exposure", "total", "drawdown"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
