"""An audit of the previously seen 160 signals. No separate profit claim."""

import numpy as np
import pandas as pd

from panels import IN, source
from signals import H, features


def replay():
    px = source("old_prices")
    old = pd.read_csv(IN / "old_signals.csv", parse_dates=["signal_date"])
    records = []
    for i, t in enumerate(old.itertuples()):
        day = px.index.get_loc(t.signal_date)
        a, b = t.pair.split("/")
        hist = px[[a, b]].iloc[day - 252 : day + 61].to_numpy()
        assert np.isfinite(hist).all()
        log_prices = np.log(hist)
        series = log_prices[:, 0] - t.beta * log_prices[:, 1]
        origin = series[252]
        gap = t.spread_signal - t.mu_entry
        vol = t.sigma_eq_entry * np.sqrt(2 * t.theta_entry)
        np.testing.assert_allclose(origin - t.alpha, t.spread_signal, rtol=1e-5, atol=0.00001)
        q = features(
            *np.diff(log_prices[:253], axis=0).T, t.theta_entry, vol, t.z_signal, gap, t.beta
        )
        path = 1 + (series[253:] - origin) / gap
        z = dict(
            eid=-1 - i,
            book="old",
            signal=t.signal_date,
            gap=gap,
            theta=t.theta_entry,
            innovation=vol,
            half_life=t.half_life_entry,
            id_a=a,
            id_b=b,
            observed20=len(path) >= 20,
            **q,
        )
        for h in H:
            z["hit" + str(h)] = float(np.min(path[:h]) <= 0.5) if len(path) >= h else np.nan
        for h in (10, 20):
            z["remaining" + str(h)] = path[h - 1] if len(path) >= h else np.nan
        horizon = round(t.half_life_entry)
        z["at_old_hl"] = path[horizon - 1] if horizon <= len(path) else np.nan
        records.append(z)
    return pd.DataFrame(records)
