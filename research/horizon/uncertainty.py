"""Paired circular calendar-quarter inference for the eight fixed comparisons."""

import numpy as np
import pandas as pd
from foundation import require
from measurement import PRIMARY

DRAWS = 50000
LENGTHS = (4, 8)
FIELDS = ["n", "complete", "gain_one", "gain_reduced", "gain_ou"] + [
    col
    for k in ["four", "joint", "one", "reduced", "all_ou", "rolling"]
    for col in (k, k + "_gross")
]
ENDPOINTS = {
    "error_one": (),
    "error_reduced": (),
    "error_zero": (),
    "net": ("four",),
    "stress": ("joint",),
    "excess_one": ("four", "one"),
    "excess_reduced": ("four", "reduced"),
    "excess_rolling": ("all_ou", "rolling"),
}
TAIL = 0.05 / (2 * len(PRIMARY) * len(LENGTHS) * len(ENDPOINTS))


def values(totals):
    v = dict(zip(FIELDS, totals.T, strict=True))

    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)

    def excess(a, b):
        scale = ratio(v[a + "_gross"], v[b + "_gross"])
        return np.where(v[a + "_gross"] > 0, (v[a] - scale * v[b]) / 20, np.nan)

    return np.column_stack(
        [
            ratio(v["gain_one"], v["n"]),
            ratio(v["gain_reduced"], v["n"]),
            ratio(v["gain_ou"], v["complete"]),
            v["four"] / 20,
            v["joint"] / 20,
            excess("four", "one"),
            excess("four", "reduced"),
            excess("all_ou", "rolling"),
        ]
    )


def resample(a, width, draws=DRAWS, statistic=values):
    require(len(a) == 80 and width in LENGTHS, "Block calendar changed")
    blocks = sum(np.roll(a, -k, axis=0) for k in range(width))
    # Reset the stream for each group so all groups and endpoints see the same quarters.
    rng = np.random.default_rng(10400 + width)
    results = []
    for offset in range(0, draws, 1000):
        pick = rng.integers(
            0, len(a), size=(min(1000, draws - offset), len(a) // width)
        )
        results.append(statistic(blocks[pick].sum(1)))
    return np.vstack(results)


def intervals(quarters, accounts):
    rows = []
    for group in PRIMARY:
        q = quarters[quarters.group.eq(group)]
        np.testing.assert_array_equal(
            q.quarter, pd.period_range("2005Q1", "2024Q4", freq="Q").astype(str)
        )
        a = q[FIELDS].to_numpy(float)
        require(np.isfinite(a).all(), "Non-finite blocks")
        book = accounts.query("start==2005 and segment=='standard' and group==@group")
        counts = book[book.case.eq("normal")].set_index("policy").trades.to_dict()
        counts["joint"] = book[
            book.case.eq("joint") & book.policy.eq("four")
        ].trades.item()
        point = values(a.sum(0, keepdims=True))[0]
        for width in LENGTHS:
            sims = resample(a, width)
            for i, (name, methods) in enumerate(ENDPOINTS.items()):
                bad = (~np.isfinite(sims[:, i])).sum()
                valid = bad == 0 and np.isfinite(point[i])
                minimum = min((counts[k] for k in methods), default=None)
                eligible = valid and (minimum is None or minimum >= 30)
                lo, hi = (
                    np.quantile(sims[:, i], [TAIL, 1 - TAIL])
                    if valid
                    else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        group=group,
                        block=width,
                        endpoint=name,
                        estimate=point[i],
                        low=lo,
                        high=hi,
                        draws=DRAWS,
                        invalid=bad,
                        min_trades=minimum,
                        eligible=eligible,
                        passed=eligible and lo > 0,
                        adverse=eligible and hi < 0,
                    )
                )
    return pd.DataFrame(rows)
