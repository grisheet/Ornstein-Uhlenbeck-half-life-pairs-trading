"""Independent reconstruction from coded events. No imports from the original model."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.linalg import lstsq

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "fieldwork/reference"
BASE = "distance deviation speed risk jump direction common correlation corr_change vol_ratio market_stress sensitivity slope_change".split()
ENDPOINTS = "payoff_vs_four move_vs_scaled move_vs_prior move_vs_zero annual stress matched".split()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def inputs():
    for folder, manifest in [("transfer", "hashes"), ("horizon", "historical")]:
        d = ROOT / folder / "inputs"
        for file, key in json.loads((d / (manifest + ".json")).read_text()).items():
            check(sha256((d / file).read_bytes()).hexdigest() == key, "Changed input")
    source = ROOT / "transfer/inputs"
    f = pd.read_csv(
        source / "events.csv.gz",
        float_precision="round_trip",
        parse_dates=["signal", "mature", "quarter"],
    )
    dates = pd.DatetimeIndex(
        pd.read_csv(source / "sessions.csv.gz", parse_dates=["date"]).date
    )
    ext = pd.read_csv(
        ROOT / "horizon/inputs/extension.csv.gz", float_precision="round_trip"
    )
    f["gap"] = f.eid.map(ext.set_index("eid").gap)
    with np.load(source / "marks.npz") as z:
        p = z["p"].astype(float)
    loc = dates.get_indexer(f.signal)
    check(
        dates.is_unique
        and dates.is_monotonic_increasing
        and min(loc) >= 0
        and f.eligible.all(),
        "Calendar or signals",
    )
    check(
        f.eid.is_unique
        and f.gap.gt(0).all()
        and (f.mature.to_numpy() == dates[loc + 22]).all(),
        "Label maturity",
    )
    check((f.mature.dt.to_period("Q") == f.quarter.dt.to_period("Q")).all(), "Window")
    np.testing.assert_array_equal(p[:, 0, 2:], f[["price_long", "price_short"]])
    return f, p, dates


def outcomes(path):
    net = np.zeros(len(path))
    observed = np.full(len(path), np.nan)
    for i, marks in enumerate(path[:, 1:6]):
        ok = (
            np.isfinite(marks[:, :2])
            & np.isfinite(marks[:, 2:])
            & (marks[:, :2] > -1)
            & (marks[:, 2:] > 0)
        )
        if not ok[0].all():
            continue
        end = next((k for k in range(1, 5) if not ok[k].all()), 4)
        returns = np.where(ok, marks[:, :2], [-0.30, 0.30])[1 : end + 1]
        values = 0.5 * np.cumprod(1 + returns, axis=0)
        a, b = values[-1]
        net[i] = a - b - 0.001 * (1 + a + b) - 0.02 / 252 * (0.5 + values[:-1, 1].sum())
        if ok.all():
            observed[i] = np.log(a / b)
    return net, observed


def solve(x, days, y, z):
    frequency = days.value_counts()
    w = 1 / np.sqrt(days.map(frequency).to_numpy())
    w /= w.sum()
    mu = np.average(x, axis=0, weights=w)
    sd = np.maximum(1e-6, np.average((x - mu) ** 2, axis=0, weights=w) ** 0.5)

    # Center again after clipping, removing the intercept from the regularized solve.
    def standardized(a):
        return np.clip((a - mu) / sd, -5, 5)

    a = standardized(x)
    y = np.clip(y, -0.10, 0.10)
    mx = w @ a
    my = w @ y
    mat = np.vstack([np.sqrt(w[:, None]) * (a - mx), np.eye(a.shape[1]) / np.sqrt(2)])
    rhs = np.r_[np.sqrt(w) * (y - my), np.zeros(a.shape[1])]
    coeff = lstsq(mat, rhs, lapack_driver="gelsy")[0]
    return my + (standardized(z) - mx) @ coeff


def predictions(f, p, dates):
    net, move = outcomes(p)
    theta = (f.deviation / np.exp(f.distance)) ** 2 / 2
    np.testing.assert_allclose(np.log(theta), f.speed, rtol=0, atol=1e-11)
    raw = (f.gap * np.exp(-theta) * (-np.expm1(-4 * theta))).to_numpy()
    stress = f.market_stress.ge(1.5).to_numpy()
    weak = ((f.corr_change <= -0.25) | (f.slope_change.abs() > 3)).to_numpy()
    term = np.column_stack([raw, f.jump, f.risk])
    old = f[BASE].to_numpy()
    x = np.column_stack(
        [old, raw, stress, weak, term * stress[:, None], term * weak[:, None]]
    )
    results = []
    for year in range(2005, 2025):
        cutoff = dates[dates.year < year][-5]
        train = (
            f.book.eq("rank") & (f.signal.dt.year >= year - 15) & (f.mature < cutoff)
        ).to_numpy()
        test = (
            f.book.isin(["bridge", "upper", "lower"]) & (f.signal.dt.year == year)
        ).to_numpy()
        check(
            train.sum() >= 250
            and f.mature[train].max() < cutoff < f.signal[test].min(),
            "Embargo",
        )
        full = train & np.isfinite(move)
        q = f[test].copy()
        q["candidate"] = solve(x[train], f.signal[train], net[train], x[test])
        q["four"] = solve(old[train], f.signal[train], net[train], old[test])
        q["movement"] = 2 * solve(x[full], f.signal[full], move[full] / 2, x[test])
        q["payoff_vs_four"] = (q.four - q.candidate) * (
            q.four + q.candidate - 2 * net[test]
        )
        k = np.clip(raw[full] @ move[full] / (raw[full] @ raw[full]), 0, 1)
        for col, v in zip(
            ENDPOINTS[1:4], [k * raw[test], move[full].mean(), 0], strict=True
        ):
            q[col] = (v - q.movement) * (v + q.movement - 2 * move[test])
        q["n"] = 1
        q["complete"] = np.isfinite(move[test]).astype(int)
        results.append(q)
    return pd.concat(results)


def lot(nav, existing, r):
    # Enumerate all balanced lots and check the worst subset of other risk exposures.
    if len(existing) >= 10:
        return None
    used = sum(a + b for a, b, _ in existing)
    limit = min(0.05 * nav, 0.50 * nav - used, 0.001 * nav / max(1e-10, r.risk))
    x, y = r.price_long, r.price_short
    if limit < x + y:
        return None
    long = np.arange(1, 1 + int(0.505 * limit / x))
    low = np.maximum(1, np.ceil(long * x * 0.99 / (1.01 * y) - 1e-10)).astype(int)
    high = np.floor(
        np.minimum(long * x * 1.01 / 0.99, limit - long * x) / y + 1e-10
    ).astype(int)
    count = np.maximum(0, high - low + 1)
    if not count.sum():
        return None
    i = np.repeat(long, count)
    j = np.repeat(low - np.cumsum(count) + count, count) + np.arange(len(i))
    a, b = i * x, j * y
    ok = np.ones(len(i), bool)
    for which, (new, cap) in enumerate(
        [(a - b, 0.005 * nav), (a * r.beta_long - b * r.beta_short, 0.01 * nav)]
    ):
        prior = [
            m - n if which == 0 else m * t.beta_long - n * t.beta_short
            for m, n, t in existing
        ]
        lo = sum(min(v, 0) for v in prior)
        hi = sum(max(v, 0) for v in prior)
        if min(lo + cap, cap - hi) < -1e-9:
            return None
        ok &= (lo + new >= -cap - 1e-9) & (hi + new <= cap + 1e-9)
    if not ok.any():
        return None
    ix = np.lexsort((i if x >= y else j, -(a + b), ~ok))[0]
    return i[ix], j[ix]


def account(q, p, dates, policy, stress):
    lag = 2 if stress else 1
    costs = 0.001 * lag
    decisions = q[q[policy] > 0].sort_values(
        ["signal", policy, "eid"], ascending=[True, False, True]
    )
    queues = {k: list(v.itertuples()) for k, v in decisions.groupby("signal")}
    holdings = []
    nav = 100000.0
    trades = 0
    rows = []
    for day in dates:
        before = nav
        book = []
        exposures = []
        names = set()
        for r, k, units, a, b in holdings:
            k += 1
            if k == lag:
                mark = p[r.Index, k]
                if (
                    not np.isfinite(mark).all()
                    or min(mark[:2]) <= -1
                    or min(mark[2:]) <= 0
                ):
                    continue
                trades += 1
                a, b = units * mark[2:]
                nav -= (a + b) * costs
            elif k > lag:
                mark = p[r.Index, k]
                valid = (
                    np.isfinite(mark[:2])
                    & np.isfinite(mark[2:])
                    & (mark[:2] > -1)
                    & (mark[2:] > 0)
                )
                u, v = np.where(valid, mark[:2], [-0.3, 0.3])
                nav += a * u - b * v - b * 0.02 * lag / 252
                a, b = a * (1 + u), b * (1 + v)
                if k == lag + 4 or not valid.all():
                    nav -= (a + b) * costs
                    continue
            book.append((r, k, units, a, b))
            exposures.append((a, b, r))
            names.update([r.id_a, r.id_b])
        gross = sum(a + b for r, k, _, a, b in book if k >= lag)
        for r in queues.get(day, []):
            if r.id_a in names or r.id_b in names:
                continue
            units = lot(nav, exposures, r)
            if units:
                a, b = units[0] * r.price_long, units[1] * r.price_short
                exposures.append((a, b, r))
                names.update([r.id_a, r.id_b])
                book.append((r, 0, units, a, b))
        holdings = book
        rows.append((nav / before - 1, gross / nav))
    check(not holdings, "Open balance")
    summary = dict(trades=trades, total=nav / 100000 - 1)
    daily = pd.DataFrame(rows, index=dates, columns=["return", "exposure"])
    return daily, summary


def statistic(a):
    n, complete, pay, adj, prior, zero, base, gross, stress, four, fg = a.T
    return np.column_stack(
        [
            pay / n,
            adj / complete,
            prior / complete,
            zero / complete,
            base / 20,
            stress / 20,
            (base - four * gross / fg) / 20,
        ]
    )


def inference(v, width):
    rng = np.random.default_rng(10400 + width)
    # Count sampled quarter frequencies, independently of the production block-sum method.
    batches = []
    for _ in range(50):
        first = rng.integers(0, 80, (1000, 80 // width))
        sampled = ((first[:, :, None] + np.arange(width)) % 80).reshape(1000, 80)
        counts = np.zeros((1000, 80), int)
        np.add.at(counts, (np.arange(1000)[:, None], sampled), 1)
        batches.append(statistic(counts @ v))
    draws = np.vstack(batches)
    check(np.isfinite(draws).all(), "Undefined estimate")
    return np.quantile(draws, [0.025 / 28, 1 - 0.025 / 28], axis=0)


def run():
    f, p, clock = inputs()
    scores = predictions(f, p, clock)
    dates = clock[(clock.year >= 2005) & (clock.year <= 2024)]
    periods = dates.to_period("Q")
    published = (
        pd.read_csv(REF / "regime_accounts.csv")
        .query("start==2005 and segment=='standard'")
        .set_index(["group", "policy", "case"])
    )
    ref = pd.read_csv(REF / "intervals.csv").set_index(["group", "block", "endpoint"])
    for name in ["bridge", "combined"]:
        q = scores[scores.book.eq("bridge") == (name == "bridge")]
        series = (
            q.groupby(q.signal.dt.to_period("Q"))[["n", "complete"] + ENDPOINTS[:4]]
            .sum()
            .reindex(periods.unique(), fill_value=0)
        )
        for policy, case in [
            ("candidate", "normal"),
            ("candidate", "joint"),
            ("four", "normal"),
        ]:
            daily, out = account(q, p, dates, policy, case == "joint")
            row = published.loc[(name, policy, case)]
            check(out["trades"] == row.trades, "Trade count")
            np.testing.assert_allclose(out["total"], row.total, atol=1e-10, rtol=0)
            d = daily.groupby(periods).sum()
            if policy == "four":
                series[["control", "gross_control"]] = d
            elif case == "joint":
                series["delayed"] = d["return"]
            else:
                series[["normal", "gross"]] = d
            print(name, policy, case, out, flush=True)
        saved = pd.read_csv(REF / "blocks.csv").query("group==@name")
        np.testing.assert_array_equal(series.index.astype(str), saved.quarter)
        np.testing.assert_allclose(series, saved[series.columns], rtol=0, atol=1e-10)
        v = series.to_numpy()
        for w in [4, 8]:
            expected = ref.loc[(name, w), :].loc[ENDPOINTS]
            np.testing.assert_allclose(
                inference(v, w), expected[["lower", "upper"]].T, atol=1e-10, rtol=0
            )
    print("Matched 6 accounts, 160 quarter rows and 28 intervals.")


if __name__ == "__main__":
    run()
