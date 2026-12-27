"""Study 13. Shared-capital execution and fixed-schedule IJR liquidity diagnostics."""

import argparse
import numpy as np
import pandas as pd
from base import PRIVATE, H, REF, check_inputs, require, save
from regimes import samples, PRIMARY
from clockbook import stream, compare, CASES
from core import summary, verify_subsets
from forecast import valid

SCALES = [100_000, 1_000_000, 10_000_000, 100_000_000]


def growth(r):
    return (1 + r).prod() - 1


def breakdown(path, qty, lag):
    """Daily changes on the position. Borrow uses the previous close's short value."""
    require(valid(path[lag]), "Entry missing")
    changes = path[lag + 1 : lag + 5]
    bad = (
        (~np.isfinite(changes[:, :2]))
        | (changes[:, :2] <= -1)
        | (~np.isfinite(changes[:, 2:]))
        | (changes[:, 2:] <= 0)
    )
    gaps = np.flatnonzero(bad.any(1))
    n = gaps[0] + 1 if gaps.size else 4
    r = np.where(bad, [-0.30, 0.30], changes[:, :2])[:n]
    opening = qty * path[lag, 2:]
    values = opening * np.vstack([np.ones(2), np.cumprod(1 + r, axis=0)])
    pnl = np.diff(values[:, 0] - values[:, 1])
    return values, pnl


def check_roundtrips(d, orders, p, case):
    costs = CASES[case]
    flows = np.zeros(len(d))
    calendar = pd.Index(d.date)
    filled = orders[orders.status.isin(["gap", "filled"])]
    for r in filled.itertuples():
        values, pnl = breakdown(
            p[r.index], np.array([r.qty_long, r.qty_short]), costs.lag
        )
        i = calendar.get_loc(r.fill_date)
        j = i + len(pnl)
        require(j == calendar.get_loc(r.end), "Early or late exit")
        tickets = values[[0, -1]].sum(1) * costs.bps / 10000 + 2 * costs.ticket
        borrow = values[:-1, 1] * costs.loan / 252
        flows[i + 1 : j + 1] += pnl - borrow
        flows[[i, j]] -= tickets
        np.testing.assert_allclose(
            [pnl.sum(), tickets.sum(), borrow.sum()],
            [r.pnl, r.fee, r.borrow],
            atol=1e-8,
            rtol=0,
        )
    np.testing.assert_allclose(d.nav, 1e5 + flows.cumsum(), atol=1e-7, rtol=0)
    return filled


def simulate(q, p, dates, policy, case):
    every = policy == "all_ou"
    t = q.assign(full=1.0 if every else q[policy])
    daily, orders = stream(t, dates, p, case, 4, every)
    if case != "friction":
        compare(t, dates, p, daily, orders, case, 4, every)
    filled = check_roundtrips(daily, orders, p, case)
    s = summary(daily, orders)
    annual = (1 + daily.ret).groupby(daily.date.dt.year).prod() - 1
    by_date = filled.groupby("fill_date").net.sum().sort_values(ascending=False)
    largest = by_date.head(3).sum()
    turn = filled.turnover.sum()
    s.update(
        subsets=verify_subsets(orders, t, p, dates),
        turnover=turn,
        extra_break_even_bp=s["profit"] / turn * 1e4 if turn else np.nan,
        best_year=annual.idxmax(),
        without_best=growth(annual.drop(annual.idxmax())),
        without_2008=growth(annual.drop(2008)) if 2008 in annual else np.nan,
        without_2020=growth(annual.drop(2020)) if 2020 in annual else np.nan,
        best_three_dollars=largest,
        without_three_fixed=(s["profit"] - largest) / 1e5,
        active_years=int(annual.ne(0).sum()),
        positive_years=int((annual > 0).sum()),
    )
    return s, filled, annual


def resize(qty, prices, adv, scale):
    require(
        np.isfinite([*qty, *prices, *adv, scale]).all()
        and min(*qty, *prices, *adv, scale) > 0,
        "Invalid size inputs",
    )
    requested = np.array(qty) * scale
    portion = min(1.0, np.min(0.01 * adv / (requested * prices)))
    shares = np.floor(requested * portion).astype(int)
    values = shares * prices
    if not shares.all() or abs(values[0] - values[1]) > 0.01 * values.sum() + 1e-9:
        return None
    require((values <= 0.01 * adv + 1e-8).all(), "Participation limit")
    return shares


def liquidity_cost(dollars, adv, spread, sigma):
    require(
        np.isfinite([dollars, adv, spread, sigma]).all()
        and (adv > 0).all()
        and (dollars >= 0).all()
        and (spread >= 0).all()
        and (sigma >= 0).all(),
        "Invalid capacity inputs",
    )
    crossing = np.maximum(0.001, spread * 0.5) * dollars
    impact = 0.5 * sigma * np.sqrt(dollars / adv) * dollars
    return crossing.sum(), impact.sum()


def overlay(fills, p, dates, info, capital, rate):
    flows = np.zeros(len(dates))
    gross = np.zeros(len(dates))
    trades = partial = declined = unusable = loaned = actions = 0
    crossing = impact = borrow = before = requested = placed = peak = 0.0
    for row in fills.itertuples():
        stats = info.loc[row.eid].loc[["long", "short"]]
        require(
            (stats.signal == row.review).all() and (stats.as_of < row.review).all(),
            "Observation timing",
        )
        adv, spread, sigma = stats[["adv", "spread", "sigma"]].to_numpy(float).T
        path = p[row.index]
        prices = path[0, 2:]
        qty = np.array([row.qty_long, row.qty_short])
        scale = capital / 1e5
        requested += prices @ (qty * scale)
        if not np.isfinite([adv, spread, sigma]).all() or min(adv) <= 0:
            unusable += 1
            continue
        shares = resize(qty, prices, adv, scale)
        if shares is None:
            declined += 1
            continue
        trades += 1
        partial += int((shares < qty * scale).any())
        placed += prices @ shares
        peak = max(peak, max(prices * shares / adv))
        loaned += int(stats.loc["short", "loan_ratio"] > 0)
        actions += int(stats[[f"action{j}" for j in range(1, 6)]].to_numpy().any())
        values, changes = breakdown(path, shares, 1)
        i = dates.get_loc(row.fill_date)
        j = dates.get_loc(row.end)
        require(j - i == len(changes), "Entry or exit changed")
        carry = values[:-1, 1] * rate / 252
        gross[i:j] += values[:-1].sum(1)
        flows[i + 1 : j + 1] += changes - carry
        before += changes.sum()
        borrow += carry.sum()
        for k, v in [(i, values[0]), (j, values[-1])]:
            fee, slip = liquidity_cost(v, adv, spread, sigma)
            flows[k] -= fee + slip
            crossing += fee
            impact += slip
    net = before - crossing - impact - borrow
    np.testing.assert_allclose(net, flows.sum(), atol=1e-7, rtol=0)
    nav = np.r_[capital, capital + flows.cumsum()]
    require(
        nav.min() > 0 and trades + declined + unusable == len(fills), "Invalid account"
    )
    return dict(
        capital=capital,
        loan=rate,
        base_fills=len(fills),
        trades=trades,
        partial=partial,
        declined=declined,
        missing_inputs=unusable,
        loan_reported=loaned,
        action_trades=actions,
        wanted=requested,
        placed=placed,
        fraction=placed / requested if requested else np.nan,
        peak_signal_participation=peak,
        avg_gross=np.mean(gross / nav[1:]),
        peak_gross=np.max(gross / nav[1:]),
        before=before,
        crossing=crossing,
        impact=impact,
        borrow=borrow,
        net=net,
        total=net / capital,
        drawdown=(nav / np.maximum.accumulate(nav) - 1).min(),
    )


def run(verify=False):
    check_inputs(verify)
    tables = []
    years = []
    scales = []
    info = (
        pd.read_csv(
            PRIVATE / "liquidity.csv.gz",
            parse_dates=["signal", "as_of"],
            float_precision="round_trip",
        )
        .set_index(["eid", "side"])
        .sort_index()
    )
    prior = pd.concat(
        [
            pd.read_csv(H / "reference/accounts.csv"),
            pd.read_csv(REF / "regime_accounts.csv").query("policy=='candidate'"),
        ]
    )
    controls = prior.set_index(["start", "group", "segment", "policy", "case"])
    for key, t, p, dates in samples(verify):
        is_fund = key["group"] == "fund"
        if not is_fund and (
            key["start"] != 2005
            or key["group"] not in PRIMARY
            or key["segment"] != "standard"
        ):
            continue
        print(key, flush=True)
        for policy in ["one", "four", "candidate"] + (["all_ou"] if is_fund else []):
            for case in CASES:
                s, filled, annual = simulate(t, p, dates, policy, case)
                if case in ("normal", "joint"):
                    prev = controls.loc[
                        (key["start"], key["group"], key["segment"], policy, case)
                    ]
                    np.testing.assert_allclose(
                        [s["profit"], s["trades"]],
                        [prev.profit, prev.trades],
                        atol=1e-7,
                        rtol=0,
                    )
                tags = dict(**key, policy=policy, case=case)
                tables.append(dict(**tags, **s))
                years.extend(
                    dict(**tags, year=year, total=v) for year, v in annual.items()
                )
                if is_fund and case == "normal":
                    for size in SCALES:
                        for rate in [0.02, 0.10]:
                            a = overlay(filled, p, dates, info, size, rate)
                            scales.append(dict(**tags, **a))
    for name, rows in [("execution", tables), ("years", years), ("capacity", scales)]:
        save(name, pd.DataFrame(rows), verify)
    print(
        pd.DataFrame(tables)
        .query("policy=='candidate' and segment=='standard'")[
            [
                "group",
                "case",
                "trades",
                "total",
                "without_best",
                "without_three_fixed",
                "extra_break_even_bp",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
