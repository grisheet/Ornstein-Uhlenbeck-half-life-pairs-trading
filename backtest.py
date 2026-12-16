"""Event-driven daily backtest of the half-life-driven pairs strategy, plus performance metrics.

Timing convention (no look-ahead)
---------------------------------
* The signal for day ``t`` uses the close of day ``t`` and OU parameters estimated on the trailing
  window that ends at ``t``.
* The resulting order is executed at the **close of day t+1** (one full day of lag).
* P&L is marked close-to-close on adjusted prices. Share counts are fixed between entry and exit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ou import TRADING_DAYS, rolling_ou
from pairs import PairSpec, build_spread


@dataclass(frozen=True)
class BacktestConfig:
    """All strategy and cost parameters. Defaults are the ones stated in the brief."""

    window: int = 252                 # rolling OU estimation window (days)
    entry_z: float = 2.0
    exit_z: float = 0.5
    time_stop_mult: float = 3.0       # close after time_stop_mult x half-life days
    stop_z_base: float = 3.0          # stop-loss z = stop_z_base + stop_z_slope * min(HL/hl_ref, stop_hl_cap)
    stop_z_slope: float = 0.5
    stop_hl_cap: float = 2.0
    hl_ref: float = 20.0              # reference half-life (days) for sizing and stop width
    hl_min: float = 2.0               # new entries only while the rolling half-life is in [hl_min, hl_max]
    hl_max: float = 60.0
    target_vol: float = 0.10          # annualised volatility target for the whole strategy
    max_gross: float = 2.0            # portfolio gross exposure cap (x equity)
    pair_gross_cap: float = 1.0       # per-pair gross exposure cap (x equity)
    commission_bps: float = 5.0       # per side, applied to the traded notional of each leg
    borrow_bps: float = 50.0          # per year, on the market value of the short leg
    cost_mult: float = 1.0            # stress multiplier applied to commission and borrow
    use_half_life: bool = True        # False -> fixed-size benchmark that ignores the half-life
    initial_equity: float = 1.0

    def fixed_size(self) -> "BacktestConfig":
        """Benchmark that ignores the half-life: no HL size scaling, fixed stop, fixed time stop."""
        return replace(self, use_half_life=False)


@dataclass
class BacktestResult:
    """Output of :func:`run_backtest`."""

    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    pair_pnl: pd.DataFrame      # daily net P&L per pair, in units of initial equity
    gross_exposure: pd.Series   # end-of-day gross exposure / equity
    config: BacktestConfig


def prepare_signals(prices: pd.DataFrame, pairs: list[PairSpec], window: int = 252) -> dict[str, pd.DataFrame]:
    """Spread and rolling OU estimates for each pair over the *whole* price history.

    The hedge ratio inside each ``PairSpec`` is the fixed formation-period one, and every rolling
    estimate at ``t`` uses data up to ``t`` only, so the frame can be sliced to the trading period
    without introducing look-ahead.
    """
    out: dict[str, pd.DataFrame] = {}
    for pair in pairs:
        spread = build_spread(prices, pair)
        roll = rolling_ou(spread, window)
        roll.insert(0, "spread", spread)
        out[pair.name] = roll
    return out


def prepare_static_signals(prices: pd.DataFrame, pairs: list[PairSpec], fits: dict) -> dict[str, pd.DataFrame]:
    """Robustness variant: z-score from the *formation-period* OU fit, frozen for the whole test.

    mu, sigma_eq and the half-life are the constants estimated once on the formation window, so
    there is still no look-ahead, but nothing adapts out of sample. Used only as a labelled
    robustness check against the rolling-estimate rules required by the brief.
    """
    out: dict[str, pd.DataFrame] = {}
    for pair in pairs:
        fit = fits[pair.name]
        spread = build_spread(prices, pair)
        df = pd.DataFrame({"spread": spread})
        df["theta"], df["mu"], df["sigma"] = fit.theta_daily, fit.mu, fit.sigma_daily
        df["half_life"], df["sigma_eq"] = fit.half_life, fit.stationary_sd
        df["z"] = (spread - fit.mu) / fit.stationary_sd
        out[pair.name] = df
    return out


def stop_z_level(half_life: float, cfg: BacktestConfig) -> float:
    """Stop-loss threshold in z units. Short half-life -> tighter stop; long -> wider (capped)."""
    scale = min(half_life / cfg.hl_ref, cfg.stop_hl_cap) if cfg.use_half_life else 1.0
    return cfg.stop_z_base + cfg.stop_z_slope * scale


def time_stop_days(half_life: float, cfg: BacktestConfig) -> int:
    """Maximum holding period in trading days: ``time_stop_mult`` x half-life."""
    hl = half_life if cfg.use_half_life else cfg.hl_ref
    return max(1, int(math.ceil(cfg.time_stop_mult * hl)))


def position_weight(sigma_daily: float, half_life: float, beta: float, n_pairs: int, cfg: BacktestConfig) -> float:
    """Notional of leg A as a fraction of equity.

    base_risk = (target_vol / sqrt(n_pairs)) / annualised spread vol   (volatility targeting)
    weight    = base_risk * min(1, hl_ref / half_life)                 (half-life scaling)
    then capped so that the pair's gross exposure (1 + |beta|) * weight <= pair_gross_cap.

    The spread is in log-price units, so a position of $w in A against $w*beta in B has daily P&L
    of roughly w * dX; its daily vol is therefore w * sigma_daily.
    """
    base = (cfg.target_vol / math.sqrt(max(n_pairs, 1))) / (sigma_daily * math.sqrt(TRADING_DAYS))
    if cfg.use_half_life:
        base *= min(1.0, cfg.hl_ref / half_life)
    return min(base, cfg.pair_gross_cap / (1.0 + abs(beta)))


def run_backtest(
    prices: pd.DataFrame,
    pairs: list[PairSpec],
    start: pd.Timestamp,
    cfg: BacktestConfig = BacktestConfig(),
    signals: dict[str, pd.DataFrame] | None = None,
) -> BacktestResult:
    """Run the strategy from ``start`` (first out-of-sample day) to the end of ``prices``.

    Rules (z = (X - mu) / (sigma / sqrt(2 theta)) from the rolling fit):
    * Enter when flat, armed, ``entry_z < |z| < stop_z`` and the rolling half-life is inside
      ``[hl_min, hl_max]``. z > 0 -> short the spread (short A, long beta*B); z < 0 -> long it.
    * Exit when ``|z| < exit_z`` (or z crosses to the other side)            -> "reverted"
      or when z moves against the trade beyond the stop level                  -> "stop_loss"
      or after ``time_stop_mult`` x entry half-life trading days               -> "time_stop"
      or when the rolling fit stops being mean reverting (theta <= 0)          -> "regime_break".
      ``gap_closed_frac`` in the trade log records how much of the entry deviation (measured
      against the entry-date mu) the *spread itself* had closed by the exit, because a rolling
      z-score can also fall when mu and sigma_eq drift towards the spread.
    * After any exit other than "reverted" the pair is disarmed until |z| is back inside the
      entry threshold, so a stopped trade is not re-opened the next day at the same level.
    * Every order is executed at the close of the day after the signal.
    * Positions still open on the last day are closed there ("end_of_sample") and pay costs.
    """
    signals = signals or prepare_signals(prices, pairs, cfg.window)
    idx = prices.index[prices.index >= start]
    n_days, n_pairs = len(idx), len(pairs)
    comm = cfg.commission_bps * 1e-4 * cfg.cost_mult
    borrow_daily = cfg.borrow_bps * 1e-4 * cfg.cost_mult / TRADING_DAYS

    pa = {p.name: prices[p.a].reindex(idx).to_numpy() for p in pairs}
    pb = {p.name: prices[p.b].reindex(idx).to_numpy() for p in pairs}
    sig = {p.name: signals[p.name].reindex(idx) for p in pairs}
    arr = {name: {c: df[c].to_numpy() for c in ("spread", "z", "half_life", "theta", "mu", "sigma", "sigma_eq")}
           for name, df in sig.items()}

    equity = cfg.initial_equity
    equity_path = np.empty(n_days)
    gross_path = np.zeros(n_days)
    pair_pnl = {p.name: np.zeros(n_days) for p in pairs}
    positions: dict[str, dict] = {}
    pending: dict[str, tuple] = {}
    armed = {p.name: True for p in pairs}
    trades: list[dict] = []

    def close_position(name: str, i: int, reason: str, exit_signal_i: int) -> float:
        pos = positions.pop(name)
        cost = comm * (abs(pos["sh_a"]) * pa[name][i] + abs(pos["sh_b"]) * pb[name][i])
        pos["commission"] += cost
        pair_pnl[name][i] -= cost
        net = pos["gross_pnl"] - pos["commission"] - pos["borrow"]
        trades.append({
            "pair": name, "direction": "long_spread" if pos["dir"] > 0 else "short_spread",
            "signal_date": idx[pos["signal_i"]], "entry_date": idx[pos["entry_i"]],
            "exit_signal_date": idx[exit_signal_i], "exit_date": idx[i], "exit_reason": reason,
            "duration_days": i - pos["entry_i"],
            "z_signal": pos["z_signal"], "half_life_entry": pos["hl"], "theta_entry": pos["theta"],
            "mu_entry": pos["mu"], "sigma_eq_entry": pos["sigma_eq"], "spread_signal": pos["x_signal"],
            "stop_z": pos["stop_z"], "time_stop_days": pos["tstop"],
            "weight_a": pos["weight"], "gross_frac_of_equity": pos["gross0"] / pos["equity0"],
            "gross_notional": pos["gross0"],
            "gross_pnl": pos["gross_pnl"], "commission": pos["commission"], "borrow": pos["borrow"],
            "net_pnl": net, "net_return_on_gross": net / pos["gross0"],
            "mae_spread_pct": 100.0 * pos["mae_x"], "mae_sigma": pos["mae_x"] / pos["sigma_eq"],
            "max_trade_drawdown_on_gross": pos["max_dd"] / pos["gross0"],
            "max_trade_drawdown_on_equity": pos["max_dd"] / pos["equity0"],
            "spread_exit": float(arr[name]["spread"][i]),
            "gap_closed_frac": 1.0 - (float(arr[name]["spread"][i]) - pos["mu"]) / (pos["x_signal"] - pos["mu"]),
        })
        return cost

    for i in range(n_days):
        day_pnl = 0.0
        # 1) mark open positions to today's close and accrue borrow on yesterday's short notional
        if i > 0:
            for name, pos in positions.items():
                a0, a1, b0, b1 = pa[name][i - 1], pa[name][i], pb[name][i - 1], pb[name][i]
                gross = pos["sh_a"] * (a1 - a0) + pos["sh_b"] * (b1 - b0)
                short_notional = max(-pos["sh_a"], 0.0) * a0 + max(-pos["sh_b"], 0.0) * b0
                bc = borrow_daily * short_notional
                pos["gross_pnl"] += gross
                pos["borrow"] += bc
                pair_pnl[name][i] += gross - bc
                day_pnl += gross - bc
                run = pos["gross_pnl"] - pos["commission"] - pos["borrow"]
                pos["peak"] = max(pos["peak"], run)
                pos["max_dd"] = max(pos["max_dd"], pos["peak"] - run)
                adverse = -pos["dir"] * (arr[name]["spread"][i] - pos["x_entry"])
                pos["mae_x"] = max(pos["mae_x"], adverse)
        equity += day_pnl

        # 2) execute the orders decided at yesterday's close, at today's close
        for name, order in list(pending.items()):
            del pending[name]
            if order[0] == "exit" and name in positions:
                equity -= close_position(name, i, order[1], i - 1)
            elif order[0] == "enter" and name not in positions and i < n_days - 1:
                _, direction, s_i = order
                pair = next(p for p in pairs if p.name == name)
                a = arr[name]
                hl, sigma = float(a["half_life"][s_i]), float(a["sigma"][s_i])
                weight = position_weight(sigma, hl, pair.beta, n_pairs, cfg)
                cur_gross = sum(abs(q["sh_a"]) * pa[n][i] + abs(q["sh_b"]) * pb[n][i] for n, q in positions.items())
                room = cfg.max_gross * equity - cur_gross
                gross0 = min(weight * (1.0 + abs(pair.beta)) * equity, room)
                if gross0 <= 1e-9:
                    continue
                not_a = direction * gross0 / (1.0 + abs(pair.beta))
                not_b = -direction * pair.beta * gross0 / (1.0 + abs(pair.beta))
                cost = comm * (abs(not_a) + abs(not_b))
                positions[name] = {
                    "dir": direction, "sh_a": not_a / pa[name][i], "sh_b": not_b / pb[name][i],
                    "signal_i": s_i, "entry_i": i, "z_signal": float(a["z"][s_i]), "hl": hl,
                    "theta": float(a["theta"][s_i]), "mu": float(a["mu"][s_i]),
                    "sigma_eq": float(a["sigma_eq"][s_i]), "x_signal": float(a["spread"][s_i]),
                    "x_entry": float(a["spread"][i]), "stop_z": stop_z_level(hl, cfg),
                    "tstop": time_stop_days(hl, cfg), "weight": abs(not_a) / equity,
                    "gross0": gross0, "equity0": equity, "gross_pnl": 0.0, "commission": cost,
                    "borrow": 0.0, "peak": 0.0, "max_dd": cost, "mae_x": 0.0,
                }
                pair_pnl[name][i] -= cost
                equity -= cost

        # 3) last day: flatten everything; otherwise compute signals for tomorrow
        if i == n_days - 1:
            for name in list(positions):
                equity -= close_position(name, i, "end_of_sample", i)
        else:
            for pair in pairs:
                name = pair.name
                a = arr[name]
                z, hl = a["z"][i], a["half_life"][i]
                valid = bool(np.isfinite(z) and np.isfinite(hl))
                if name in positions:
                    pos = positions[name]
                    d = pos["dir"]
                    if not valid:
                        pending[name], armed[name] = ("exit", "regime_break"), False
                    elif (d > 0 and z > -cfg.exit_z) or (d < 0 and z < cfg.exit_z):
                        pending[name] = ("exit", "reverted")
                    elif (d > 0 and z < -pos["stop_z"]) or (d < 0 and z > pos["stop_z"]):
                        pending[name], armed[name] = ("exit", "stop_loss"), False
                    elif (i + 1) - pos["entry_i"] >= pos["tstop"]:
                        pending[name], armed[name] = ("exit", "time_stop"), False
                else:
                    if valid and abs(z) < cfg.entry_z:
                        armed[name] = True
                    if (valid and armed[name] and cfg.hl_min <= hl <= cfg.hl_max
                            and cfg.entry_z < abs(z) < stop_z_level(float(hl), cfg)):
                        pending[name] = ("enter", -1 if z > 0 else 1, i)

        equity_path[i] = equity
        gross_path[i] = sum(abs(q["sh_a"]) * pa[n][i] + abs(q["sh_b"]) * pb[n][i] for n, q in positions.items()) / equity

    eq = pd.Series(equity_path, index=idx, name="equity")
    rets = eq.pct_change()
    rets.iloc[0] = eq.iloc[0] / cfg.initial_equity - 1.0
    trade_df = pd.DataFrame(trades)
    if len(trade_df):
        trade_df = trade_df.sort_values(["entry_date", "pair"]).reset_index(drop=True)
    return BacktestResult(eq, rets.rename("ret"), trade_df, pd.DataFrame(pair_pnl, index=idx),
                          pd.Series(gross_path, index=idx, name="gross"), cfg)


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def drawdown_series(equity: pd.Series) -> pd.Series:
    """Running drawdown (<= 0) of an equity curve."""
    return equity / equity.cummax() - 1.0


def performance_metrics(returns: pd.Series) -> dict[str, float]:
    """CAGR, annualised vol, Sharpe, Sortino (both with a 0% risk-free rate), max DD and Calmar."""
    r = returns.dropna()
    n = len(r)
    equity = (1.0 + r).cumprod()
    cagr = float(equity.iloc[-1] ** (TRADING_DAYS / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS))
    downside = float(math.sqrt((np.minimum(r, 0.0) ** 2).mean()) * math.sqrt(TRADING_DAYS))
    ann_mean = float(r.mean() * TRADING_DAYS)
    mdd = float(drawdown_series(pd.concat([pd.Series([1.0]), equity])).min())
    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": ann_mean / vol if vol > 0 else float("nan"),
        "sortino": ann_mean / downside if downside > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
    }


def trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    """Trade-level statistics: count, win rate, duration against the predicted half-life."""
    if trades is None or len(trades) == 0:
        return {"n_trades": 0, "win_rate": float("nan"), "avg_duration_days": float("nan"),
                "avg_half_life_entry": float("nan"), "duration_over_half_life": float("nan"),
                "avg_net_return_on_gross": float("nan"), "profit_factor": float("nan")}
    wins = trades["net_pnl"] > 0
    gains, losses = trades.loc[wins, "net_pnl"].sum(), -trades.loc[~wins, "net_pnl"].sum()
    return {
        "n_trades": int(len(trades)),
        "win_rate": float(wins.mean()),
        "avg_duration_days": float(trades["duration_days"].mean()),
        "avg_half_life_entry": float(trades["half_life_entry"].mean()),
        "duration_over_half_life": float((trades["duration_days"] / trades["half_life_entry"]).mean()),
        "avg_net_return_on_gross": float(trades["net_return_on_gross"].mean()),
        "profit_factor": float(gains / losses) if losses > 0 else float("inf"),
    }


def buy_and_hold(prices: pd.Series, start: pd.Timestamp) -> pd.Series:
    """Daily returns of holding one asset from the first out-of-sample close onward.

    The first day's return is 0 so the curve starts at 1.0 on the same date as the strategy.
    """
    p = prices[prices.index >= start]
    r = p.pct_change()
    r.iloc[0] = 0.0
    return r


# --------------------------------------------------------------------------------------------
# Half-life diagnostics on the trades
# --------------------------------------------------------------------------------------------
def ou_first_passage_median(theta: float, z0: float, n_paths: int = 2000, seed: int = 42) -> float:
    """OU-model median number of days until a deviation of ``z0`` sigmas first halves.

    This is a *first-passage* time, which is shorter than the half-life: the half-life is when
    the *expected* deviation has halved, but noise lets individual paths touch the level sooner.
    Computed by Monte Carlo on the standardised process with daily exact steps.
    """
    if not (theta > 0 and np.isfinite(theta)):
        return float("nan")
    rng = np.random.default_rng(seed)
    horizon = int(min(max(20, 12 * math.log(2) / theta), 2000))
    decay, step = math.exp(-theta), math.sqrt(1.0 - math.exp(-2.0 * theta))
    z = np.full(n_paths, abs(z0))
    hit = np.full(n_paths, np.nan)
    for k in range(1, horizon + 1):
        z = z * decay + step * rng.standard_normal(n_paths)
        newly = np.isnan(hit) & (z <= 0.5 * abs(z0))
        hit[newly] = k
        if not np.isnan(hit).any():
            break
    hit[np.isnan(hit)] = horizon
    return float(np.median(hit))


def add_half_reversion_times(trades: pd.DataFrame, signals: dict[str, pd.DataFrame], max_horizon: int = 250) -> pd.DataFrame:
    """Add realised time-to-half-reversion columns to a trade log.

    For each trade the deviation at the signal date is d0 = X_s - mu_s (mu frozen at the signal).
    * ``half_rev_days_in_trade``: first k >= 1 with |X_{s+k} - mu_s| <= |d0|/2 (or a sign flip)
      while the trade was still open; NaN if the trade ended first (censored).
    * ``half_rev_days_posthoc``: same, but following the spread for up to ``max_horizon`` days
      regardless of when the trade was closed. Evaluation-only: it never feeds a trading decision.
    * ``ou_fpt_median_days``: the OU model's median first-passage time for the same z and theta.
    """
    if len(trades) == 0:
        return trades
    out = trades.copy()
    in_trade, posthoc, fpt = [], [], []
    for row in out.itertuples(index=False):
        x = signals[row.pair]["spread"]
        s = x.index.get_loc(row.signal_date)
        e = x.index.get_loc(row.exit_date)
        d0 = row.spread_signal - row.mu_entry
        path = (x.to_numpy()[s + 1: s + 1 + max_horizon] - row.mu_entry) / d0
        hits = np.nonzero(path <= 0.5)[0]
        k = int(hits[0]) + 1 if len(hits) else np.nan
        posthoc.append(k)
        in_trade.append(k if (not np.isnan(k) and s + k <= e) else np.nan)
        fpt.append(ou_first_passage_median(row.theta_entry, row.z_signal))
    out["half_rev_days_in_trade"] = in_trade
    out["half_rev_days_posthoc"] = posthoc
    out["ou_fpt_median_days"] = fpt
    return out


def decay_curve(trades: pd.DataFrame, signals: dict[str, pd.DataFrame], max_half_lives: float = 4.0, step: float = 0.25) -> pd.DataFrame:
    """Average normalised deviation after each entry signal, with time measured in half-lives.

    For trade i with entry half-life HL_i, the deviation ratio (X_{s+k} - mu_s) / (X_s - mu_s) is
    sampled at k = round(tau * HL_i) for tau = 0, step, ..., max_half_lives. If the OU model with
    the entry-date parameters were right, the cross-trade mean would follow 2^(-tau) and cross 0.5
    at tau = 1. Evaluation-only: it follows the spread after the trade has been closed.
    """
    taus = np.arange(0.0, max_half_lives + 1e-9, step)
    real = np.full((len(trades), len(taus)), np.nan)
    for j, row in enumerate(trades.itertuples(index=False)):
        x = signals[row.pair]["spread"].to_numpy()
        s = signals[row.pair].index.get_loc(row.signal_date)
        d0 = row.spread_signal - row.mu_entry
        for m, tau in enumerate(taus):
            k = s + int(round(tau * row.half_life_entry))
            if k < len(x):
                real[j, m] = (x[k] - row.mu_entry) / d0
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, med = np.nanmean(real, axis=0), np.nanmedian(real, axis=0)
    return pd.DataFrame({"half_lives": taus, "realised_mean": mean, "realised_median": med,
                         "predicted": 0.5 ** taus, "n": (~np.isnan(real)).sum(axis=0)})


def half_life_drawdown_test(trades: pd.DataFrame, hl_split: float) -> dict[str, float]:
    """Test the claim that long-half-life trades need more room.

    Splits trades at ``hl_split`` days (entry half-life) and compares the maximum adverse
    excursion, in entry sigma units and in % of leg-A notional, and the worst running loss per
    trade as % of equity. Also returns the Spearman rank correlation of entry half-life with each.
    """
    from scipy.stats import spearmanr

    out: dict[str, float] = {"hl_split": hl_split, "n_trades": float(len(trades))}
    if len(trades) < 4:
        return out
    short, long_ = trades[trades["half_life_entry"] <= hl_split], trades[trades["half_life_entry"] > hl_split]
    out["n_short"], out["n_long"] = float(len(short)), float(len(long_))
    for col, key in (("mae_sigma", "mae_sigma"), ("mae_spread_pct", "mae_pct"),
                     ("max_trade_drawdown_on_equity", "dd_equity"), ("max_trade_drawdown_on_gross", "dd_gross")):
        scale = 100.0 if col.startswith("max_trade") else 1.0
        out[f"{key}_short_mean"] = float(short[col].mean() * scale) if len(short) else float("nan")
        out[f"{key}_long_mean"] = float(long_[col].mean() * scale) if len(long_) else float("nan")
        out[f"{key}_short_max"] = float(short[col].max() * scale) if len(short) else float("nan")
        out[f"{key}_long_max"] = float(long_[col].max() * scale) if len(long_) else float("nan")
        rho, p = spearmanr(trades["half_life_entry"], trades[col])
        out[f"{key}_spearman"], out[f"{key}_spearman_p"] = float(rho), float(p)
    return out


def pair_drawdowns(result: BacktestResult) -> pd.DataFrame:
    """Per-pair cumulative net P&L statistics (in % of initial equity) from a backtest."""
    rows = []
    for name in result.pair_pnl.columns:
        cum = result.pair_pnl[name].cumsum()
        dd = (cum - cum.cummax()).min()
        t = result.trades[result.trades["pair"] == name] if len(result.trades) else result.trades
        rows.append({
            "pair": name, "n_trades": len(t), "net_pnl_pct_equity": 100 * cum.iloc[-1],
            "max_drawdown_pct_equity": 100 * dd,
            "avg_gross_frac": float(t["gross_frac_of_equity"].mean()) if len(t) else np.nan,
            "avg_half_life_entry": float(t["half_life_entry"].mean()) if len(t) else np.nan,
            "worst_trade_mae_spread_pct": float(t["mae_spread_pct"].max()) if len(t) else np.nan,
            "avg_trade_mae_spread_pct": float(t["mae_spread_pct"].mean()) if len(t) else np.nan,
            "worst_trade_drawdown_on_gross_pct": float(100 * t["max_trade_drawdown_on_gross"].max()) if len(t) else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Sensitivity
# --------------------------------------------------------------------------------------------
def sensitivity_grid(
    prices: pd.DataFrame, pairs: list[PairSpec], start: pd.Timestamp, cfg: BacktestConfig,
    signals: dict[str, pd.DataFrame], entry_zs: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
    time_mults: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0),
) -> pd.DataFrame:
    """Re-run the backtest over entry z-threshold x time-stop multiple. One row per cell."""
    rows = []
    for ez in entry_zs:
        for tm in time_mults:
            res = run_backtest(prices, pairs, start, replace(cfg, entry_z=ez, time_stop_mult=tm), signals)
            rows.append({"entry_z": ez, "time_stop_mult": tm, **performance_metrics(res.returns),
                         "n_trades": len(res.trades),
                         "win_rate": float((res.trades["net_pnl"] > 0).mean()) if len(res.trades) else np.nan})
    return pd.DataFrame(rows)


def cost_stress(
    prices: pd.DataFrame, pairs: list[PairSpec], start: pd.Timestamp, cfg: BacktestConfig,
    signals: dict[str, pd.DataFrame], multipliers: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
) -> pd.DataFrame:
    """Re-run with commission+slippage and borrow multiplied by each stress factor (0 = gross)."""
    rows = []
    for m in multipliers:
        res = run_backtest(prices, pairs, start, replace(cfg, cost_mult=m), signals)
        total_cost = float(res.trades[["commission", "borrow"]].sum().sum()) if len(res.trades) else 0.0
        rows.append({"cost_mult": m, "commission_bps_per_side": cfg.commission_bps * m,
                     "borrow_bps_per_year": cfg.borrow_bps * m, **performance_metrics(res.returns),
                     "n_trades": len(res.trades), "total_costs_pct_equity": 100 * total_cost})
    return pd.DataFrame(rows)
