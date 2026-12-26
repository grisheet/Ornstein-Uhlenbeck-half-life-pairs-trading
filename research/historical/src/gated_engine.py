"""Copy of model/backtest.py run_backtest with only an optional boolean gate on entries."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pairs import PairSpec
from backtest import (BacktestConfig, BacktestResult, prepare_signals, position_weight,
                      time_stop_days, stop_z_level, TRADING_DAYS)

def run_backtest(
    prices: pd.DataFrame,
    pairs: list[PairSpec],
    start: pd.Timestamp,
    cfg: BacktestConfig = BacktestConfig(),
    signals: dict[str, pd.DataFrame] | None = None,
    gate: dict[str, np.ndarray] | None = None,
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
                    if (valid and armed[name] and (gate is None or gate[name][i])
                            and cfg.hl_min <= hl <= cfg.hl_max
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
