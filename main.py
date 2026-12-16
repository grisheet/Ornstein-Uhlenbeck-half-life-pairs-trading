"""End-to-end pipeline: data -> pair selection -> OU fit -> rolling stability -> backtest -> report.

Usage:
    python main.py              # uses cached prices in ./data if present (exactly reproducible)
    python main.py --refresh    # re-download from Yahoo Finance up to today
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import report
from backtest import (BacktestConfig, BacktestResult, add_half_reversion_times, buy_and_hold, cost_stress,
                      decay_curve, half_life_drawdown_test, pair_drawdowns, performance_metrics,
                      prepare_signals, prepare_static_signals, run_backtest, sensitivity_grid, trade_metrics)
from data import BENCHMARK, candidate_pairs, download_prices, split_formation_trading
from ou import (OUFit, fit_ou_ols, flag_regime_breaks, half_life_drift_summary, passes_half_life_filter,
                rolling_half_life_null, validate_ou)
from pairs import PairSpec, build_spread, select_pairs

SEED: int = 42
HERE = Path(__file__).resolve().parent

RUN_LABELS: dict[str, tuple[str, str]] = {
    "sel_hl": ("selected", "half_life_sized"),
    "sel_fixed": ("selected", "fixed_size"),
    "exp_hl": ("exploratory", "half_life_sized"),
    "exp_fixed": ("exploratory", "fixed_size"),
    "sel_static_hl": ("selected", "robustness_static_params_half_life_sized"),
    "sel_static_fixed": ("selected", "robustness_static_params_fixed_size"),
}
MAIN_RUNS: tuple[str, ...] = ("sel_hl", "sel_fixed", "exp_hl", "exp_fixed")


def _half_reversion_summary(trades: pd.DataFrame) -> dict[str, float]:
    """Realised time-to-half-reversion against the OU prediction for one trade log."""
    if len(trades) == 0:
        return {"n_trades": 0}
    reached = trades["half_rev_days_in_trade"].notna()
    post = trades["half_rev_days_posthoc"]
    return {
        "n_trades": int(len(trades)),
        "pct_reached_half_in_trade": float(100 * reached.mean()),
        "median_days_to_half_in_trade": float(trades.loc[reached, "half_rev_days_in_trade"].median()) if reached.any() else float("nan"),
        "pct_reached_half_posthoc": float(100 * post.notna().mean()),
        "median_days_to_half_posthoc": float(post.median()) if post.notna().any() else float("nan"),
        "median_half_life_entry": float(trades["half_life_entry"].median()),
        "median_ou_first_passage_days": float(trades["ou_fpt_median_days"].median()),
        "median_ratio_posthoc_to_half_life": float((post / trades["half_life_entry"]).median()),
        "median_ratio_posthoc_to_ou_first_passage": float((post / trades["ou_fpt_median_days"]).median()),
        "pct_reverted_exits_gap_half_closed": float(100 * (trades.loc[trades["exit_reason"] == "reverted", "gap_closed_frac"] >= 0.5).mean())
        if (trades["exit_reason"] == "reverted").any() else float("nan"),
    }


def run(output_dir: Path = HERE, refresh: bool = False, cfg: BacktestConfig = BacktestConfig(),
        make_report: bool = True, verbose: bool = True) -> dict:
    """Run the whole study and return a context dict with every intermediate result."""
    np.random.seed(SEED)
    csv_dir, chart_dir = output_dir / "csv", output_dir / "charts"
    csv_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    # 1) Data and split -----------------------------------------------------------------------
    pdata = download_prices(cache_dir=output_dir / "data", refresh=refresh)
    prices = pdata.prices
    formation, trading = split_formation_trading(prices)
    split_date, formation_end = trading.index[0], formation.index[-1]
    log(f"[data] {prices.shape[1]} tickers, {len(prices)} days {prices.index[0].date()} -> {prices.index[-1].date()}")
    log(f"[data] formation {formation.index[0].date()} -> {formation_end.date()} ({len(formation)} d); "
        f"trading {split_date.date()} -> {trading.index[-1].date()} ({len(trading)} d)")

    # 2) Pair selection (formation only) ------------------------------------------------------
    table, selected = select_pairs(formation, candidate_pairs(pdata.substitutions), 0.05, cfg.hl_min, cfg.hl_max)
    all_specs = {r.pair: PairSpec(r.group, r.A, r.B, r.alpha, r.beta) for r in table.itertuples()}
    # Exploratory set: every pair whose formation half-life passes the filter, cointegrated or not.
    # Used ONLY for diagnostics that need a wider range of half-lives; never the headline result.
    exploratory = [all_specs[r.pair] for r in table.itertuples() if r.hl_filter_pass]
    fallback_used = False
    if not selected:  # nothing passed: trade the exploratory set, loudly flagged in the report
        selected, fallback_used = exploratory[:3], True
    table["set"] = np.where(table["pair"].isin([p.name for p in selected]), "selected",
                            np.where(table["pair"].isin([p.name for p in exploratory]), "exploratory", "rejected"))
    table.to_csv(csv_dir / "pair_selection.csv", index=False)
    log(f"[pairs] selected: {[p.name for p in selected]}; exploratory: {[p.name for p in exploratory]}")

    # 3) OU fit, cross-check and simulation-based validation (formation only) ------------------
    fits: dict[str, OUFit] = {}
    validations: dict[str, dict] = {}
    nulls: dict[str, dict] = {}
    ou_rows = []
    for name, spec in all_specs.items():
        spread = build_spread(formation, spec)
        fit = fit_ou_ols(spread)
        fits[name] = fit
        ok, reason = passes_half_life_filter(fit, cfg.hl_min, cfg.hl_max)
        row = {"pair": name, "set": table.loc[table["pair"] == name, "set"].iloc[0], **fit.to_dict(),
               "theta_se_annual": fit.theta_se_daily * 252,
               "theta_ci_low_annual": fit.theta_ci_low_daily * 252, "theta_ci_high_annual": fit.theta_ci_high_daily * 252,
               "half_life_ols_minus_ar1": fit.half_life - fit.half_life_ar1,
               "hl_filter_pass": ok, "hl_filter_reason": reason}
        if fit.b < 0:
            val = validate_ou(spread, fit, n_paths=500, n_lags=60, seed=SEED)
            validations[name] = val
            nulls[name] = rolling_half_life_null(fit, cfg.window, 5000, SEED)
            row.update({k: val[k] for k in ("var_empirical", "var_stationary", "var_sim_mean", "var_sim_p05", "var_sim_p95",
                                            "var_ratio_emp_to_stationary", "var_empirical_pctile_in_sim",
                                            "acf_rmse_emp_vs_sim", "acf_frac_inside_band")})
            for lag in (1, 5, 20, 60):
                row[f"acf_emp_lag{lag}"] = float(val["acf_empirical"][lag])
                row[f"acf_sim_lag{lag}"] = float(val["acf_sim_mean"][lag])
        ou_rows.append(row)
    ou_table = pd.DataFrame(ou_rows)
    ou_table.to_csv(csv_dir / "ou_parameters.csv", index=False)

    # 4) Rolling stability ----------------------------------------------------------------------
    union = list({p.name: p for p in selected + exploratory}.values())
    signals = prepare_signals(prices, union, cfg.window)
    breaks_full, drift_rows = {}, []
    for p in union:
        roll, null = signals[p.name], nulls[p.name]
        breaks_full[p.name] = flag_regime_breaks(roll, null["p01"], null["p99"])
        oos, brk = roll.loc[split_date:], breaks_full[p.name].loc[split_date:]
        runs = (brk["any"] & ~brk["any"].shift(1, fill_value=False)).sum()
        drift_rows.append({
            "pair": p.name, "formation_half_life": fits[p.name].half_life,
            "formation_hl_ci_low": fits[p.name].half_life_ci_low, "formation_hl_ci_high": fits[p.name].half_life_ci_high,
            **{f"oos_{k}": v for k, v in half_life_drift_summary(oos, cfg.hl_min, cfg.hl_max).items()},
            "null_hl_p01": null["p01"], "null_hl_median": null["median"], "null_hl_p99": null["p99"],
            "null_p95_over_p05": null["p95"] / null["p05"], "null_pct_no_mean_reversion": null["pct_no_mean_reversion"],
            "oos_pct_days_flagged": float(100 * brk["any"].mean()), "oos_n_break_episodes": int(runs),
            "oos_pct_outside_null_band": float(100 * brk["outside_null"].mean()),
        })
    drift = pd.DataFrame(drift_rows)
    drift.to_csv(csv_dir / "rolling_half_life_stability.csv", index=False)

    # 5) Backtests (out-of-sample only) ---------------------------------------------------------
    results: dict[str, BacktestResult] = {
        "sel_hl": run_backtest(prices, selected, split_date, cfg, signals),
        "sel_fixed": run_backtest(prices, selected, split_date, cfg.fixed_size(), signals),
        "exp_hl": run_backtest(prices, exploratory, split_date, cfg, signals),
        "exp_fixed": run_backtest(prices, exploratory, split_date, cfg.fixed_size(), signals),
    }
    # Robustness only: same rules, but z from the frozen formation-period OU fit instead of rolling.
    static_signals = prepare_static_signals(prices, selected, fits)
    results["sel_static_hl"] = run_backtest(prices, selected, split_date, cfg, static_signals)
    results["sel_static_fixed"] = run_backtest(prices, selected, split_date, cfg.fixed_size(), static_signals)
    spy_returns = buy_and_hold(prices[BENCHMARK], split_date)
    # Export the same daily paths used by report.plot_equity and plot_rolling_half_life.
    equity = pd.DataFrame({key: results[key].equity for key in MAIN_RUNS})
    equity["SPY"] = (1.0 + spy_returns).cumprod()
    equity.to_csv(csv_dir / "equity_curves.csv", index_label="date")
    pd.DataFrame({p.name: signals[p.name]["half_life"] for p in exploratory}).dropna(
        how="all").to_csv(csv_dir / "rolling_half_life.csv", index_label="date")

    trades = {k: add_half_reversion_times(r.trades, static_signals if "static" in k else signals)
              for k, r in results.items()}

    perf_rows = []
    for key, res in results.items():
        t = trades[key]
        costs = float(t[["commission", "borrow"]].sum().sum()) if len(t) else 0.0
        perf_rows.append({"universe": RUN_LABELS[key][0], "variant": RUN_LABELS[key][1],
                          "pairs": " ".join(res.pair_pnl.columns), **performance_metrics(res.returns), **trade_metrics(t),
                          "avg_gross_exposure": float(res.gross_exposure.mean()),
                          "pct_days_in_market": float(100 * (res.gross_exposure > 0).mean()),
                          "total_costs_pct_equity": 100 * costs})
    perf_rows.append({"universe": "benchmark", "variant": f"{BENCHMARK}_buy_and_hold", "pairs": BENCHMARK,
                      **performance_metrics(spy_returns), "n_trades": 1, "avg_gross_exposure": 1.0, "pct_days_in_market": 100.0})
    perf = pd.DataFrame(perf_rows)
    perf.to_csv(csv_dir / "performance_metrics.csv", index=False)

    trades["sel_hl"].to_csv(csv_dir / "trade_log.csv", index=False)
    all_trades = pd.concat([t.assign(universe=RUN_LABELS[k][0], variant=RUN_LABELS[k][1]) for k, t in trades.items() if len(t)],
                           ignore_index=True)
    all_trades.to_csv(csv_dir / "trade_log_all_variants.csv", index=False)

    half_rev = pd.DataFrame(
        [{"universe": RUN_LABELS[k][0], "variant": RUN_LABELS[k][1], "pair": "all", **_half_reversion_summary(trades[k])}
         for k in MAIN_RUNS]
        + [{"universe": "exploratory", "variant": "half_life_sized", "pair": name, **_half_reversion_summary(t)}
           for name, t in trades["exp_hl"].groupby("pair", sort=False)])
    half_rev.to_csv(csv_dir / "half_reversion_vs_ou.csv", index=False)

    hl_dd = {k: half_life_drawdown_test(trades[k], cfg.hl_ref) for k in MAIN_RUNS}
    # SPY/IVV has a spread roughly 100x less volatile than the equity pairs and supplies most of the
    # short-half-life trades, so the same test is repeated without it.
    for k in ("exp_hl", "exp_fixed"):
        hl_dd[f"{k}_ex_spy_ivv"] = half_life_drawdown_test(trades[k][trades[k]["pair"] != "SPY/IVV"], cfg.hl_ref)
    pd.DataFrame([{"run": k, **v} for k, v in hl_dd.items()]).to_csv(
        csv_dir / "half_life_vs_drawdown_test.csv", index=False)
    pair_dd = pd.concat([pair_drawdowns(results[k]).assign(universe=RUN_LABELS[k][0], variant=RUN_LABELS[k][1],
                                                           formation_half_life=lambda d: d["pair"].map(lambda n: fits[n].half_life))
                         for k in MAIN_RUNS], ignore_index=True)
    pair_dd.to_csv(csv_dir / "pair_drawdowns.csv", index=False)

    sens_sel = sensitivity_grid(prices, selected, split_date, cfg, signals)
    sens_exp = sensitivity_grid(prices, exploratory, split_date, cfg, signals)
    pd.concat([sens_sel.assign(universe="selected"), sens_exp.assign(universe="exploratory")]).to_csv(
        csv_dir / "sensitivity_grid.csv", index=False)
    stress_sel = cost_stress(prices, selected, split_date, cfg, signals)
    stress_exp = cost_stress(prices, exploratory, split_date, cfg, signals)
    pd.concat([stress_sel.assign(universe="selected"), stress_exp.assign(universe="exploratory")]).to_csv(
        csv_dir / "cost_stress.csv", index=False)

    decay = decay_curve(trades["exp_hl"], signals)
    decay.to_csv(csv_dir / "decay_vs_ou_prediction.csv", index=False)

    ctx = dict(
        cfg=cfg, seed=SEED, pdata=pdata, prices=prices, formation=formation, trading=trading,
        split_date=split_date, formation_end=formation_end, table=table, selected=selected,
        exploratory=exploratory, chart_pairs=selected, fallback_used=fallback_used, fits=fits,
        validations=validations, nulls=nulls, ou_table=ou_table, signals=signals, breaks_full=breaks_full,
        drift=drift, results=results, spy_returns=spy_returns, trades=trades, perf=perf, half_rev=half_rev,
        hl_dd=hl_dd, pair_dd=pair_dd, sens_sel=sens_sel, sens_exp=sens_exp, stress_sel=stress_sel,
        stress_exp=stress_exp, decay=decay,
    )
    if make_report:
        report.make_charts(ctx, chart_dir)
        report.write_report(ctx, output_dir / "REPORT.md")
        log(f"[report] charts -> {chart_dir}, CSVs -> {csv_dir}, report -> {output_dir / 'REPORT.md'}")
    return ctx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="re-download prices instead of using the cache")
    parser.add_argument("--output", type=Path, default=HERE, help="output directory (default: this folder)")
    args = parser.parse_args()
    ctx = run(args.output, args.refresh)
    cols = ["universe", "variant", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "n_trades", "win_rate"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(ctx["perf"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
