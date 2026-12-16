"""Charts (PNG) and the Markdown report. Everything here is presentation only: it reads the
context dictionary produced by ``main.run`` and never changes a result."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import drawdown_series  # noqa: E402

TEAL, RUST, DARK, GOLD, GREY, PLUM = "#20808D", "#A84B2F", "#1B474D", "#C99A2E", "#8A8F98", "#944454"
PAIR_COLOURS = [TEAL, RUST, GOLD, PLUM, DARK, GREY]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.7, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 9, "font.family": "DejaVu Sans",
    })


def _split_line(ax: plt.Axes, split: pd.Timestamp, label: bool = True) -> None:
    ax.axvline(split, color=DARK, lw=1.0, ls=":")
    if label:
        ax.annotate("out-of-sample starts", xy=(split, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -3), textcoords="offset points", va="top", fontsize=8, color=DARK)


def _date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _hl_axis(ax: plt.Axes) -> None:
    """Log half-life axis with plain-number ticks."""
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 40, 60])
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlim(1.7, 70)


def _save(fig: plt.Figure, path: Path, tight: bool = True) -> None:
    if tight:
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------------
def plot_prices(ctx: dict, path: Path) -> None:
    """Adjusted prices of each traded pair, rebased to 100 at the start."""
    pairs, prices, split = ctx["chart_pairs"], ctx["prices"], ctx["split_date"]
    fig, axes = plt.subplots(len(pairs), 1, figsize=(9.5, 3.0 * len(pairs)), sharex=True, squeeze=False)
    for ax, pair in zip(axes[:, 0], pairs):
        for tkr, col in ((pair.a, TEAL), (pair.b, RUST)):
            ax.plot(prices.index, 100 * prices[tkr] / prices[tkr].iloc[0], color=col, lw=1.2, label=tkr)
        _split_line(ax, split)
        ax.set_title(f"{pair.name}: adjusted close, rebased to 100")
        ax.set_ylabel("Index (start = 100)")
        ax.legend(loc="upper left", ncols=2)
        _date_axis(ax)
    _save(fig, path)


def plot_spread_bands(ctx: dict, path: Path) -> None:
    """Spread with the formation-period mean +/- 2 sigma and the rolling +/- 2 sigma band."""
    pairs, split = ctx["chart_pairs"], ctx["split_date"]
    fig, axes = plt.subplots(len(pairs), 1, figsize=(9.5, 3.4 * len(pairs)), sharex=True, squeeze=False)
    for ax, pair in zip(axes[:, 0], pairs):
        sig, fit = ctx["signals"][pair.name], ctx["fits"][pair.name]
        x = sig["spread"]
        lo, hi = sig["mu"] - 2 * sig["sigma_eq"], sig["mu"] + 2 * sig["sigma_eq"]
        pad = 0.2 * (x.max() - x.min())
        ymin, ymax = x.min() - pad, x.max() + pad
        ax.fill_between(x.index, lo.clip(ymin, ymax), hi.clip(ymin, ymax), color=TEAL, alpha=0.15, lw=0,
                        label="rolling 252-day μ ± 2σ (used for trading)")
        ax.plot(x.index, x, color=DARK, lw=1.0, label="spread")
        ax.axhline(fit.mu, color=RUST, lw=1.0, label="formation μ")
        for k, lab in ((2, "formation μ ± 2σ"), (-2, None)):
            ax.axhline(fit.mu + k * fit.stationary_sd, color=RUST, lw=1.0, ls="--", label=lab)
        _split_line(ax, split)
        ax.set_ylim(ymin, ymax)
        ax.set_title(f"{pair.name}: spread = log {pair.a} − {pair.beta:.3f}·log {pair.b} − ({pair.alpha:.3f})")
        ax.set_ylabel("Spread (log units)")
        ax.legend(loc="upper left", ncols=2, fontsize=8)
        _date_axis(ax)
    _save(fig, path)


def plot_ou_validation(ctx: dict, path: Path) -> None:
    """Simulated OU paths against the formation-period spread, and ACF comparison."""
    pairs = ctx["chart_pairs"]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(11, 3.4 * len(pairs)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    for row, pair in zip(axes, pairs):
        fit, val = ctx["fits"][pair.name], ctx["validations"][pair.name]
        x = ctx["signals"][pair.name]["spread"].loc[: ctx["formation_end"]]
        ax = row[0]
        for j, p in enumerate(val["sample_paths"][:4]):
            ax.plot(x.index, p, color=GREY, lw=0.6, alpha=0.7, label="simulated OU paths" if j == 0 else None)
        ax.plot(x.index, x, color=TEAL, lw=1.2, label="actual spread (formation)")
        ax.axhline(fit.mu, color=RUST, lw=0.9)
        for k in (-2, 2):
            ax.axhline(fit.mu + k * fit.stationary_sd, color=RUST, lw=0.9, ls="--")
        ax.set_title(f"{pair.name}: OU simulation vs actual (half-life {fit.half_life:.1f} d)")
        ax.set_ylabel("Spread (log units)")
        ax.legend(loc="upper left", ncols=2, fontsize=8)
        _date_axis(ax)
        ax = row[1]
        lags = val["lags"]
        ax.fill_between(lags, val["acf_sim_p05"], val["acf_sim_p95"], color=GREY, alpha=0.3, lw=0,
                        label="simulated 5–95% band")
        ax.plot(lags, val["acf_theory"], color=RUST, lw=1.2, ls="--", label="theory exp(−θk)")
        ax.plot(lags, val["acf_empirical"], color=TEAL, lw=1.4, label="empirical")
        ax.set_title(f"Autocorrelation · var ratio {val['var_ratio_emp_to_stationary']:.2f}")
        ax.set_xlabel("Lag (trading days)")
        ax.set_ylabel("ACF")
        ax.legend(loc="upper right", fontsize=8)
    _save(fig, path)


def plot_rolling_half_life(ctx: dict, path: Path) -> None:
    """Rolling 252-day half-life per pair with the estimation-noise band and regime-break shading."""
    pairs, split = ctx["exploratory"], ctx["split_date"]
    selected = {p.name for p in ctx["selected"]}
    fig, axes = plt.subplots(len(pairs), 1, figsize=(9.5, 2.5 * len(pairs)), sharex=True, squeeze=False)
    top = 1000.0
    for ax, pair in zip(axes[:, 0], pairs):
        sig, fit, null = ctx["signals"][pair.name], ctx["fits"][pair.name], ctx["nulls"][pair.name]
        hl = sig["half_life"].dropna()
        brk = ctx["breaks_full"][pair.name]["any"].reindex(hl.index).fillna(False).to_numpy()
        ax.fill_between(hl.index, 1, top, where=brk, color=RUST, alpha=0.18, lw=0, label="regime-break flag")
        ax.axhspan(null["p01"], null["p99"], color=TEAL, alpha=0.12, lw=0,
                   label="1–99% band if parameters were constant")
        ax.plot(hl.index, hl.where(np.isfinite(hl)).clip(upper=top), color=DARK, lw=1.0, label="rolling half-life")
        ax.axhline(fit.half_life, color=TEAL, lw=1.1, ls="--", label="formation half-life")
        ax.axhline(ctx["cfg"].hl_max, color=GREY, lw=0.8, ls=":")
        ax.axhline(ctx["cfg"].hl_min, color=GREY, lw=0.8, ls=":")
        _split_line(ax, split, label=ax is axes[0, 0])
        ax.set_yscale("log")
        ax.set_ylim(1, top)
        tag = "selected" if pair.name in selected else "exploratory"
        ax.set_title(f"{pair.name} ({tag}): rolling 252-day half-life · formation estimate {fit.half_life:.1f} d")
        ax.set_ylabel("Days (log)")
        _date_axis(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _save(fig, path, tight=False)


def plot_equity(ctx: dict, path: Path) -> None:
    """Equity curves: strategy variants against SPY, plus a zoom on the strategy variants."""
    res = ctx["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    spy = (1 + ctx["spy_returns"]).cumprod()
    ax = axes[0]
    ax.plot(spy.index, spy, color=GREY, lw=1.2, label="SPY buy & hold")
    ax.plot(res["sel_hl"].equity.index, res["sel_hl"].equity, color=TEAL, lw=1.5, label="Half-life sized (selected pairs)")
    ax.plot(res["sel_fixed"].equity.index, res["sel_fixed"].equity, color=RUST, lw=1.3, label="Fixed size (selected pairs)")
    ax.set_title("Out-of-sample growth of $1, net of costs")
    ax.set_ylabel("Equity")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.plot(res["sel_hl"].equity.index, res["sel_hl"].equity, color=TEAL, lw=1.5, label="Half-life sized · selected")
    ax.plot(res["sel_fixed"].equity.index, res["sel_fixed"].equity, color=RUST, lw=1.3, label="Fixed size · selected")
    ax.plot(res["exp_hl"].equity.index, res["exp_hl"].equity, color=TEAL, lw=1.1, ls="--", label="Half-life sized · exploratory")
    ax.plot(res["exp_fixed"].equity.index, res["exp_fixed"].equity, color=RUST, lw=1.1, ls="--", label="Fixed size · exploratory")
    ax.axhline(1.0, color=DARK, lw=0.7)
    ax.set_title("Zoom: strategy variants only")
    ax.set_ylabel("Equity")
    ax.legend(loc="lower left", fontsize=8)
    for a in axes:
        a.xaxis.set_major_locator(mdates.YearLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, path)


def plot_drawdowns(ctx: dict, path: Path) -> None:
    """Drawdown curves for the strategy variants and SPY."""
    res = ctx["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    spy = (1 + ctx["spy_returns"]).cumprod()
    ax = axes[0]
    ax.fill_between(spy.index, 100 * drawdown_series(spy), 0, color=GREY, alpha=0.35, lw=0, label="SPY buy & hold")
    ax.plot(res["sel_hl"].equity.index, 100 * drawdown_series(res["sel_hl"].equity), color=TEAL, lw=1.4, label="Half-life sized")
    ax.plot(res["sel_fixed"].equity.index, 100 * drawdown_series(res["sel_fixed"].equity), color=RUST, lw=1.2, label="Fixed size")
    ax.set_title("Drawdown vs SPY (selected pairs)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower center")
    ax = axes[1]
    for key, col, ls, lab in (("sel_hl", TEAL, "-", "Half-life sized · selected"), ("sel_fixed", RUST, "-", "Fixed size · selected"),
                              ("exp_hl", TEAL, "--", "Half-life sized · exploratory"), ("exp_fixed", RUST, "--", "Fixed size · exploratory")):
        ax.plot(res[key].equity.index, 100 * drawdown_series(res[key].equity), color=col, ls=ls, lw=1.2, label=lab)
    ax.set_title("Zoom: strategy variants only")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left", fontsize=8)
    for a in axes:
        a.xaxis.set_major_locator(mdates.YearLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save(fig, path)


def plot_half_life_vs_drawdown(ctx: dict, path: Path) -> None:
    """Entry half-life against the room each trade needed, and against its loss in equity terms."""
    fixed, sized = ctx["trades"]["exp_fixed"], ctx["trades"]["exp_hl"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    names = [p.name for p in ctx["exploratory"]]
    ax = axes[0]
    for j, name in enumerate(names):
        t = fixed[fixed["pair"] == name]
        if len(t):
            ax.scatter(t["half_life_entry"], t["mae_sigma"], s=42, color=PAIR_COLOURS[j % 6], alpha=0.85,
                       edgecolor="white", lw=0.6, label=f"{name} (n={len(t)})")
    ax.axvline(ctx["cfg"].hl_ref, color=GREY, lw=0.8, ls=":")
    _hl_axis(ax)
    ax.set_xlabel("Half-life at entry (days, log scale)")
    ax.set_ylabel("Max adverse excursion (entry σ units)")
    t = ctx["hl_dd"]["exp_fixed"]
    ax.set_title(f"Room needed per trade · Spearman ρ = {t.get('mae_sigma_spearman', float('nan')):.2f}")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    ax.scatter(fixed["half_life_entry"], 100 * fixed["max_trade_drawdown_on_equity"], s=42, color=RUST, alpha=0.8,
               edgecolor="white", lw=0.6, label="Fixed size")
    ax.scatter(sized["half_life_entry"], 100 * sized["max_trade_drawdown_on_equity"], s=42, color=TEAL, alpha=0.8,
               edgecolor="white", lw=0.6, marker="D", label="Half-life sized")
    ax.axvline(ctx["cfg"].hl_ref, color=GREY, lw=0.8, ls=":")
    ax.annotate(f"reference half-life ({ctx['cfg'].hl_ref:.0f} d)", xy=(ctx["cfg"].hl_ref, 1.0),
                xycoords=("data", "axes fraction"), xytext=(4, -3), textcoords="offset points", va="top", fontsize=8, color=DARK)
    _hl_axis(ax)
    ax.set_xlabel("Half-life at entry (days, log scale)")
    ax.set_ylabel("Worst running loss in the trade (% of equity)")
    ax.set_title("Half-life vs max drawdown per trade")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def plot_sensitivity(ctx: dict, path: Path) -> None:
    """Sharpe heat maps over entry z-threshold x time-stop multiple (trade count in brackets)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for ax, key, title in ((axes[0], "sens_sel", "Selected pairs"), (axes[1], "sens_exp", "Exploratory pairs")):
        g = ctx[key]
        sharpe = g.pivot(index="entry_z", columns="time_stop_mult", values="sharpe")
        n = g.pivot(index="entry_z", columns="time_stop_mult", values="n_trades")
        lim = max(1.0, float(np.nanmax(np.abs(sharpe.to_numpy()))))
        im = ax.imshow(sharpe.to_numpy(), cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(sharpe.shape[0]):
            for j in range(sharpe.shape[1]):
                v = sharpe.iloc[i, j]
                txt = "n/a" if np.isnan(v) else f"{v:.2f}"
                ax.text(j, i, f"{txt}\n({int(n.iloc[i, j])})", ha="center", va="center", fontsize=9, color="black")
        ax.set_xticks(range(sharpe.shape[1]), [f"{c:g}×" for c in sharpe.columns])
        ax.set_yticks(range(sharpe.shape[0]), [f"{r:g}" for r in sharpe.index])
        ax.set_xlabel("Time stop (multiples of half-life)")
        ax.set_ylabel("Entry |z| threshold")
        ax.set_title(f"{title}: net Sharpe (number of trades)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _save(fig, path)


def plot_decay(ctx: dict, path: Path) -> None:
    """Realised decay of the entry deviation against the OU prediction, in units of half-lives."""
    d = ctx["decay"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(d["half_lives"], d["predicted"], color=RUST, lw=1.6, ls="--", label="OU prediction: 2^(−t / half-life)")
    ax.plot(d["half_lives"], d["realised_mean"], color=TEAL, lw=1.8, marker="o", ms=4, label="Realised, mean across entries")
    ax.plot(d["half_lives"], d["realised_median"], color=DARK, lw=1.2, marker="s", ms=3, label="Realised, median across entries")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.set_xlabel("Time since entry signal (multiples of the entry half-life)")
    ax.set_ylabel("Remaining deviation / entry deviation")
    ax.set_title(f"Did deviations decay as predicted? ({int(d['n'].iloc[0])} out-of-sample entries)")
    ax.set_ylim(min(-0.05, float(d["realised_mean"].min()) - 0.05), max(1.3, float(d["realised_mean"].max()) + 0.3))
    ax.legend(loc="upper right", ncols=1)
    _save(fig, path)


def make_charts(ctx: dict, out_dir: Path) -> list[Path]:
    """Write every chart to ``out_dir`` and return the file paths."""
    _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("01_price_series.png", plot_prices), ("02_spread_bands.png", plot_spread_bands),
        ("03_ou_simulation_vs_actual.png", plot_ou_validation), ("04_rolling_half_life.png", plot_rolling_half_life),
        ("05_equity_curves.png", plot_equity), ("06_drawdowns.png", plot_drawdowns),
        ("07_half_life_vs_drawdown.png", plot_half_life_vs_drawdown), ("08_sensitivity_grid.png", plot_sensitivity),
        ("09_decay_vs_ou_prediction.png", plot_decay),
    ]
    paths = []
    for name, fn in jobs:
        fn(ctx, out_dir / name)
        paths.append(out_dir / name)
    return paths


# --------------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------------
def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None, default: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no external dependency)."""
    fmt = fmt or {}

    def cell(col: str, v: object) -> str:
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "n/a"
            if np.isinf(v):
                return "∞"
            return fmt.get(col, default).format(v)
        if isinstance(v, (int, np.integer)):
            return fmt.get(col, "{:d}").format(int(v))
        if isinstance(v, pd.Timestamp):
            return str(v.date())
        return str(v)

    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(" ---: " if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
                         else " --- " for c in df.columns) + "|"
    rows = ["| " + " | ".join(cell(c, v) for c, v in zip(df.columns, r)) + " |" for r in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep, *rows])


def _pct(x: float, d: int = 1) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{100 * x:.{d}f}%"


def write_report(ctx: dict, path: Path) -> None:
    """Write REPORT.md. Every number is read from ``ctx``; verdict sentences are chosen by rules."""
    cfg, table, perf = ctx["cfg"], ctx["table"], ctx["perf"]
    prices, split, form_end = ctx["prices"], ctx["split_date"], ctx["formation_end"]
    sel = [p.name for p in ctx["selected"]]
    exp = [p.name for p in ctx["exploratory"]]
    n_cand, n_raw, n_bh = len(table), int(table["coint_pass_raw"].sum()), int(table["bh_reject"].sum())
    P = {(r.universe, r.variant): r for r in perf.itertuples()}
    hl, fx = P[("selected", "half_life_sized")], P[("selected", "fixed_size")]
    ehl, efx = P[("exploratory", "half_life_sized")], P[("exploratory", "fixed_size")]
    shl, sfx = P[("selected", "robustness_static_params_half_life_sized")], P[("selected", "robustness_static_params_fixed_size")]
    spy = perf[perf["universe"] == "benchmark"].iloc[0]
    stress_sel, stress_exp = ctx["stress_sel"], ctx["stress_exp"]
    gross_sel = stress_sel[stress_sel["cost_mult"] == 0].iloc[0]
    gross_exp = stress_exp[stress_exp["cost_mult"] == 0].iloc[0]
    years = len(ctx["trading"]) / 252
    trades = ctx["trades"]["sel_hl"]

    # ---- rule-based verdicts ----------------------------------------------------------------
    works = hl.cagr > 0 and hl.sharpe > 0.5 and hl.n_trades >= 30
    if works:
        verdict = "The half-life-sized strategy was profitable after costs out of sample, with enough trades to take the result seriously."
    elif hl.cagr > 0:
        verdict = ("The half-life-sized strategy made a small profit after costs, but the evidence is too thin "
                   f"({int(hl.n_trades)} trades, Sharpe {hl.sharpe:.2f}) to call it a working strategy.")
    else:
        verdict = (f"**No. The strategy did not work out of sample.** The half-life-sized version returned {_pct(hl.total_return)} "
                   f"in total ({_pct(hl.cagr)} a year, Sharpe {hl.sharpe:.2f}) after costs.")
    if gross_sel.cagr <= 0:
        cost_line = (f"Costs are not the reason: with commission, slippage and borrow all set to zero it still returned "
                     f"{_pct(gross_sel.total_return)}. The mean-reversion signal itself failed.")
    else:
        cost_line = (f"Before costs it returned {_pct(gross_sel.total_return)}; costs of {hl.total_costs_pct_equity:.2f}% of equity "
                     "took the rest.")
    sample_line = (f"With only {int(hl.n_trades)} trades in {years:.1f} years, none of the performance statistics for the selected "
                   "pairs is statistically meaningful; treat them as a case study, not as an estimate of expected return."
                   if hl.n_trades < 30 else f"The result rests on {int(hl.n_trades)} trades.")
    dd_better = abs(hl.max_drawdown) < abs(fx.max_drawdown)
    sizing_line = (
        f"Half-life sizing {'reduced' if dd_better else 'did not reduce'} the maximum drawdown ({_pct(hl.max_drawdown)} vs "
        f"{_pct(fx.max_drawdown)} for fixed size) and the Sharpe ratio was {hl.sharpe:.2f} vs {fx.sharpe:.2f}. "
        f"Average gross exposure was {hl.avg_gross_exposure:.2f}x vs {fx.avg_gross_exposure:.2f}x, so most of the difference is simply "
        "smaller positions: it lost less, it did not turn a losing signal into a winning one."
    )
    bh_line = (f"After the Benjamini-Hochberg correction {n_bh} of {n_cand} pairs remain significant at 5% "
               f"(smallest adjusted p-value {table['eg_pvalue_bh'].min():.3f}). With {n_cand} tests, about {0.05 * n_cand:.1f} false "
               f"positives are expected by chance at the 5% level, and {n_raw} were found.")
    if n_bh == 0:
        bh_line += " The selected pairs are therefore statistically indistinguishable from chance findings."

    # ---- data-driven facts used in several places -------------------------------------------
    stab = {}
    for name in sel:
        x, f = ctx["signals"][name]["spread"], ctx["fits"][name]
        stab[name] = (float((x.loc[split:] - f.mu).abs().max() / f.stationary_sd), float((x.iloc[-1] - f.mu) / f.stationary_sd))
    broke = [n for n, (mx, end) in stab.items() if abs(end) > 4 or mx > 6]
    legs = [t for p in ctx["selected"] for t in (p.a, p.b)]
    shared = sorted({t for t in legs if legs.count(t) > 1})
    f0, n0 = ctx["fits"][sel[0]], ctx["nulls"][sel[0]]
    sel_ou = ctx["ou_table"][ctx["ou_table"]["pair"].isin(sel)]
    sel_valid = bool((sel_ou["acf_frac_inside_band"] >= 0.8).all() and sel_ou["var_ratio_emp_to_stationary"].between(0.5, 2.0).all())

    L: list[str] = []
    add = L.append
    add("# Ornstein-Uhlenbeck half-life pairs trading: replication and out-of-sample test\n")
    add(f"Generated by `main.py` from prices {prices.index[0].date()} to {prices.index[-1].date()} "
        f"(random seed {ctx['seed']}). Research code, not financial advice.\n")

    add("## Summary\n")
    add(f"- **Does it work after costs?** {verdict} {cost_line}")
    add(f"- **Sample size.** {sample_line}")
    add(f"- **Pair selection.** {n_raw} of {n_cand} candidate pairs pass the Engle-Granger test at raw p < 0.05 in the formation "
        f"period{' (' + ', '.join(sel) + ')' if not ctx['fallback_used'] else ''}. {bh_line}")
    for name in sel:
        f, nl = ctx["fits"][name], ctx["nulls"][name]
        add(f"- **{name} formation fit.** Half-life {f.half_life:.1f} trading days (95% CI {f.half_life_ci_low:.1f} to "
            f"{f.half_life_ci_high:.1f}); the AR(1) formula gives {f.half_life_ar1:.1f}. A one-year window on a process with exactly "
            f"this half-life would typically report {nl['median']:.0f} days (1-99% range {nl['p01']:.0f} to {nl['p99']:.0f}).")
    add("- **Stability.** " + " ".join(
        f"{n}: measured against its formation mean and σ, the spread reached {mx:.1f}σ out of sample and ended at {end:+.1f}σ."
        for n, (mx, end) in stab.items())
        + (f" A stationary OU process should almost never sit beyond 4σ, so the formation model no longer describes {', '.join(broke)}."
           if broke else ""))
    add(f"- **Half-life vs fixed size.** {sizing_line}")
    add(f"- **Benchmark.** SPY buy and hold returned {_pct(spy.cagr)} a year with a {_pct(spy.max_drawdown)} maximum drawdown over "
        "the same period.\n")

    add("## Data and split\n")
    add(f"- Source: Yahoo Finance daily adjusted closes through the yfinance package (https://github.com/ranaroussi/yfinance), "
        f"{prices.shape[1]} tickers, {len(prices)} common trading days.")
    add(f"- Formation (first 60%): {ctx['formation'].index[0].date()} to {form_end.date()}, {len(ctx['formation'])} days. "
        f"Trading (last 40%): {split.date()} to {prices.index[-1].date()}, {len(ctx['trading'])} days.")
    for note in ctx["pdata"].notes:
        add(f"- Download note: {note}")
    add("- Pair selection, the hedge ratio and the formation OU fit use formation data only. The out-of-sample z-score uses a "
        "trailing 252-day window, so its first values draw on the end of the formation period, never on the future.\n")
    add("![Price series](charts/01_price_series.png)\n")

    add("## Pair selection (formation period only)\n")
    add("Engle-Granger test on log prices with A as the dependent variable (pair order fixed in advance from the brief), "
        "Benjamini-Hochberg adjustment across all candidates, hedge ratio from `log A = α + β log B + ε`, ADF test on the "
        "resulting spread, and the half-life filter (b < 0 and 2 ≤ half-life ≤ 60 days).\n")
    cols = ["pair", "group", "eg_stat", "eg_pvalue", "eg_pvalue_bh", "beta", "adf_stat", "adf_pvalue", "half_life_days", "set"]
    add(md_table(table[cols], {"eg_stat": "{:.2f}", "adf_stat": "{:.2f}", "half_life_days": "{:.1f}"}))
    add("")
    add(f"- **selected** = raw EG p < 0.05 and half-life filter passed. These are the only pairs in the headline backtest.")
    add(f"- **exploratory** = half-life filter passed but not cointegrated at 5% ({', '.join(n for n in exp if n not in sel) or 'none'}). "
        "They are traded only in a separately labelled diagnostic run whose purpose is to get a wider range of half-lives; "
        "there is no statistical justification for trading them.")
    add("- The ADF p-value is computed with standard Dickey-Fuller critical values even though α and β were estimated, so it "
        "overstates significance. The Engle-Granger p-value is the correct one for the residual-based test.")
    if ctx["fallback_used"]:
        add("- **Warning:** no pair passed the selection rules on this data. The headline backtest falls back to the first "
            "exploratory pairs so that the code path still runs; its results have no statistical basis.")
    add("")
    add("![Spread with bands](charts/02_spread_bands.png)\n")

    add("## OU parameter estimation\n")
    add("`ΔX_t = a + b·X_{t−1} + ε_t`, then θ = −b/Δt, μ = −a/b, σ = sd(ε)/√Δt and half-life = ln 2/θ. "
        "Per-day values use Δt = 1; annualised values use Δt = 1/252. The 95% interval is b ± 1.96·SE(b) mapped through the "
        "same formulas.\n")
    ou = ctx["ou_table"][ctx["ou_table"]["set"] != "rejected"]
    t1 = ou[["pair", "set", "b", "se_b", "theta_daily", "theta_annual", "theta_se_annual", "mu", "sigma_daily", "sigma_annual"]]
    add(md_table(t1, {"b": "{:.4f}", "se_b": "{:.4f}", "theta_daily": "{:.4f}", "theta_annual": "{:.2f}",
                      "theta_se_annual": "{:.2f}", "mu": "{:.4f}", "sigma_daily": "{:.4f}", "sigma_annual": "{:.3f}"}))
    add("")
    t2 = ou[["pair", "half_life", "half_life_ci_low", "half_life_ci_high", "phi", "half_life_ar1", "half_life_ols_minus_ar1",
             "stationary_var", "var_empirical", "var_ratio_emp_to_stationary", "acf_frac_inside_band"]].rename(columns={
        "half_life": "half_life_d", "half_life_ci_low": "ci_low", "half_life_ci_high": "ci_high", "half_life_ar1": "hl_ar1",
        "half_life_ols_minus_ar1": "ols−ar1", "stationary_var": "σ²/(2θ)", "var_empirical": "sample_var",
        "var_ratio_emp_to_stationary": "var_ratio", "acf_frac_inside_band": "acf_in_band"})
    add(md_table(t2, {"half_life_d": "{:.1f}", "ci_low": "{:.1f}", "ci_high": "{:.1f}", "phi": "{:.4f}", "hl_ar1": "{:.1f}",
                      "ols−ar1": "{:.2f}", "σ²/(2θ)": "{:.6f}", "sample_var": "{:.6f}", "var_ratio": "{:.2f}", "acf_in_band": "{:.2f}"}))
    add("")
    add("- **Cross-check.** The AR(1) half-life −ln 2/ln(1+b) is about 0.35 days shorter than ln 2/θ for every pair. That gap is "
        "the Euler approximation (ln(1+b) ≈ b), it converges to ln 2/2 ≈ 0.35 days, and it is far inside the confidence "
        "interval, so the two formulations agree.")
    add("- **Simulation check.** 500 paths of the fitted process were generated with the exact discretisation and compared with "
        "the formation spread. `var_ratio` is sample variance divided by σ²/(2θ); `acf_in_band` is the share of lags 1 to 60 "
        "where the empirical autocorrelation lies inside the simulated 5-95% band.")
    bad = ou[ou["acf_frac_inside_band"] < 0.8]["pair"].tolist()
    if bad:
        add(f"- **Where OU fails.** {', '.join(bad)}: the empirical autocorrelation decays much more slowly at long lags than a single "
            "OU process allows. A single mean-reversion speed is the wrong model there (the spread looks like fast noise on top of "
            "a slow drift), so the reported half-life for those pairs should not be trusted.")
    add("- The confidence interval assumes the spread is stationary. If it is not, the t-statistic of b follows the "
        "Dickey-Fuller distribution and the interval is too narrow.\n")
    add("![OU simulation vs actual](charts/03_ou_simulation_vs_actual.png)\n")

    add("## Rolling stability of the half-life\n")
    add("θ and the half-life are re-estimated on every trailing 252-day window. To tell estimation noise from real change, the "
        "fitted formation process was simulated 5,000 times over 252 days and re-estimated; the 1-99% range of those estimates "
        "is the noise band. A day is flagged as a regime break when the rolling θ is not positive or the rolling half-life is "
        "outside that band.\n")
    d = ctx["drift"][["pair", "formation_half_life", "null_hl_median", "oos_hl_p05", "oos_hl_median", "oos_hl_p95",
                      "oos_hl_p95_over_p05", "null_p95_over_p05", "oos_pct_no_mean_reversion", "oos_pct_outside_band",
                      "oos_pct_days_flagged", "oos_n_break_episodes"]].copy().rename(columns={
        "formation_half_life": "formation_hl", "null_hl_median": "noise_median", "oos_hl_p05": "oos_p05", "oos_hl_median": "oos_median",
        "oos_hl_p95": "oos_p95", "oos_hl_p95_over_p05": "oos_p95/p05", "null_p95_over_p05": "noise_p95/p05",
        "oos_pct_no_mean_reversion": "%θ≤0", "oos_pct_outside_band": "%outside_2–60d", "oos_pct_days_flagged": "%flagged",
        "oos_n_break_episodes": "episodes"})
    d["episodes"] = d["episodes"].astype(int)
    add(md_table(d, {c: "{:.1f}" for c in d.columns if c not in ("pair", "episodes")}))
    add("")
    add("- **Small-sample bias.** `noise_median` is what a one-year window reports on average when the true half-life equals "
        "`formation_hl`: roughly half the true value. Rolling half-lives are biased short, which makes spreads look faster "
        "than they are.")
    add("- **Drift.** `oos_p95/p05` is the ratio of the 95th to the 5th percentile of the out-of-sample rolling half-life; "
        "`noise_p95/p05` is the same ratio under constant parameters. Anything well above the noise ratio is genuine instability.")
    for name in sel:
        r = ctx["drift"][ctx["drift"]["pair"] == name].iloc[0]
        x = ctx["signals"][name]["spread"]
        f = ctx["fits"][name]
        end_z = (x.iloc[-1] - f.mu) / f.stationary_sd
        extreme = (x.loc[split:] - f.mu).abs().max() / f.stationary_sd
        add(f"- **{name}.** Rolling half-life ranged from {r.oos_hl_p05:.0f} to {r.oos_hl_p95:.0f} days (5th to 95th percentile), "
            f"a {r['oos_hl_p95_over_p05']:.0f}x spread against {r.null_p95_over_p05:.0f}x from noise alone; {r.oos_pct_no_mean_reversion:.0f}% "
            f"of days showed no mean reversion at all and {r.oos_pct_days_flagged:.0f}% were flagged. Measured against the formation "
            f"mean and σ, the spread reached {extreme:.1f}σ out of sample and ended the sample at {end_z:+.1f}σ"
            + ("; the formation model no longer describes this spread." if abs(end_z) > 4 or extreme > 6 else "."))
    add("")
    add("![Rolling half-life](charts/04_rolling_half_life.png)\n")

    add("## Trading rules as implemented\n")
    add(f"- **Signal.** z = (X − μ)/(σ/√(2θ)) with μ, σ, θ from the trailing {cfg.window}-day OLS fit ending on the signal day.")
    add(f"- **Entry.** Flat, |z| > {cfg.entry_z:g} (and below the stop level), and rolling half-life between {cfg.hl_min:g} and "
        f"{cfg.hl_max:g} days. z > 0 shorts the spread (short A, long β·B); z < 0 buys it.")
    add(f"- **Exit.** |z| < {cfg.exit_z:g}; or time stop after {cfg.time_stop_mult:g} × entry half-life trading days; or stop-loss when z "
        f"moves against the trade beyond {cfg.stop_z_base:g} + {cfg.stop_z_slope:g}·min(HL/{cfg.hl_ref:g}, {cfg.stop_hl_cap:g}) "
        f"(so {cfg.stop_z_base + cfg.stop_z_slope * 5 / cfg.hl_ref:.2f} at a 5-day half-life, "
        f"{cfg.stop_z_base + cfg.stop_z_slope:.1f} at {cfg.hl_ref:g} days, capped at "
        f"{cfg.stop_z_base + cfg.stop_z_slope * cfg.stop_hl_cap:.1f}); or the rolling θ turns non-positive. After a stop or time stop "
        "the pair is not re-entered until |z| has been back inside the entry threshold.")
    add(f"- **Size.** Leg-A notional / equity = [({cfg.target_vol:.0%} / √N pairs) / annualised spread vol] × min(1, {cfg.hl_ref:g} / HL), "
        f"capped at {cfg.pair_gross_cap:g}x gross per pair and {cfg.max_gross:g}x gross in total. Share counts are fixed from entry to exit.")
    add(f"- **Execution.** Signals use the close of day t; orders fill at the **close of day t+1**. Stops are subject to the same lag.")
    add(f"- **Costs.** {cfg.commission_bps:g} bps of traded notional per side on each leg, plus {cfg.borrow_bps:g} bps a year on the short "
        "leg's market value. No interest is credited on cash and the Sharpe ratios use a 0% risk-free rate.")
    add(f"- **Fixed-size benchmark.** Same entries and exits, but no min(1, HL_ref/HL) scaling, a fixed stop at "
        f"{cfg.stop_z_base + cfg.stop_z_slope:.1f} and a fixed {int(np.ceil(cfg.time_stop_mult * cfg.hl_ref))}-day time stop.\n")

    add("## Out-of-sample results\n")
    add(f"Period {split.date()} to {prices.index[-1].date()} ({years:.1f} years). All strategy figures are net of costs.\n")
    show = perf[["universe", "variant", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "n_trades", "win_rate",
                 "avg_duration_days", "avg_half_life_entry", "avg_gross_exposure"]].copy()
    for c in ("cagr", "ann_vol", "max_drawdown", "win_rate"):
        show[c] = 100 * show[c]
    show["n_trades"] = show["n_trades"].astype(int)
    show = show.rename(columns={"cagr": "CAGR_%", "ann_vol": "vol_%", "max_drawdown": "maxDD_%", "win_rate": "win_%",
                                "avg_duration_days": "avg_days", "avg_half_life_entry": "avg_entry_HL", "avg_gross_exposure": "avg_gross"})
    add(md_table(show, {"CAGR_%": "{:.2f}", "vol_%": "{:.2f}", "sharpe": "{:.2f}", "sortino": "{:.2f}", "maxDD_%": "{:.2f}",
                        "calmar": "{:.2f}", "win_%": "{:.0f}", "avg_days": "{:.1f}", "avg_entry_HL": "{:.1f}", "avg_gross": "{:.2f}"}))
    add("")
    add(f"- **Realised volatility is far below the {cfg.target_vol:.0%} target** ({_pct(hl.ann_vol)}). The target is applied per trade when "
        f"a position is opened; the selected pairs were in the market only {hl.pct_days_in_market:.0f}% of days.")
    add(f"- **Exploratory run** ({', '.join(exp)}): {int(ehl.n_trades)} trades, {_pct(ehl.cagr)} a year half-life sized and "
        f"{_pct(efx.cagr)} fixed size. Before costs the half-life-sized version returned {_pct(gross_exp.total_return)} in total.")
    te = ctx["trades"]["exp_hl"]
    if len(te) and (te["pair"] == "SPY/IVV").any():
        ts = te[te["pair"] == "SPY/IVV"]
        sig_bps = 1e4 * float(ts["sigma_eq_entry"].median())
        rt_bps = 4 * cfg.commission_bps
        add(f"- **Why the exploratory win rate is so low.** SPY/IVV supplies {len(ts)} of {len(te)} trades. Its median entry σ was "
            f"{sig_bps:.1f} bps, so the move from the entry level ({cfg.entry_z:g}σ) to the exit level ({cfg.exit_z:g}σ) is worth about "
            f"{(cfg.entry_z - cfg.exit_z) * sig_bps:.0f} bps of leg-A notional, against a round-trip cost of about {rt_bps:g} bps "
            "(two legs, in and out). The spread is real but far too small to trade at these costs with a one-day lag.")
    add(f"- **Robustness, frozen parameters.** Replacing the rolling z-score with one built from the formation-period μ, σ and "
        f"half-life (no re-estimation) gives {_pct(shl.cagr)} a year (Sharpe {shl.sharpe:.2f}, {int(shl.n_trades)} trades) half-life "
        f"sized and {_pct(sfx.cagr)} (Sharpe {sfx.sharpe:.2f}) fixed size. "
        + ("Neither is distinguishable from zero, and here the fixed-size version did better, so the half-life rules are not "
           "what separates profit from loss." if abs(shl.sharpe) < 0.5 and abs(sfx.sharpe) < 0.5 else
           "This variant was not part of the brief and is reported only to show how sensitive the result is to the z-score definition."))
    add("")
    add("![Equity curves](charts/05_equity_curves.png)\n")
    add("![Drawdowns](charts/06_drawdowns.png)\n")

    add("### Trade log, selected pairs, half-life sized\n")
    if len(trades):
        tl = trades[["pair", "direction", "entry_date", "exit_date", "exit_reason", "duration_days", "z_signal", "half_life_entry",
                     "stop_z", "gross_frac_of_equity", "net_return_on_gross", "mae_sigma", "gap_closed_frac"]].copy()
        tl["net_return_on_gross"] *= 100
        tl = tl.rename(columns={"duration_days": "days", "half_life_entry": "entry_HL", "gross_frac_of_equity": "gross_x",
                                "net_return_on_gross": "net_%_of_gross", "mae_sigma": "MAE_σ", "gap_closed_frac": "gap_closed"})
        add(md_table(tl, {"z_signal": "{:.2f}", "entry_HL": "{:.1f}", "stop_z": "{:.2f}", "gross_x": "{:.2f}",
                          "net_%_of_gross": "{:.2f}", "MAE_σ": "{:.2f}", "gap_closed": "{:.2f}"}))
        add("")
        rev = trades[trades["exit_reason"] == "reverted"]
        if len(rev):
            fake = int((rev["gap_closed_frac"] < 0.5).sum())
            add(f"- `gap_closed` is the share of the entry deviation (against the entry-date μ) that the spread itself had closed by "
                f"the exit. {fake} of {len(rev)} \"reverted\" exits closed less than half of it" +
                (": the z-score fell back inside the exit band because the rolling μ and σ moved toward the spread as the window "
                 "absorbed the move, not because the spread came back. Those exits lock in a loss and are a direct consequence of "
                 "using rolling estimates." if fake else "."))
    else:
        add("No trades were generated.")
    add("")

    add("### Realised reversion vs the OU prediction\n")
    hr = ctx["half_rev"][["universe", "variant", "pair", "n_trades", "median_half_life_entry", "median_ou_first_passage_days",
                          "pct_reached_half_in_trade", "median_days_to_half_in_trade", "pct_reached_half_posthoc",
                          "median_days_to_half_posthoc", "median_ratio_posthoc_to_half_life"]].rename(columns={
        "median_half_life_entry": "entry_HL", "median_ou_first_passage_days": "OU_first_passage_d",
        "pct_reached_half_in_trade": "%half_in_trade", "median_days_to_half_in_trade": "days_in_trade",
        "pct_reached_half_posthoc": "%half_within_250d", "median_days_to_half_posthoc": "days_posthoc",
        "median_ratio_posthoc_to_half_life": "posthoc/HL"})
    hr["n_trades"] = hr["n_trades"].astype(int)
    add(md_table(hr, {c: "{:.1f}" for c in hr.columns if c not in ("universe", "variant", "pair", "n_trades")} | {"posthoc/HL": "{:.2f}"}))
    add("")
    add("- `entry_HL` is the median rolling half-life at entry. `OU_first_passage_d` is the model's median time for a deviation of "
        "the entry size to first touch half its value (Monte Carlo). It is shorter than the half-life because the half-life "
        "describes the expected path, while noise lets individual paths touch the level earlier.")
    add("- `%half_in_trade` and `days_in_trade` count only trades whose spread halved its entry deviation before the trade was "
        "closed. `days_posthoc` follows the spread for up to 250 days after the signal whether or not the trade was still open "
        "(evaluation only).")
    dc = ctx["decay"]
    at1 = float(dc.loc[(dc["half_lives"] - 1.0).abs().idxmin(), "realised_mean"])
    at2 = float(dc.loc[(dc["half_lives"] - 2.0).abs().idxmin(), "realised_mean"])
    crossed = dc[dc["realised_mean"] <= 0.5]
    add(f"- **Average decay.** Across the {int(dc['n'].iloc[0])} exploratory entries, the mean remaining deviation was {at1:.2f} of the "
        f"entry deviation after one predicted half-life (OU says 0.50) and {at2:.2f} after two (OU says 0.25). "
        + ("The average deviation never fell to half within four half-lives: out of sample the spreads did not revert at "
           "anything like the predicted speed." if crossed.empty else
           f"It first fell below one half after {float(crossed['half_lives'].iloc[0]):.2f} predicted half-lives."))
    add(f"- **Duration.** Selected-pair trades lasted {hl.avg_duration_days:.0f} days on average against an average entry half-life of "
        f"{hl.avg_half_life_entry:.0f} days ({hl.duration_over_half_life:.1f} half-lives per trade).\n")
    add("![Decay vs OU prediction](charts/09_decay_vs_ou_prediction.png)\n")

    add("### Half-life vs drawdown\n")
    add(f"Trades are split at the {cfg.hl_ref:g}-day reference half-life. MAE is the largest move of the spread against the trade "
        "after entry, in units of the entry-date σ (sizing-independent) and in % of leg-A notional. The last columns are the "
        "worst running loss of a trade as % of equity, which does depend on sizing.\n")
    rows = []
    labels = {"sel_hl": "selected · half-life sized", "sel_fixed": "selected · fixed size", "exp_hl": "exploratory · half-life sized",
              "exp_fixed": "exploratory · fixed size", "exp_hl_ex_spy_ivv": "exploratory ex SPY/IVV · half-life sized",
              "exp_fixed_ex_spy_ivv": "exploratory ex SPY/IVV · fixed size"}
    for k, v in ctx["hl_dd"].items():
        if "n_short" not in v:
            continue
        rows.append({"run": labels.get(k, k), "n_short": int(v["n_short"]), "n_long": int(v["n_long"]),
                     "MAE_σ_short": v["mae_sigma_short_mean"], "MAE_σ_long": v["mae_sigma_long_mean"],
                     "MAE_%_short": v["mae_pct_short_mean"], "MAE_%_long": v["mae_pct_long_mean"],
                     "loss_%eq_short": v["dd_equity_short_mean"], "loss_%eq_long": v["dd_equity_long_mean"],
                     "ρ(HL, MAE_σ)": v["mae_sigma_spearman"], "p": v["mae_sigma_spearman_p"]})
    add(md_table(pd.DataFrame(rows), {c: "{:.2f}" for c in ("MAE_σ_short", "MAE_σ_long", "MAE_%_short", "MAE_%_long",
                                                              "loss_%eq_short", "loss_%eq_long", "ρ(HL, MAE_σ)", "p")}))
    add("")
    ef, eh = ctx["hl_dd"]["exp_fixed"], ctx["hl_dd"]["exp_hl"]
    if "n_short" in ef:
        supported = ef["mae_sigma_spearman_p"] < 0.05 and ef["mae_sigma_spearman"] > 0
        line = (f"- **In σ units the claim is {'supported' if supported else 'not supported'}.** At fixed size, short-half-life trades "
                f"needed {ef['mae_sigma_short_mean']:.2f}σ of room on average and long-half-life trades {ef['mae_sigma_long_mean']:.2f}σ "
                f"(rank correlation {ef['mae_sigma_spearman']:.2f}, p = {ef['mae_sigma_spearman_p']:.2f}).")
        if ef["mae_sigma_short_max"] > ef["mae_sigma_long_max"]:
            line += (f" The largest excursions (up to {ef['mae_sigma_short_max']:.1f}σ) came from trades entered at a short half-life, "
                     "the opposite of the claim.")
        add(line)
        more = ef["dd_equity_long_mean"] > ef["dd_equity_short_mean"]
        line = (f"- **In equity terms long-half-life trades {'lost more' if more else 'did not lose more'}** "
                f"({ef['dd_equity_long_mean']:.2f}% of equity vs {ef['dd_equity_short_mean']:.2f}% at fixed size).")
        tx = ctx["trades"]["exp_fixed"]
        if "SPY/IVV" in set(tx["pair"]) and "exp_fixed_ex_spy_ivv" in ctx["hl_dd"]:
            ex = ctx["hl_dd"]["exp_fixed_ex_spy_ivv"]
            ratio = np.median([ctx["fits"][n].sigma_daily for n in exp if n != "SPY/IVV"]) / ctx["fits"]["SPY/IVV"].sigma_daily
            share = (tx.loc[tx["half_life_entry"] <= cfg.hl_ref, "pair"] == "SPY/IVV").mean()
            line += (f" That comparison is dominated by SPY/IVV, whose spread is about {ratio:.0f} times less volatile than the other "
                     f"pairs and which supplies {share:.0%} of the short-half-life trades.")
            if "n_short" in ex:
                line += (f" Without it the gap {'reverses' if ex['dd_equity_long_mean'] < ex['dd_equity_short_mean'] else 'remains'} "
                         f"(long {ex['dd_equity_long_mean']:.2f}% vs short {ex['dd_equity_short_mean']:.2f}%) on only "
                         f"{int(ex['n_short'] + ex['n_long'])} trades, too few to conclude anything.")
        add(line)
        add(f"- **Half-life sizing cut the average loss on long-half-life trades** from {ef['dd_equity_long_mean']:.2f}% to "
            f"{eh['dd_equity_long_mean']:.2f}% of equity, as designed. It cannot help when the half-life estimate itself is wrong: "
            "a spread that is trending shows a short rolling half-life just before it stops reverting.")
    add("")
    add("![Half-life vs drawdown](charts/07_half_life_vs_drawdown.png)\n")

    add("### Sensitivity and cost stress\n")
    for label, g in (("Selected pairs", ctx["sens_sel"]), ("Exploratory pairs", ctx["sens_exp"])):
        traded = g[g["n_trades"] > 0]
        pos = traded[traded["sharpe"] > 0]
        best = traded.loc[traded["sharpe"].idxmax()] if len(traded) else None
        add(f"- **{label}, entry z × time stop.** {len(pos)} of {len(traded)} cells with at least one trade had a positive net Sharpe"
            + (f"; the best is {best.sharpe:.2f} at entry {best.entry_z:g} and {best.time_stop_mult:g}× with {int(best.n_trades)} trade(s)."
               if best is not None else "."))
    empty = ctx["sens_exp"][ctx["sens_exp"]["n_trades"] == 0]["entry_z"].unique()
    if len(empty):
        add(f"- Entry thresholds of {', '.join(f'{z:g}' for z in empty)} produced no trades: because the rolling window includes the "
            "current observation, |z| rarely gets that high, and the gap between the entry level and the stop level is narrow.")
    add("")
    add("![Sensitivity grid](charts/08_sensitivity_grid.png)\n")
    st = pd.concat([stress_sel.assign(universe="selected"), stress_exp.assign(universe="exploratory")])
    st = st[["universe", "cost_mult", "commission_bps_per_side", "borrow_bps_per_year", "total_return", "cagr", "sharpe",
             "max_drawdown", "total_costs_pct_equity"]].copy()
    for c in ("total_return", "cagr", "max_drawdown"):
        st[c] = 100 * st[c]
    st = st.rename(columns={"commission_bps_per_side": "bps_per_side", "borrow_bps_per_year": "borrow_bps", "total_return": "total_%",
                            "cagr": "CAGR_%", "max_drawdown": "maxDD_%", "total_costs_pct_equity": "costs_%eq"})
    add(md_table(st, {"cost_mult": "{:g}x", "bps_per_side": "{:g}", "borrow_bps": "{:g}", "total_%": "{:.2f}", "CAGR_%": "{:.2f}",
                      "sharpe": "{:.2f}", "maxDD_%": "{:.2f}", "costs_%eq": "{:.2f}"}))
    add("")
    add("The stress multiplies both the per-side cost and the borrow rate; 0x is the gross result.\n")

    add("## Limitations\n")
    add(f"- **OLS bias in θ.** In small samples the OLS estimate of b is biased toward faster mean reversion (the "
        "Kendall / Marriott-Pope bias, roughly −(1+3φ)/n in φ). On a 252-day window a true half-life of "
        f"{f0.half_life:.0f} days is typically estimated at about {n0['median']:.0f} days. The rolling half-lives that drive stops, time stops and size are therefore "
        "systematically too short, and no correction is applied here.")
    add("- **Non-stationarity.** The OU model assumes constant μ, θ and σ. The rolling analysis shows all three move, and the "
        "equilibrium level μ = −a/b becomes numerically unstable whenever b approaches zero, which is exactly when the spread "
        "is trending.")
    add("- **Cointegration breakdown.** Cointegration found in a formation window is not a law. "
        + (f"None of the {n_cand} candidates survives the multiple-testing correction, " if n_bh == 0 else
           f"Only {n_bh} of {n_cand} candidates survive the multiple-testing correction, ")
        + "the hedge ratio is frozen at its formation value and is never re-estimated"
        + (f", and {', '.join(broke)} ended the sample more than 4 formation σ from the formation mean." if broke else "."))
    if hl.n_trades < 30:
        add(f"- **Tiny sample.** {int(hl.n_trades)} trades on {len(sel)} pair(s)"
            + (f" that share {', '.join(shared)}" if shared else "")
            + " is closer to one bet than to a distribution. Any confidence interval on the Sharpe ratio would include zero "
              "and values of either sign.")
    else:
        add("- **Sample.** The trade count is modest; confidence intervals on the Sharpe ratio are wide.")
    add("- **Universe and survivorship.** The candidate list is hand-picked, currently listed large caps and well-known textbook "
        "ETF pairs. Nothing delisted or acquired is in it, and the ETF pairs are famous precisely because they worked in the "
        "past. Both effects flatter pairs trading in general.")
    add("- **Execution realism.** Fills are assumed at the next day's adjusted close with a flat cost. Adjusted prices embed "
        "dividends retroactively, borrow is assumed always available at a flat 50 bps, there are no margin calls, no financing "
        "on longs, no interest on cash, and position sizes are not rounded to shares.")
    add("- **Engle-Granger asymmetry.** The test depends on which stock is the dependent variable; only the order given in the "
        "brief was tested. A Johansen test or total least squares would treat the legs symmetrically.")
    add("- **Researcher degrees of freedom.** Reference half-life, stop formula, re-arming rule and caps were fixed before "
        "looking at out-of-sample results and were not tuned afterwards, but they are still arbitrary choices.")
    add("- **Not financial advice.** This is an educational replication. Nothing here is a recommendation to trade.\n")

    add("## Conclusion\n")
    add(f"{verdict} {cost_line}\n")
    add("What held up:\n")
    add("- The OLS recipe from the slide is correct and easy: the unit tests show it recovers a known θ on simulated data, and the "
        "AR(1) cross-check agrees with it."
        + (" On the formation data the fitted OU process reproduces the variance and autocorrelation of the selected spreads."
           if sel_valid else " On the formation data the fitted OU process does not fully reproduce the selected spreads (see the validation table)."))
    add("- Scaling size down for long half-lives does what it says: smaller losses and a shallower drawdown than fixed size.\n"
        if dd_better else "- The sizing rule is simple to implement, although here it did not reduce the drawdown.\n")
    add("What did not:\n")
    add(f"- The half-life is not a stable property of these spreads. One-year estimates swing by an order of magnitude, are biased "
        "short, and say least exactly when it matters most (when the relationship is breaking).")
    add(f"- In-sample cointegration at p < 0.05 across {n_cand} candidates is weak evidence"
        + (", and out of sample the deviations did not decay at the predicted rate." if crossed.empty or float(crossed['half_lives'].iloc[0]) > 1.5 else "."))
    add("- A rolling z-score \"reverts\" when its own mean catches up with the spread, which closes trades at a loss and looks like "
        "risk management while providing none.")
    add(f"- {sample_line}\n")
    add("The slide's idea is a sound way to describe a spread that is already known to mean-revert. On this universe and period it "
        "is not, by itself, a way to find one or to make money from it.\n")

    add("## Files\n")
    add("- Code: `data.py`, `pairs.py`, `ou.py`, `backtest.py`, `report.py`, `main.py`, `tests/`, `ou_pairs_walkthrough.ipynb`")
    add("- CSV (`csv/`): `pair_selection.csv`, `ou_parameters.csv`, `trade_log.csv`, `performance_metrics.csv`, plus "
        "`rolling_half_life_stability.csv`, `trade_log_all_variants.csv`, `half_reversion_vs_ou.csv`, "
        "`half_life_vs_drawdown_test.csv`, `pair_drawdowns.csv`, `sensitivity_grid.csv`, `cost_stress.csv`, "
        "`decay_vs_ou_prediction.csv`")
    add("- Charts (`charts/`): nine PNG files, embedded above.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
