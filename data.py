"""Data layer: candidate universe, yfinance download with retry/substitution, and the
formation / out-of-sample split.

All prices are *adjusted* daily closes (``auto_adjust=True``), so dividends and splits are
already reflected in the series and close-to-close returns are total returns.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path

import pandas as pd

START_DATE: str = "2015-01-01"
FORMATION_FRACTION: float = 0.60
BENCHMARK: str = "SPY"

# Groups where every within-group combination is tested.
GROUPS: dict[str, list[str]] = {
    "Energy": ["XOM", "CVX", "COP"],
    "Banks": ["JPM", "BAC", "WFC", "C"],
    "Staples": ["KO", "PEP", "PG", "CL"],
}
# ETF pairs are specified explicitly (A, B).
ETF_PAIRS: list[tuple[str, str]] = [("GLD", "GDX"), ("EWA", "EWC"), ("SPY", "IVV")]

# Used only if a download fails after all retries. Any substitution is logged and reported.
SUBSTITUTES: dict[str, str] = {
    "XOM": "SHEL", "CVX": "OXY", "COP": "EOG",
    "JPM": "GS", "BAC": "USB", "WFC": "PNC", "C": "MS",
    "KO": "KDP", "PEP": "MDLZ", "PG": "KMB", "CL": "CHD",
    "GLD": "IAU", "GDX": "GDXJ", "EWA": "EPP", "EWC": "EWU", "SPY": "VOO", "IVV": "VOO",
}


@dataclass
class PriceData:
    """Adjusted close prices plus bookkeeping about how they were obtained."""

    prices: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    substitutions: dict[str, str] = field(default_factory=dict)
    source: str = "yfinance"


def all_tickers() -> list[str]:
    """Every ticker in the candidate universe plus the benchmark, de-duplicated, sorted."""
    tickers = {t for members in GROUPS.values() for t in members}
    tickers |= {t for pair in ETF_PAIRS for t in pair}
    tickers.add(BENCHMARK)
    return sorted(tickers)


def candidate_pairs(substitutions: dict[str, str] | None = None) -> list[tuple[str, str, str]]:
    """Return ``(group, A, B)`` for every candidate pair (18 with the default universe).

    ``A`` is the dependent variable in the hedge-ratio regression. Order follows the order in
    which the tickers were listed in the brief; it is fixed *before* looking at any data.
    """
    sub = substitutions or {}
    pairs: list[tuple[str, str, str]] = []
    for group, members in GROUPS.items():
        mapped = [sub.get(t, t) for t in members]
        pairs += [(group, a, b) for a, b in combinations(mapped, 2)]
    for a, b in ETF_PAIRS:
        a2, b2 = sub.get(a, a), sub.get(b, b)
        if a2 != b2:
            pairs.append(("ETF", a2, b2))
    return pairs


def _download_one(ticker: str, start: str, end: str | None, retries: int, pause: float) -> pd.Series | None:
    """Download one ticker's adjusted close, retrying on failure. Returns None if all fail."""
    import yfinance as yf

    for attempt in range(1, retries + 1):
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if df is not None and len(df) > 0:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = close.dropna()
                if len(close) > 250:
                    return close.rename(ticker)
        except Exception as exc:  # noqa: BLE001 - network errors are heterogeneous
            print(f"[data] {ticker}: attempt {attempt}/{retries} failed: {exc}")
        time.sleep(pause * attempt)
    return None


def download_prices(
    tickers: list[str] | None = None,
    start: str = START_DATE,
    end: str | None = None,
    cache_dir: str | Path = "data",
    refresh: bool = False,
    retries: int = 3,
    pause: float = 2.0,
) -> PriceData:
    """Download adjusted daily closes for ``tickers`` (default: whole universe).

    Behaviour:
    * Results are cached to ``<cache_dir>/prices.csv`` (+ ``prices_meta.json``). The cache is
      reused unless ``refresh=True`` so that a run can be reproduced exactly.
    * Each ticker is retried ``retries`` times. If it still fails, the ticker in
      ``SUBSTITUTES`` is tried instead and the swap is recorded in ``notes``/``substitutions``.
    * Rows where any ticker is missing are dropped so that all series share one calendar.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = cache_dir / "prices.csv", cache_dir / "prices_meta.json"

    if csv_path.exists() and meta_path.exists() and not refresh:
        prices = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        meta = json.loads(meta_path.read_text())
        notes = list(meta.get("notes", [])) + [f"Loaded cached prices downloaded on {meta.get('downloaded')}."]
        return PriceData(prices, notes, dict(meta.get("substitutions", {})), "cache")

    tickers = tickers or all_tickers()
    series: dict[str, pd.Series] = {}
    notes: list[str] = []
    substitutions: dict[str, str] = {}
    for ticker in tickers:
        s = _download_one(ticker, start, end, retries, pause)
        if s is None:
            alt = SUBSTITUTES.get(ticker)
            if alt and alt not in series:
                s = _download_one(alt, start, end, retries, pause)
            if s is None:
                notes.append(f"FAILED: {ticker} could not be downloaded and no substitute worked; its pairs are dropped.")
                continue
            substitutions[ticker] = alt
            notes.append(f"SUBSTITUTION: {ticker} failed after {retries} retries; using {alt} instead.")
            ticker = alt
        series[ticker] = s

    prices = pd.concat(series.values(), axis=1).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"
    n_before = len(prices)
    prices = prices.dropna(how="any")
    if len(prices) < n_before:
        notes.append(f"Dropped {n_before - len(prices)} dates with a missing price in at least one ticker.")
    if not substitutions:
        notes.append("All tickers downloaded from yfinance without substitution.")

    prices.to_csv(csv_path)
    meta_path.write_text(json.dumps({
        "downloaded": date.today().isoformat(), "start": start, "end": end or "latest",
        "first_date": str(prices.index[0].date()), "last_date": str(prices.index[-1].date()),
        "notes": notes, "substitutions": substitutions,
    }, indent=2))
    return PriceData(prices, notes, substitutions, "yfinance")


def split_formation_trading(
    prices: pd.DataFrame, formation_fraction: float = FORMATION_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: first ``formation_fraction`` of rows = formation, rest = trading.

    Pair selection and the hedge ratio may only ever look at the first frame.
    """
    if not 0.0 < formation_fraction < 1.0:
        raise ValueError("formation_fraction must be in (0, 1)")
    cut = int(len(prices) * formation_fraction)
    return prices.iloc[:cut], prices.iloc[cut:]
