"""Common paths and temporally aligned features. Imports the pinned study code."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT.parent / "transfer"
PRIVATE = ROOT / "inputs"
REF = ROOT / "reference"
RUN = ROOT / "runs"
sys.path.insert(0, str(TRANSFER))
from core import digest, require, PREDICTORS, GZIP, signal_features, ENTRY, score  # noqa: E402,F401
from forecast import calibrate  # noqa: E402
from assemble import benchmark  # noqa: E402,F401

SCHEDULE = ROOT.parent / "forward/sessions.csv"
DATES = pd.DatetimeIndex(pd.read_csv(SCHEDULE, parse_dates=["date"]).date)
END = pd.Timestamp("2026-12-23")
REDUCED = [
    "risk",
    "move1",
    "move5",
    "common",
    "correlation",
    "corr_change",
    "vol_ratio",
    "market_stress",
    "sensitivity",
    "slope_change",
]
POLICIES = ["one", "four", "reduced", "all_ou", "rolling"]
KEY = ["book", "quarter", "signal", "rank"]


def check_plan():
    require(
        digest(ROOT / "PLAN.md") == (ROOT / "PLAN.sha256").read_text().split()[0],
        "Design changed",
    )


def features(hist, market, prices):
    """Use three signal-close arrays. No path of subsequent returns."""
    hist = np.asarray(hist, dtype=float)
    market = np.asarray(market, dtype=float)
    out, _ = signal_features(hist, market, np.asarray(prices, dtype=float))
    delta = np.log1p(hist[:, :, 0]) - np.log1p(hist[:, :, 1])
    vol = delta.std(axis=1, ddof=1)
    require((vol > 0).all() and out.eligible.all(), "Invalid decision history")
    out["move1"] = -delta[:, -1] / vol
    out["move5"] = -delta[:, -5:].sum(1) / (vol * np.sqrt(5))
    return out


def risk_only(hist, market, prices):
    """Estimate size inputs without OU regression, signal direction or screening."""
    h = np.log1p(np.asarray(hist, dtype=float))
    m = np.asarray(market, dtype=float)
    diff = h[:, -63:, 0] - h[:, -63:, 1]
    return pd.DataFrame(
        dict(
            risk=diff.std(1, ddof=1) / 2,
            beta_long=calibrate(m[:, -126:], h[:, -126:, 0])[0],
            beta_short=calibrate(m[:, -126:], h[:, -126:, 1])[0],
            price_long=prices[:, 0],
            price_short=prices[:, 1],
        )
    )
