"""Shared locations and entry-model imports. Layout also used by the local bundle."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
OUT = ROOT / "runs"
PRIVATE = ROOT / "inputs"
ENTRY = ROOT.parent / "entry"
sys.path.insert(0, str(ENTRY))
from source import digest, require, GZIP  # noqa: E402,F401
from early import PREDICTORS, signal_features  # noqa: E402,F401
from forecast import label, fit, score  # noqa: E402,F401
from portfolio import account, summary  # noqa: E402,F401
from checkbook import reconcile  # noqa: E402,F401
from guard import verify_subsets  # noqa: E402,F401

BANDS = {
    "leaders": (0, 100),
    "upper": (100, 900),
    "lower": (900, 1700),
    "bridge": (1700, 2500),
    "small": (2500, 3300),
}
GROUPS = ("leaders", "small", "bridge", "combined")
ERAS = (1985, 2005)
