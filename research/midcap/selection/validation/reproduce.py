"""Rebuild the trading, execution and forecast tests from the frozen inputs, offline."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PLANS = ("plan", "diagnostic", "timing", "accounting", "direct", "sensitivity", "payoff")


def verify(name):
    for line in (ROOT / (name + ".sha256")).read_text().splitlines():
        expected, file = line.split(None, 1)
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Unexpected file content in " + file)


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def compare():
    import pandas as pd

    refs = sorted((ROOT / "reference").glob("*.csv"))
    assert len(refs) >= 20
    for file in refs:
        a, b = [
            pd.read_csv(f, float_precision="round_trip")
            for f in [file, ROOT / "output" / file.name]
        ]
        pd.testing.assert_frame_equal(a, b, rtol=1e-7, atol=1e-10, obj=file.name)
    print("Confirmed", len(refs), "reference tables.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Use saved forecasts and accounts, audit the balances and compare tables",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for name in (*PLANS, "inputs", "reference"):
        verify(name)
    print("Verified study plans, reference tables and inputs.", flush=True)
    (ROOT / "output").mkdir(exist_ok=True)
    if args.check:
        compare()
        run("src/check_direct.py")
    else:
        for program in [
            "evaluate",
            "diagnose",
            "timing",
            "attribution",
            "direct",
            "sensitivity",
            "payoff",
        ]:
            run("src/" + program + ".py")
    run("src/audit.py")
    run("-m", "pytest", "-q", "checks")
    compare()


if __name__ == "__main__":
    main()
