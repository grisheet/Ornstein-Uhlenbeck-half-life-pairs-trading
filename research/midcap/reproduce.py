"""Verified mid-cap study. Refit on the portable event panel, or rebuild all input panels."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
os.chdir(R)
for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS"]:
    os.environ[k] = "1"
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join([str(R / "model"), str(R / "src")])


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=R)


def verify(file):
    for line in Path(file).read_text().splitlines():
        h, name = line.split(None, 1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != h:
            raise RuntimeError("File differs from archived version " + name)


def main():
    if not __debug__:
        raise RuntimeError("Validation checks need Python assertions enabled.")
    p = argparse.ArgumentParser()
    p.add_argument(
        "--refit",
        action="store_true",
        help="Offline refit, predictions, outcomes and all main numerical tests",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Also rebuild all historical panels and the separate factor challenge, using the public 1.12 GB archive",
    )
    a = p.parse_args()
    verify("protocol.sha256")
    verify("inputs.sha256")
    if a.full:
        for z in ["clean", "panels", "lower", "signals"]:
            run("src/" + z + ".py")
    if a.full or a.refit:
        for z in [
            "trades",
            "forecast",
            "portfolio",
            "inference",
            "overlay",
            "evidence",
            "extension",
            "diagnose",
        ]:
            run("src/" + z + ".py")
    if a.full:
        run("src/challenge.py")
    run("src/audit.py", *(["--raw"] if a.full else []))
    run("-m", "pytest", "-q", "tests")
    import pandas as pd

    for name in [
        "performance",
        "horizons",
        "decisions",
        "factor_results",
        "prior_overlay",
        "matched",
        "extension",
        "trade_estimates",
        "trade_estimate_ranges",
        "prior_contributions",
    ]:
        x = pd.read_csv("output/" + name + ".csv")
        y = pd.read_csv("reference/" + name + ".csv")
        pd.testing.assert_frame_equal(
            x, y, check_dtype=False, check_exact=False, rtol=1.0e-7, atol=1.0e-9
        )
    print("All core results agree with the archived tables.")


if __name__ == "__main__":
    main()
