"""Rebuild all selection and execution results from frozen inputs, with no network access."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def verify(file):
    for line in (BASE / file).read_text().splitlines():
        h, name = line.split(None, 1)
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != h:
            raise RuntimeError("Frozen file differs from delivery " + name)


def run(*args, **kwargs):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=BASE, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Audit saved results without refitting"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        map(str, [BASE, BASE / "code", BASE.parent / "src"])
    )
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for name in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    ]:
        os.environ[name] = "1"
    for name in [
        "design.sha256",
        "open.sha256",
        "transfer.sha256",
        "calendar.sha256",
        "history.sha256",
        "stability.sha256",
        "touch.sha256",
        "data.sha256",
    ]:
        verify(name)
    print("Verified frozen inputs, plans, prior engine and reference tables.", flush=True)
    output = BASE / "results"
    output.mkdir(exist_ok=True)
    if not args.check:
        for name in [
            "selector",
            "accounts",
            "evidence",
            "opening",
            "transfer",
            "attribution",
            "calendar_check",
            "history",
            "stability",
            "touch",
        ]:
            run("code/" + name + ".py")
        with (output / "demo.json").open("wb") as f:
            run("paper_compare.py", "--demo", stdout=f)
        with (output / "quarter_demo.json").open("wb") as f:
            run("quarter_review.py", "--demo", stdout=f)
    run("code/verify.py")
    run("-m", "pytest", "-q", "checks")
    import pandas as pd

    tests = sorted((BASE / "reference").glob("*.csv"))
    assert len(tests) == 28
    for file in tests:
        pd.testing.assert_frame_equal(
            pd.read_csv(file),
            pd.read_csv(output / file.name),
            check_exact=False,
            rtol=1.0e-7,
            atol=1.0e-10,
            check_dtype=False,
        )
    print("Reproduced", len(tests), "reference tables.", flush=True)


if __name__ == "__main__":
    main()
