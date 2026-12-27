"""Shared paths and guards for the final research checks."""

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
H = ROOT.parent / "horizon"
PRIVATE = ROOT / "inputs"
REF = ROOT / "reference"
OUT = ROOT / "runs"
sys.path.insert(0, str(H))
from foundation import require, digest, GZIP  # noqa:E402,F401


def save(name, frame, verify=False):
    OUT.mkdir(exist_ok=True)
    file = OUT / (name + ".csv")
    frame.to_csv(file, index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(REF / file.name), pd.read_csv(file), rtol=1e-9, atol=1e-12
        )


def guard():
    require(
        digest(ROOT / "PLAN.md") == (ROOT / "PLAN.sha256").read_text().split()[0],
        "Protocol changed",
    )


def check_inputs(verify=False):
    import json

    guard()
    if verify:
        from study import keys

        require(
            keys() == json.loads((H / "reference/sources.json").read_text()),
            "Study 10 source fingerprints changed",
        )
    hashes = {}
    for name in ["lineage.json", "public.json"]:
        manifest = PRIVATE / name
        hashes[name] = digest(manifest)
        for file, target in json.loads(manifest.read_text()).items():
            if file.endswith(".csv.gz"):
                require(digest(PRIVATE / file) == target, "Data changed " + file)
    if verify:
        require(
            hashes == json.loads((REF / "manifest.json").read_text()),
            "Different audit inputs",
        )
    OUT.mkdir(exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
