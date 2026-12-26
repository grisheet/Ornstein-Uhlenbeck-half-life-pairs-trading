"""One-command numerical replay and independent snapshot checks for the private archive."""

from source import ROOT, OUT, IN, REF, digest, require
import early
import guard
import limits
import run
import snapshots
import stress
import json
import argparse


def rebuild(skip_snapshots=False):
    run.run(True)
    early.run(True)
    stress.run(True)
    limits.run(True)
    guard.run(True)
    if not skip_snapshots:
        snapshots.run()
    result = json.loads((OUT / "manifest.json").read_text())
    result["early"] = digest(ROOT / "EARLY.md")
    result["snapshots_verified"] = not skip_snapshots
    result["reference"] = {f.name: digest(f) for f in sorted(REF.glob("*"))}
    result["generated"] = {
        f.name: digest(f)
        for f in sorted(OUT.glob("*"))
        if f.name not in ["manifest.json", "validation.json"]
        and f.suffix in [".csv", ".gz", ".json"]
    }
    require(result["source"] == digest(IN / "sha256.json"), "Source changed mid-run")
    (OUT / "validation.json").write_text(json.dumps(result, indent=2))
    print("All numerical checks complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-snapshots", action="store_true")
    rebuild(parser.parse_args().skip_snapshots)
