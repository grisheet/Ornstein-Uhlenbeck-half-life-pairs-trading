"""One-command private replay for Study 08 and the calendar follow-up."""

import json
from core import ROOT, OUT, REF, digest, require, PRIVATE
import calendar_test
import transfer_run
import robustness
import influence


def run():
    transfer_run.run(True)
    calendar_test.run(True)
    robustness.run(True)
    influence.run(True)
    v = json.loads((OUT / "manifest.json").read_text())
    v.update(
        calendar_plan=digest(ROOT / "LATE.md"),
        calendar_inputs=digest(PRIVATE / "late_hashes.json"),
        tables={p.name: digest(p) for p in sorted(REF.glob("*.csv"))},
        replays={p.name: digest(p) for p in sorted(OUT.glob("*.csv.gz"))},
    )
    require(all((OUT / k).is_file() for k in v["tables"]), "Missing output")
    (OUT / "verification.json").write_text(json.dumps(v, indent=2))
    print("Reproduced", len(v["tables"]), "aggregate tables.")


if __name__ == "__main__":
    run()
