"""Paper-only recorder. Supply complete history through one close, never later prices."""

import os
import sys
import argparse
import json
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from forward import EXAMPLES, example, export, simulate, read, record_one, confirm, summary  # noqa: E402


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Summarize the historical example")
    mode.add_argument(
        "--example", type=Path, help="Export historical CSV example to a new directory"
    )
    mode.add_argument(
        "--replay", type=Path, help="Summarize supplied data without writing records"
    )
    mode.add_argument(
        "--record", type=Path, help="Append one closing decision using supplied data"
    )
    mode.add_argument(
        "--verify", type=Path, help="Recompute and verify the entire supplied history"
    )
    p.add_argument("--case", choices=EXAMPLES, default="rank")
    p.add_argument("--journal", type=Path)
    p.add_argument("--as-of")
    args = p.parse_args()
    if args.demo:
        print(json.dumps(summary(simulate(example(args.case))), indent=2))
    elif args.example:
        export(example(args.case), args.example)
        print("Exported historical example to", args.example)
    elif args.replay:
        print(json.dumps(summary(simulate(read(args.replay))), indent=2))
    elif args.record:
        if not args.journal or not args.as_of:
            p.error("Specify --as-of YYYY-MM-DD and --journal DIRECTORY")
        print(json.dumps(record_one(read(args.record), args.as_of, args.journal), indent=2))
    else:
        if not args.journal:
            p.error("Specify --journal DIRECTORY")
        rows = simulate(read(args.verify))
        confirm(rows, args.journal)
        print(json.dumps(summary(rows), indent=2))


if __name__ == "__main__":
    main()
