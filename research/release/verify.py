"""Validate v1.0 public files, recompute all historical confidence bounds and report the decision."""

import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from replicate import ENDPOINTS, REF, check, inference, statistic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def inventory():
    files = (HERE / "FILES.sha256").read_text().splitlines()
    seen = set()
    sources = 0
    for line in files:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        check(
            name not in seen
            and path.resolve().is_relative_to(ROOT)
            and not path.is_symlink(),
            "Invalid release path",
        )
        check(
            not set(path.parts).intersection(
                {"inputs", "journal", "runs", "raw", "private"}
            ),
            "Private directory",
        )
        seen.add(name)
        content = path.read_bytes()
        check(
            hashlib.sha256(content).hexdigest() == expected,
            "Changed release file " + name,
        )
        if path.suffix == ".py":
            tree = ast.parse(content, filename=name)
            sources += 1
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    check(
                        node.func.attr not in ("bfill", "backfill"),
                        "Check backward fill in " + name,
                    )
                    if node.func.attr == "rolling":
                        check(
                            not any(
                                k.arg == "center"
                                and isinstance(k.value, ast.Constant)
                                and k.value.value
                                for k in node.keywords
                            ),
                            "Check centered window in " + name,
                        )
    for required in (
        "research/fieldwork/RUNTIME.sha256",
        "research/fieldwork/reference/challenger.json",
        "research/release/replicate.py",
        "research/release/decision.json",
        "backtest.py",
    ):
        check(required in seen, "Incomplete inventory")
    return {"files": len(seen), "python_sources": sources}


def decision():
    raw = pd.read_csv(REF / "blocks.csv", float_precision="round_trip")
    base = pd.read_csv(REF / "intervals.csv", float_precision="round_trip")
    accounts = pd.read_csv(REF / "regime_accounts.csv").query(
        "start==2005 and segment=='standard'"
    )
    check(len(base) == 28 and len(raw) == 160, "Incomplete evidence")
    check(
        base.eligible.all() and base.invalid.eq(0).all() and base.draws.eq(50000).all(),
        "Invalid comparisons",
    )
    failed = []
    qualified = 0
    for group in ("bridge", "combined"):
        book = accounts[accounts.group.eq(group)]
        rows = raw[raw.group.eq(group)]
        np.testing.assert_array_equal(
            rows.quarter, pd.period_range("2005Q1", "2024Q4", freq="Q").astype(str)
        )
        v = rows[
            "n complete payoff_vs_four move_vs_scaled move_vs_prior move_vs_zero normal gross delayed control gross_control".split()
        ].to_numpy()
        if len(book) != 3 or book.trades.min() < 30:
            failed.append(group + "_insufficient_trades")
        for width in (4, 8):
            ref = (
                base[(base.group == group) & (base.block == width)]
                .set_index("endpoint")
                .loc[ENDPOINTS]
            )
            lo, hi = inference(v, width)
            np.testing.assert_allclose(
                statistic(v.sum(0, keepdims=True))[0], ref.estimate, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                [lo, hi], ref[["lower", "upper"]].to_numpy().T, rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(lo > 0, ref.passed)
            np.testing.assert_array_equal(hi < 0, ref.adverse)
            qualified += int((lo > 0).sum())
            if not (lo > 0).all():
                failed.append(f"{group}_{width}q_lower_bounds")
    return dict(
        version="1.0.0",
        release="research_only",
        historical_screen="fail" if failed else "further_review_only",
        positive_lower_bounds=qualified,
        comparisons=28,
        failed_checks=failed,
        external_validation="outstanding",
        prospective_evidence="not_collected",
        change_original_approvals=False,
        capital_authorized=False,
    )


if __name__ == "__main__":
    info = inventory()
    result = decision()
    check(result == json.loads((HERE / "decision.json").read_text()), "Decision drift")
    print(json.dumps({**info, **result}, indent=2))
