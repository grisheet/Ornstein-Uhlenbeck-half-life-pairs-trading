"""Exploratory coverage check. Never use later filing status in any forecast or decision."""

import argparse
from pathlib import Path
import pandas as pd
from foundation import require, RUN, REF, PRIVATE, GZIP, digest


def encode(members):
    """Drop stock names and prices. Keep repeated identifier relationships within reports."""
    ids, _ = pd.factorize(members.cusip)
    return members[["quarter", "report", "filed", "status"]].assign(identity=ids)


def inspect(t, coverage):
    require(
        t.report.nunique() == len(coverage) == 8, "Expected eight consecutive cohorts"
    )
    groups = [g for _, g in t.groupby("report", sort=True)]
    rows = []
    for current, following in zip(groups[:-1], groups[1:], strict=True):
        quarter = current.quarter.iloc[0]
        counts = coverage[coverage.quarter.eq(quarter)].iloc[0]
        require(
            following.filed.min() > quarter
            and following.report.min() > current.report.max(),
            "Wrong filing order",
        )
        clean = current[current.status.ne("identity")]
        require(
            len(clean) == counts.stocks - counts.identity_failed
            and clean.identity.is_unique
            and (clean.identity >= 0).all(),
            "Identity denominator",
        )
        require(
            clean.status.eq("matched").sum() == counts.matched,
            "Wrong number of price matches",
        )
        repeated = clean.identity.isin(following.identity)
        for seen in [False, True]:
            detail = clean[repeated.eq(seen)]
            rows.append(
                dict(
                    quarter=quarter,
                    report=counts.report,
                    next_report=following.report.min(),
                    next_filed=following.filed.min(),
                    repeated=seen,
                    screened=len(detail),
                    matched=detail.status.eq("matched").sum(),
                    no_series=detail.status.eq("no_series").sum(),
                    price_failed=detail.status.eq("price_check").sum(),
                )
            )
    return pd.DataFrame(rows)


def run(source=None, verify=False):
    RUN.mkdir(exist_ok=True)
    file = PRIVATE / "identities.csv.gz"
    if source:
        f = pd.read_csv(
            source / "membership.csv", dtype={"cusip": str}, keep_default_na=False
        )
        encode(f).to_csv(file, index=False, compression=GZIP)
    if verify:
        require(
            digest(file) == (REF / "identities.sha256").read_text().split()[0],
            "Retention extract changed",
        )
    result = inspect(pd.read_csv(file), pd.read_csv(PRIVATE / "coverage.csv.gz"))
    result.to_csv(RUN / "retention.csv", index=False)
    (RUN / "identities.sha256").write_text(
        digest(file) + "  inputs/identities.csv.gz\n"
    )
    if verify:
        pd.testing.assert_frame_equal(result, pd.read_csv(REF / "retention.csv"))
    print(
        result.groupby("repeated")[
            ["screened", "matched", "no_series", "price_failed"]
        ].sum()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--verify", action="store_true")
    opts = cli.parse_args()
    run(opts.source, opts.verify)
