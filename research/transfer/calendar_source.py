"""Independently extend the signal detector to six remaining sessions."""

import json
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from core import PRIVATE, require, digest, GZIP, PREDICTORS
from prediction import load
from assemble import build, transform


def run(cache):
    original, marks, cal = load()
    raw, hist, _ = build(cache, late=True)
    frame, p = transform(raw, hist)
    last = pd.Series(cal, index=cal).groupby(cal.to_period("Q")).max()
    remaining = cal.get_indexer(
        last.loc[frame.signal.dt.to_period("Q")]
    ) - cal.get_indexer(frame.signal)
    require(
        (remaining >= 6).all() and (frame.mature.isna() == (remaining < 22)).all(),
        "Bad buffer",
    )
    match = remaining >= 22
    old = original[~original.book.eq("rank")]
    require(len(old) == match.sum(), "Earlier signal count mismatch")
    for key in ["quarter", "signal", "mature", "book", "rank"]:
        np.testing.assert_array_equal(old[key], frame.loc[match, key])
    np.testing.assert_allclose(
        old[PREDICTORS], frame.loc[match, PREDICTORS], rtol=0, atol=1e-11
    )
    np.testing.assert_array_equal(marks[old.index], p[match])
    for key in ["id_a", "id_b"]:
        links = pd.DataFrame(
            dict(identifier=frame.loc[match, key].values, anonymous=old[key].values)
        )
        require(
            links.groupby("identifier").anonymous.nunique().max() == 1
            and links.groupby("anonymous").identifier.nunique().max() == 1,
            "Identity mapping mismatch",
        )
    for _, g in frame.groupby(["book", "quarter", "rank"]):
        require((np.diff(cal.get_indexer(g.signal)) >= 22).all(), "Cooldown violation")
    late = frame[~match].copy()
    late["remaining"] = remaining[~match]
    late["eid"] = np.arange(len(late)) + 400000
    ids = np.unique(late[["id_a", "id_b"]].values)
    for name in ["id_a", "id_b"]:
        late[name] = np.searchsorted(ids, late[name])
    late.to_csv(PRIVATE / "late.csv.gz", index=False, compression=GZIP)
    np.savez_compressed(PRIVATE / "late.npz", p=p[~match].astype(np.float32))
    (PRIVATE / "late_hashes.json").write_text(
        json.dumps(
            {k: digest(PRIVATE / k) for k in ["late.npz", "late.csv.gz"]}, indent=2
        )
    )
    print("Reconciled", len(old), "earlier signals. Additional signals", len(late))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
