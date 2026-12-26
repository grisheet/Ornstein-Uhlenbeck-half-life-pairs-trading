"""Assemble private frozen inputs from the cache and prior studies."""

import argparse
import hashlib
from pathlib import Path
import json
import numpy as np
import pandas as pd
from audit import check

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "inputs"
PAY = ROOT.parent / "midcap/payoff"
DIRECT = ROOT.parent / "midcap/selection/validation/output"
FEATURES = [
    "log_distance",
    "abs_z",
    "speed",
    "recent_risk",
    "direction5",
    "short_corr",
    "market_stress",
]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def histories(t, paths, cache):
    market = np.empty((len(t), 252))
    hist = np.empty((len(t), 252, 2), np.float32)
    for (book, quarter), g in t.groupby(["book", "quarter"]):
        panels = ["rank", "lower"] if book == "cross" else ["rank"]
        parts = []
        for prefix in panels:
            with np.load(cache / f"{prefix}-{quarter:%Y%m}.npz") as f:
                parts.append(dict(f))
        dates = pd.DatetimeIndex(parts[0]["dates"])
        names = pd.Index(np.concatenate([f["names"] for f in parts]))
        marks = [np.column_stack([f[k] for f in parts]) for k in ("returns", "prices")]
        check(
            names.is_unique
            and all(dates.equals(pd.DatetimeIndex(a["dates"])) for a in parts),
            "Calendar mismatch",
        )
        a, b = names.get_indexer(g.id_a), names.get_indexer(g.id_b)
        check((a >= 0).all() and (b >= 0).all() and (a != b).all(), "Missing pair")
        check(((a >= 400) ^ (b >= 400) == (book == "cross")).all(), "Band mismatch")
        pos = dates.get_indexer(g.signal)
        check(
            (pos >= 252).all()
            and (dates[pos + 22] == g.mature).all()
            and dates[252] == quarter,
            "Event misalignment",
        )
        r, p = marks
        eligible = (
            (np.isfinite(r[:252]) & (r[:252] > -1)).all(0)
            & ((p[:252] > 0).mean(0) >= 0.95)
            & (p[251] >= 5)
        )
        v = r[:, eligible].astype(float)
        avg = np.log1p(np.where(np.isfinite(v) & (v > -1), v, 0)).mean(1)
        for k, s, i, j in zip(g.index, pos, a, b, strict=True):
            market[k] = avg[s - 251 : s + 1]
            legs = [i, j] if t.gap[k] < 0 else [j, i]
            hist[k] = marks[0][s - 251 : s + 1, legs]
            check((marks[1][s, legs] > 0).all(), "Invalid signal prices")
            p = np.column_stack([m[s + 1 : s + 23, legs] for m in marks])
            np.testing.assert_array_equal(p, paths[k], err_msg=f"Path mismatch {k}")
    check(np.isfinite(hist).all() and hist.min() > -1, "Invalid history")
    return hist, market


def assemble(cache):
    PRIVATE.mkdir(exist_ok=True)

    def save(df, name):
        df.to_csv(
            PRIVATE / (name + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )

    t = pd.read_csv(
        PAY / "inputs/events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["quarter", "signal", "mature"],
        float_precision="round_trip",
        low_memory=False,
    )
    t = t[t.book.isin(["rank", "cross"]) & (t.signal.dt.year >= 1990)].reset_index(
        drop=True
    )
    check(
        t.eid.is_unique and t.gap.ne(0).all() and len(t) == 6902, "Unexpected signals"
    )
    with np.load(PAY / "inputs/marks.npz") as f:
        p = f["path"][t.eid]
    h, market = histories(t, p, cache)
    np.savez_compressed(PRIVATE / "arrays.npz", hist=h, path=p, market=market)
    old = json.loads((DIRECT / "direct_models.json").read_text())
    old["years"] = {str(y): old["years"][str(y)] for y in range(2005, 2025)}
    (PRIVATE / "direct.json").write_text(json.dumps(old, sort_keys=True))
    columns = [
        "eid",
        "book",
        "quarter",
        "signal",
        "mature",
        "rank",
        "primary",
        "gap",
        *dict.fromkeys(FEATURES + old["features"]),
    ]
    save(t[columns], "events")
    prior = pd.read_csv(
        DIRECT / "direct_events.csv.gz",
        dtype={"id_a": str, "id_b": str},
        parse_dates=["signal"],
        float_precision="round_trip",
    )
    keys = ["book", "id_a", "id_b", "signal"]
    ref = t[t.primary & t.book.eq("rank") & (t.signal.dt.year >= 2005)][
        keys + ["eid"]
    ].merge(prior.drop(columns="eid"), on=keys, validate="1:1")
    check(len(ref) == 1023, "Lost reference")
    save(ref[["eid", *[k for k in ref if k.startswith("model_")]]], "previous")
    d = pd.read_csv(PAY / "inputs/sessions.csv.gz")
    save(
        d.loc[d.book.eq("rank") & d.date.between("1990", "2025"), ["date"]], "calendar"
    )
    for key, columns in [
        ("ledger", ["eid", "group", "case", "entry", "exit", "size", "net", "days"]),
        (
            "daily",
            ["group", "date", "standard", "joint", "standard_gross", "joint_gross"],
        ),
    ]:
        df = pd.read_csv(PAY / f"output/{key}.csv.gz", float_precision="round_trip")
        df = df[df.group.isin(["rank", "cross"])]
        if key == "ledger":
            df = df[df.case.isin(["standard", "joint"])]
            check(
                len(df) == 640 and not df.duplicated(["case", "eid"]).any(),
                "Invalid reference orders",
            )
        save(df[columns], key)
    files = sorted(
        [*PRIVATE.glob("*.csv.gz"), PRIVATE / "arrays.npz", PRIVATE / "direct.json"]
    )
    (PRIVATE / "checksums.json").write_text(
        json.dumps({f.name: digest(f) for f in files}, indent=2)
    )
    print("Verified event histories and following paths", h.shape, p.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    assemble(parser.parse_args().cache)
