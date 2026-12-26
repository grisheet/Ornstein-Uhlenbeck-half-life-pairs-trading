"""Stream the archive without writing a five-gigabyte plain-text file."""

import zipfile

import numpy as np
import pandas as pd

from archive import ZIP, R, download

CACHE = R / "cache"
DT = np.dtype(
    [
        ("id", "i4"),
        ("d", "i4"),
        ("sh", "i1"),
        ("ex", "i1"),
        ("prc", "f4"),
        ("ret", "f4"),
        ("shares", "f4"),
    ]
)


def extract():
    h = download()
    hfile = R / "inputs/source_hash.txt"
    if hfile.exists() and hfile.read_text().strip() != h:
        raise ValueError("Historical data changed")
    CACHE.mkdir(exist_ok=True)
    if (CACHE / "complete.txt").exists() and (CACHE / "complete.txt").read_text() == h:
        return
    seen = set()
    n = 0
    with zipfile.ZipFile(ZIP) as z, z.open(z.namelist()[0]) as src:
        rd = pd.read_csv(
            src,
            usecols=range(7),
            chunksize=850000,
            dtype={
                "PERMNO": "int32",
                "date": "category",
                "PRC": "float32",
                "SHROUT": "float32",
                "SHRCD": "float32",
                "EXCHCD": "float32",
            },
            low_memory=False,
        )
        for i, b in enumerate(rd):
            arr = np.empty(len(b), dtype=DT)
            arr["id"] = b.PERMNO
            cats = b.date.cat.categories.str.replace("-", "", regex=False).astype(int).to_numpy()
            assert (b.date.cat.codes >= 0).all()
            arr["d"] = cats[b.date.cat.codes.to_numpy()]
            arr["sh"] = b.SHRCD.fillna(-1).clip(-120, 120)
            arr["ex"] = b.EXCHCD.fillna(-1).clip(-120, 120)
            arr["prc"] = b.PRC
            arr["ret"] = pd.to_numeric(b.RET, errors="coerce")
            arr["shares"] = b.SHROUT
            n += len(b)
            yr = arr["d"] // 10000
            for y in np.unique(yr):
                p = CACHE / f"{y}.bin"
                with p.open("ab" if y in seen else "wb") as f:
                    arr[yr == y].tofile(f)
                seen.add(y)
            if i % 6 == 0:
                print(
                    "parsed",
                    n,
                    "rows",
                    min(seen),
                    max(seen),
                    "last security",
                    arr["id"][-1],
                    flush=True,
                )
    print("rows", n, min(seen), max(seen), flush=True)
    hfile.write_text(h + "\n")
    (CACHE / "complete.txt").write_text(h)


def year(y):
    a = np.fromfile(CACHE / f"{y}.bin", dtype=DT)
    r = pd.DataFrame(a)
    if not np.all(
        (a["id"][1:] > a["id"][:-1]) | ((a["id"][1:] == a["id"][:-1]) & (a["d"][1:] > a["d"][:-1]))
    ):
        assert not r.duplicated(["d", "id"]).any()
        r = r.sort_values(["id", "d"])
    return r


def audit():
    rows = []
    for f in sorted(CACHE.glob("*.bin")):
        d = year(f.stem)
        v = d.ret
        rows.append(
            dict(
                year=f.stem,
                first=d.d.min(),
                last=d.d.max(),
                sessions=d.d.nunique(),
                rows=len(d),
                names=d.id.nunique(),
                missing_return=v.isna().sum(),
                invalid_return=(v < -1).sum(),
                largest_return=v.max(),
                quote_midpoints=(d.prc < 0).sum(),
                stocks=d[d.sh.isin([10, 11])].id.nunique(),
            )
        )
    pd.DataFrame(rows).to_csv(R / "output/archive_audit.csv", index=False)
    print(rows[0], rows[-1])


if __name__ == "__main__":
    extract()
    audit()
