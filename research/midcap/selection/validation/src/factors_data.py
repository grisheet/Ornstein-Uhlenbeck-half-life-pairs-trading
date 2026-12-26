"""Prepare daily public factor observations. One file per source, no forward fill."""

import io
import zipfile
import subprocess
import hashlib
import pandas as pd
from study import IN, ROOT

TITLES = [
    "F-F_Research_Data_5_Factors_2x3_daily_CSV",
    "F-F_Momentum_Factor_daily_CSV",
    "F-F_ST_Reversal_Factor_daily_CSV",
]


def prepare():
    data = []
    refs = []
    for name in TITLES:
        url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}.zip"
        file = ROOT / "work" / (name + ".zip")
        if not file.exists():
            subprocess.run(["curl", "-fsSL", "--max-time", "35", "-o", str(file), url], check=True)
        with zipfile.ZipFile(file) as z:
            lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
        head = next(x for x in lines if x.startswith(",")).strip()
        rows = [line for line in lines if line[:8].isdigit() and line[8] == ","]
        df = pd.read_csv(io.StringIO("\n".join(["date" + head, *rows])), index_col=0)
        df.columns = df.columns.str.strip()
        df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
        assert df.index.is_unique and df.index.is_monotonic_increasing
        data.append(df.loc["1985":"2026-10-30"] / 100)
        refs.append(
            dict(
                file=name,
                url=url,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                through=data[-1].index.max(),
            )
        )
    t = pd.concat(data, axis=1)
    assert t.notna().all().all() and t.abs().max().max() < 0.75
    t.to_csv(IN / "factors.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(refs).to_csv(IN / "factors_sources.csv", index=False)
    print(t.shape, t.index.min(), t.index.max(), t.columns)


if __name__ == "__main__":
    prepare()
