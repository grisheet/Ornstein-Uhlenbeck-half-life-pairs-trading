"""Fetch the public daily stock archive in verifiable ranges. No credentials needed."""

import hashlib
import subprocess
import time
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
URL = "https://www.kaggle.com/api/v1/datasets/download/meliodaz/crsp-with-mkt-ret-68-24"
SIZE = 1124381503
ZIP = R / "raw" / "history.zip"


def download():
    ZIP.parent.mkdir(exist_ok=True)
    tmp = ZIP.with_suffix(".part")
    if not ZIP.exists():
        pos = tmp.stat().st_size if tmp.exists() else 0
        with tmp.open("ab") as f:
            while pos < SIZE:
                end = min(pos + 32 * 1024**2, SIZE)
                for delay in (0, 2, 8, 15):
                    time.sleep(delay)
                    data = subprocess.run(
                        ["curl", "-sSfL", "--range", f"{pos}-{end - 1}", "--max-time", "100", URL],
                        capture_output=True,
                    )
                    if data.returncode == 0 and len(data.stdout) == end - pos:
                        break
                    print(
                        "range failed",
                        pos,
                        end,
                        len(data.stdout),
                        data.returncode,
                        data.stderr[:80],
                        flush=True,
                    )
                else:
                    raise RuntimeError("Check Kaggle availability or source version")
                f.write(data.stdout)
                f.flush()
                pos = end
                print("Downloaded", pos, SIZE, flush=True)
        tmp.rename(ZIP)
    with ZIP.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    print("sha256", h, flush=True)
    with zipfile.ZipFile(ZIP) as f:
        assert f.namelist() == ["crsp_data_dump_daily.csv"]
        assert f.getinfo(f.namelist()[0]).file_size == 5263006843
    return h


if __name__ == "__main__":
    download()
