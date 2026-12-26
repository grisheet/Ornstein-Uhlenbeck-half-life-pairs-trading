"""Download missing daily histories. Use the supplied frozen data for replication."""

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd

R = Path(__file__).resolve().parents[1]
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&period1=1262304000&period2=1798070400&events=div%2Csplits"


def sym(t):
    return str(t).replace("/", "-").replace(".", "-").strip()


def get(s):
    if not re.fullmatch("[A-Z0-9-]+", s):
        return (s, "invalid")
    q = R / "raw" / (s + ".json")
    if q.is_file():
        return (s, "already present")
    for delay in [0, 12, 45]:
        time.sleep(delay)
        r = subprocess.run(
            [
                "curl",
                "--compressed",
                "--max-time",
                "30",
                "-sSL",
                "-w",
                "%{http_code}",
                "-A",
                "Mozilla/5.0 (compatible; OU-Research/1.0)",
                URL.format(quote(s)),
            ],
            capture_output=True,
        )
        code = r.stdout[-3:].decode()
        if code == "404":
            return (s, "unavailable")
        if code == "429":
            time.sleep(60)
        if code == "200":
            try:
                a = json.loads(r.stdout[:-3])["chart"]["result"][0]
                if a["meta"]["currency"] != "USD" or a["meta"]["symbol"] != s:
                    return (s, "mismatch")
                assert a["indicators"]["adjclose"]
                q.write_bytes(r.stdout[:-3])
                return (s, "ok")
            except (ValueError, KeyError, IndexError, AssertionError, TypeError):
                pass
    return (s, "retry failed")


def retrieve(names):
    with ThreadPoolExecutor(2) as pool:
        tasks = []
        for s in names:
            tasks.append(pool.submit(get, s))
            time.sleep(0.68)
            while len(tasks) >= 2:
                print(*tasks.pop(0).result(), flush=True)
        for t in tasks:
            print(*t.result(), flush=True)


if __name__ == "__main__":
    symbols = sorted(
        set(pd.read_csv(R / "inputs/holdings.csv").symbol.dropna().map(sym))
        | {"BIL", "MDY", "SPY"}
    )
    if len(sys.argv) == 2:
        cached = {p.stem for p in Path(sys.argv[1]).glob("*.json")}
        symbols = [s for s in symbols if s not in cached]
    print(len(symbols), "symbols")
    retrieve(symbols)
