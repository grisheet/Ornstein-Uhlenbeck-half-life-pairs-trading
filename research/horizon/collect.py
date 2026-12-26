"""Optional public data acquisition for the IJR transfer check. No trading access."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET
import pandas as pd

SEC = "OU Research analysis (https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading)"
SERIES = "S000004313"
SEARCH = "https://efts.sec.gov/LATEST/search-index?q=%22S000004313%22&dateRange=custom&startdt=2024-04-01&enddt=2026-12-01&forms=NPORT-P"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&period1=1701388800&period2=1798070400&events=div%2Csplits"


def fetch(url, agent):
    result = subprocess.run(
        [
            "curl",
            "--compressed",
            "-sSL",
            "--max-time",
            "35",
            "-A",
            agent,
            "-w",
            "%{http_code}",
            url,
        ],
        capture_output=True,
    )
    code = result.stdout[-3:]
    if code == b"429":
        raise RuntimeError("Source request limit. Stop requests and retry later.")
    if result.returncode != 0 or code != b"200":
        return None, code.decode("ascii", errors="replace")
    return result.stdout[:-3], "200"


def filings(folder):
    folder.mkdir(parents=True, exist_ok=True)

    def sec(path, url):
        if not path.exists():
            time.sleep(0.8)
            data, code = fetch(url, SEC)
            if data is None:
                raise RuntimeError(f"SEC download failed {code}: {url}")
            path.write_bytes(data)
        return path

    obj = json.loads(sec(folder / (SERIES + ".json"), SEARCH).read_bytes())
    if obj["timed_out"] or obj["hits"]["total"]["value"] != len(obj["hits"]["hits"]):
        raise ValueError("Incomplete N-PORT search")
    rows = []
    for hit in obj["hits"]["hits"]:
        entry = hit["_source"]
        report = entry["period_ending"]
        if not "2024-06-30" <= report <= "2026-06-30":
            continue
        accession = entry["adsh"].replace("-", "")
        if (
            not re.fullmatch("[0-9]{18}", accession)
            or dt.date.fromisoformat(report).isoformat() != report
        ):
            raise ValueError("Invalid accession or date")
        url = (
            "https://www.sec.gov/Archives/edgar/data/1100663/"
            + accession
            + "/primary_doc.xml"
        )
        root = ET.parse(sec(folder / (SERIES + "-" + report + ".xml"), url))
        for el in root.iter():
            el.tag = el.tag.split("}")[-1]
        if (
            root.findtext(".//seriesId") != SERIES
            or root.findtext(".//regCik").lstrip("0") != "1100663"
            or root.findtext(".//repPdDate") != report
            or root.findtext(".//submissionType") != "NPORT-P"
        ):
            raise ValueError("Wrong filing")
        for el in root.findall(".//invstOrSec"):
            if (
                el.findtext("assetCat") != "EC"
                or el.findtext("curCd") != "USD"
                or el.findtext("payoffProfile") != "Long"
            ):
                continue
            balance = float(el.findtext("balance"))
            tick = el.find("identifiers/ticker")
            sym = (
                tick.get("value", "").strip().replace("/", "-").replace(".", "-")
                if tick is not None
                else ""
            )
            rows.append(
                dict(
                    report=report,
                    filed=entry["file_date"],
                    url=url,
                    symbol=sym,
                    cusip=el.findtext("cusip"),
                    weight=float(el.findtext("pctVal")),
                    reference=float(el.findtext("valUSD")) / balance
                    if balance > 0
                    else 0,
                )
            )
    t = pd.DataFrame(rows).sort_values(["report", "symbol"])
    if t.report.nunique() != 9 or t.url.nunique() != 9:
        raise ValueError("Expected nine distinct filings")
    return t


def download(folder):
    t = filings(folder)
    t.to_csv(folder / "holdings.csv", index=False)
    selected = sorted({s for s in t.symbol if re.fullmatch("[A-Z][A-Z0-9-]{0,9}", s)})
    print(
        t.groupby("report").weight.agg(["size", "sum"]),
        len(selected),
        "symbols",
        flush=True,
    )
    bars = folder / "bars"
    bars.mkdir(exist_ok=True)

    def quote(sym):
        path = bars / (sym + ".json")
        if path.is_file():
            return "cached"
        data, status = fetch(
            URL.format(sym), "Mozilla/5.0 (compatible; OU-Research/1.0)"
        )
        if not data:
            return "missing " + status
        try:
            q = json.loads(data)["chart"]["result"][0]
            meta = q["meta"]
            if (
                meta["symbol"] != sym
                or meta["currency"] != "USD"
                or meta["instrumentType"] != "EQUITY"
            ):
                return "unmatched"
            if not q["indicators"]["adjclose"][0]["adjclose"] or not q["timestamp"]:
                return "empty"
        except (ValueError, TypeError, IndexError, KeyError):
            return "invalid"
        path.write_bytes(data)
        return "ok"

    with ThreadPoolExecutor(2) as pool:
        pending = []
        for sym in selected:
            if not (bars / (sym + ".json")).exists():
                time.sleep(0.7)
            pending.append((sym, pool.submit(quote, sym)))
            if len(pending) >= 2:
                name, req = pending.pop(0)
                print(name, req.result(), flush=True)
        for name, req in pending:
            print(name, req.result(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    download(cli.parse_args().folder)
