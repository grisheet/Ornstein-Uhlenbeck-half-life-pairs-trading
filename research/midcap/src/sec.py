"""Rebuild the point-in-time MDY quarterly universe from public N-PORT records."""

import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]


def fetch(name, url):
    path = R / "raw" / name
    if not path.is_file():
        time.sleep(0.75)
        out = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "40",
                "-A",
                "OU Research analysis (https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading)",
                url,
            ]
        )
        path.write_bytes(out)
    return path


def main():
    (R / "raw").mkdir(exist_ok=True)
    src = fetch("mdy.json", "https://data.sec.gov/submissions/CIK0000936958.json")
    d = pd.DataFrame(json.load(src.open())["filings"]["recent"])
    records = []
    for r in d[(d.form == "NPORT-P") & (d.filingDate <= "2026-12-11")].itertuples():
        url = (
            "https://www.sec.gov/Archives/edgar/data/936958/"
            + r.accessionNumber.replace("-", "")
            + "/primary_doc.xml"
        )
        doc = ET.parse(fetch(r.reportDate.replace("-", "") + ".xml", url))
        for e in doc.iter():
            e.tag = e.tag.split("}")[-1]
        assert doc.findtext(".//regCik").lstrip("0") == "936958"
        for el in doc.findall(".//invstOrSec"):
            if el.findtext("assetCat") != "EC" or el.findtext("curCd") != "USD":
                continue
            tk = el.find("identifiers/ticker")
            records.append(
                dict(
                    asof=r.reportDate,
                    filed=r.filingDate,
                    public_utc=r.acceptanceDateTime,
                    symbol=tk.get("value") if tk is not None else "",
                    security=el.findtext("name"),
                    cusip=el.findtext("cusip"),
                    reference=float(el.findtext("valUSD")) / float(el.findtext("balance")),
                    weight_pct=float(el.findtext("pctVal")),
                    url=url,
                )
            )
        print(r.reportDate, len(records), flush=True)
    t = pd.DataFrame(records).sort_values(["filed", "symbol"])
    t.to_csv(R / "inputs/holdings.csv", index=False)
    print(t.groupby("filed").symbol.agg(["size", "nunique"]), t.symbol.nunique())


if __name__ == "__main__":
    main()
