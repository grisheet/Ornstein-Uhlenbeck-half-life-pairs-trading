"""Publicly filed US equities held by IJR. No fund list is inferred from current members."""

import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
IN = ROOT / "inputs"
SEARCH = "https://efts.sec.gov/LATEST/search-index?q=%22S000004313%22&dateRange=custom&startdt=2019-07-01&enddt=2026-12-11&forms=NPORT-P"
AGENT = (
    "OU Research analysis (https://github.com/grisheet/Ornstein-Uhlenbeck-half-life-pairs-trading)"
)


def fetch(file, url):
    if not file.exists():
        time.sleep(0.8)
        blob = subprocess.check_output(
            ["curl", "--compressed", "-fsSL", "--max-time", "35", "--retry", "2", "-A", AGENT, url]
        )
        file.write_bytes(blob)
    return file


def normalize(t):
    return (t or "").replace(".", "-").replace("/", "-").strip()


def collect():
    WORK.mkdir(exist_ok=True)
    IN.mkdir(exist_ok=True)
    doc = json.loads(fetch(WORK / "search.json", SEARCH).read_text())["hits"]
    assert doc["total"]["value"] == len(doc["hits"]) == 29
    rows = []
    for hit in sorted(doc["hits"], key=lambda z: z["_source"]["period_ending"], reverse=True):
        d = hit["_source"]
        assert d["ciks"] == ["0001100663"] and d["form"] == "NPORT-P"
        asof = d["period_ending"]
        adsh = d["adsh"].replace("-", "")
        assert re.fullmatch(r"\d{18}", adsh) and re.fullmatch(r"\d{4}-\d\d-\d\d", asof)
        url = f"https://www.sec.gov/Archives/edgar/data/1100663/{adsh}/primary_doc.xml"
        x = ET.parse(fetch(WORK / (asof + ".xml"), url))
        for e in x.iter():
            e.tag = e.tag.split("}")[-1]
        assert x.findtext(".//seriesId") == "S000004313" and x.findtext(".//repPdDate") == asof
        for a in x.findall(".//invstOrSec"):
            if (
                a.findtext("assetCat") != "EC"
                or a.findtext("curCd") != "USD"
                or float(a.findtext("balance")) <= 0
            ):
                continue
            sym = a.find("identifiers/ticker")
            symbol = normalize(sym.get("value") if sym is not None else "")
            isin = a.find("identifiers/isin")
            rows.append(
                dict(
                    isin=isin.get("value") if isin is not None else "",
                    asof=asof,
                    filed=d["file_date"],
                    symbol=symbol,
                    cusip=a.findtext("cusip"),
                    name=a.findtext("name"),
                    ref=float(a.findtext("valUSD")) / float(a.findtext("balance")),
                    weight=float(a.findtext("pctVal")),
                    url=url,
                )
            )
        print(asof, len(rows), flush=True)
    q = pd.DataFrame(rows).sort_values(["asof", "cusip"])
    assert q["asof"].nunique() == 29 and (q.filed > q["asof"]).all()
    print(q.groupby("asof").agg({"weight": "sum", "symbol": "size"}).round(2))
    q.to_csv(IN / "ijr.csv", index=False)


if __name__ == "__main__":
    collect()
