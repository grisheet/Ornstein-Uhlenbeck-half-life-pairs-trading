"""Recover pre-signal liquidity and dated fund lending disclosures for the IJR proxy."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import numpy as np
import pandas as pd
from base import PRIVATE, require, digest, GZIP
from estimation import fund_inputs
from fund import DATES, END, series
from collect import SERIES


def lending(path):
    tree = ET.parse(path)
    for el in tree.iter():
        el.tag = el.tag.split("}")[-1]
    require(tree.findtext(".//seriesId") == SERIES, "Wrong series")
    info = {}
    for item in tree.findall(".//invstOrSec"):
        key = item.findtext("cusip")
        if not key or key == "000000000":
            continue
        flag = item.find("./securityLending/loanByFundCondition")
        loan = np.nan
        if flag is not None and flag.get("isLoanByFund") == "Y":
            loan = float(flag.get("loanVal"))
        elif item.findtext("./securityLending/isLoanByFund") == "N":
            loan = 0.0
        if key in info:
            info[key] = np.nan
        else:
            val = float(item.findtext("valUSD"))
            info[key] = loan / val if val > 0 else np.nan
    return info


def liquidity(high, low, close, volume):
    """Corwin-Schultz two-day high-low spread estimate, negative daily estimates floored at zero."""
    ok = (high >= low) & (low > 0) & (volume > 0) & (close >= low) & (close <= high)
    h = high.where(ok)
    lo = low.where(ok)
    beta = np.log(h / lo).pow(2).rolling(2).sum()
    gamma = np.log(h.rolling(2).max() / lo.rolling(2).min()).pow(2)
    k = 3 - 2 * np.sqrt(2.0)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spreads = 2 * np.tanh(alpha.clip(lower=0) / 2)
    # Only sessions strictly before T. Dollar turnover uses matched split-adjusted units.
    return pd.DataFrame(
        dict(
            adv=(close * volume).where(ok).rolling(20, min_periods=18).mean().shift(),
            spread=spreads.rolling(20, min_periods=18).mean().shift(),
            valid_days=ok.rolling(20).sum().shift(),
        )
    )


def run(folder):
    data, _, coverage = fund_inputs()
    t, p = data["ou"]
    holdings = pd.read_csv(
        folder / "membership.csv", dtype={"cusip": str}, keep_default_na=False
    )
    clock = DATES[(DATES >= "2023-12-01") & (DATES <= END)]
    hashes = json.loads((folder / "bar_hashes.json").read_text())
    hist = {}
    px = {}
    rets = {}
    actions = {}
    for name, hashcode in hashes.items():
        path = folder / "bars" / name
        require(digest(path) == hashcode, "Changed chart")
        x = json.loads(path.read_text())
        s = path.stem
        prices = series(x, s)
        px[s] = prices["last"].reindex(clock)
        rets[s] = prices.adj.reindex(clock).pct_change(fill_method=None)
        chart = x["chart"]["result"][0]
        q = pd.DataFrame(chart["indicators"]["quote"][0], index=prices.index).reindex(
            clock
        )
        hist[s] = liquidity(q.high, q.low, q.close, q.volume)
        actions[s] = set()
        for k in ("splits", "dividends"):
            for event in chart.get("events", {}).get(k, {}).values():
                day = (
                    pd.Timestamp(event["date"], unit="s", tz="UTC")
                    .tz_convert("America/New_York")
                    .tz_localize(None)
                    .normalize()
                )
                actions[s].add(day)
    px = pd.DataFrame(px)
    rets = pd.DataFrame(rets)
    out = []
    audit = []
    files = {}
    for r in coverage.itertuples():
        path = folder / f"{SERIES}-{r.report}.xml"
        files[path.name] = digest(path)
        ratios = lending(path)
        h = holdings[
            holdings.report.eq(r.report) & holdings.status.eq("matched")
        ].set_index("symbol")
        require(
            len(h) == r.matched
            and h.index.is_unique
            and (h.filed == r.filed).all()
            and r.filed < r.quarter,
            "Disclosure timing",
        )
        names = h.index
        loan = h.cusip.map(ratios)
        audit.append(
            dict(
                quarter=r.quarter,
                report=r.report,
                public=r.filed,
                matched=len(names),
                loan_disclosed=loan.notna().sum(),
                positive_loan=loan.gt(0).sum(),
                loan_above_value=loan.gt(1.001).sum(),
                source=r.filing,
            )
        )

        group = t[t.quarter.dt.to_period("Q").eq(pd.Period(r.quarter, freq="Q"))]
        for e in group.itertuples():
            i = clock.get_loc(e.signal)
            for j, side in enumerate(["long", "short"]):
                bars = p[e.Index]
                symbols = names[px.loc[e.signal, names].eq(bars[0, 2 + j])]
                found = [
                    s
                    for s in symbols
                    if np.array_equal(
                        rets[s].iloc[i : i + 7], bars[:, j], equal_nan=True
                    )
                    and np.array_equal(
                        px[s].iloc[i : i + 7], bars[:, j + 2], equal_nan=True
                    )
                ]
                require(len(found) == 1, "Ambiguous archived identity")
                s = found[0]
                # Confirm the match would be unique at signal time without later marks.
                require(
                    rets.loc[e.signal, symbols].eq(bars[0, j]).sum() == 1,
                    "Ambiguous signal-time identity",
                )
                obs = hist[s].loc[e.signal]
                out.append(
                    dict(
                        eid=e.eid,
                        side=side,
                        code=e.id_a if j == 0 else e.id_b,
                        signal=e.signal,
                        as_of=clock[i - 1],
                        report=r.report,
                        public=r.filed,
                        loan_ratio=loan.loc[s],
                        sigma=rets[s].iloc[i - 20 : i].std(ddof=1),
                        **obs.to_dict(),
                        **{
                            f"action{k}": clock[i + k] in actions[s]
                            for k in range(1, 7)
                        },
                    )
                )
    df = pd.DataFrame(out)
    require(
        len(df) == 2 * len(t) and not df.duplicated(["eid", "side"]).any(),
        "Incomplete lending audit",
    )
    table = pd.DataFrame(audit)
    print(table.drop(columns="source").to_string(index=False))
    print(
        df.groupby("side")[["adv", "spread", "loan_ratio"]].agg(
            ["count", "mean", "median"]
        )
    )
    PRIVATE.mkdir(exist_ok=True)
    for name, v in [("liquidity", df), ("filings", table)]:
        path = PRIVATE / (name + ".csv.gz")
        v.to_csv(path, index=False, compression=GZIP)
        files[path.name] = digest(path)
    files["bar_hashes.json"] = digest(folder / "bar_hashes.json")
    (PRIVATE / "public.json").write_text(json.dumps(files, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
