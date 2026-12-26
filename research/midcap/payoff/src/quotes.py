"""Optional upstream collection of additional indicative open prints from the original cache."""

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent / "selection/code"), str(ROOT.parent / "src")]
from extract_open import frame, sources  # noqa: E402


def run():
    names = pd.read_csv(ROOT / "inputs/links.csv.gz", keep_default_na=False, dtype={"id": str})
    mapping = names.set_index(["book", "quarter", "id"]).ticker.to_dict()
    book = pd.read_csv(ROOT / "output/trades.csv", dtype={"long": str, "short": str})
    active = book[book.group.isin(["rank", "recent", "fund"]) & book.signal.ge("2015-01-01")]
    wanted = set()
    for r in active.itertuples():
        for member in (r.long, r.short):
            sym = mapping[r.group, r.quarter, member]
            if sym:
                wanted.update([(sym, r.entry), (sym, r.exit)])
    raw = sources()
    rows = []
    for sym in sorted({k for k, d in wanted}):
        panel = frame(sym, raw[sym])
        for s, d in sorted(wanted):
            if s == sym and d in panel.index:
                v = panel.loc[d]
                rows.append(dict(ticker=s, date=d, ratio=v.ratio, ret=v.ret))
    pd.DataFrame(rows).to_csv(ROOT / "inputs/extra_opens.csv", index=False)
    print("Additional print coverage", len(rows), len(wanted))


if __name__ == "__main__":
    run()
