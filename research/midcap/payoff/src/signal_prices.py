"""Optional upstream extraction of approved signal-close quotes for the sizing diagnostic."""

from archive_check import panel, PAIRS
from accounts import books
from short import additional
from policy import IN, OUT
import numpy as np
import pandas as pd
import json


def run():
    source = {b.name: b for b in books() if b.name in PAIRS}
    models = json.loads((OUT / "models.json").read_text())
    for b in additional(models, source["rank"].days):
        source[b.name] = b
    all_rows = []
    for group, b in source.items():
        selected = b.signals[b.signals.direct_approval]
        for quarter, q in selected.groupby("quarter"):
            p = panel(group, quarter)
            lookup = {s: i for i, s in enumerate(p.names)}
            for index, row in q.iterrows():
                i = p.dates.get_loc(row.signal)
                a, bid = (row.id_a, row.id_b) if row.gap < 0 else (row.id_b, row.id_a)
                j = [lookup[a], lookup[bid]]
                after = slice(i + 1, i + 23)
                path = np.column_stack((p.returns[after, j], p.prices[after, j]))
                np.testing.assert_array_equal(path, b.paths[index])
                x, y = p.prices[i, j].astype(float)
                assert x > 0 and y > 0
                all_rows.append(
                    dict(
                        group=group,
                        eid=row.eid,
                        signal=row.signal,
                        long=a,
                        short=bid,
                        long_price=x,
                        short_price=y,
                    )
                )
        print(group, len(selected), flush=True)
    f = pd.DataFrame(all_rows)
    assert len(f) == 610 and f.eid.is_unique
    f.to_csv(IN / "signal_prices.csv", index=False)


if __name__ == "__main__":
    run()
