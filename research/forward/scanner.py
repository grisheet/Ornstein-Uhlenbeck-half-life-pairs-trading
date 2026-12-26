"""Point-in-time scanner for the fixed 1,701–2,500 pool. No execution interface."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "transfer"))
from core import ENTRY, PREDICTORS, require, score, signal_features  # noqa:E402
from assemble import benchmark, form  # noqa:E402
from settle import unit_return  # noqa:E402

CALENDAR = ROOT / "sessions.csv"
CLOCK = pd.read_csv(CALENDAR, parse_dates=["date", "open", "close"]).set_index("date")
DATES = CLOCK.index
MODEL = ENTRY / "reference/early_models.json"
MODELS = json.loads(MODEL.read_text())
require(
    MODELS["2025"] == MODELS["2026"] and MODELS["2026"]["full"]["inputs"] == PREDICTORS,
    "Frozen model mismatch",
)


def sessions(day):
    date = pd.Timestamp(day)
    require(date in DATES and 2024 <= date.year <= 2027, "Unsupported decision session")
    quarter = DATES[DATES.to_period("Q") == date.to_period("Q")]
    start = DATES.get_loc(quarter[0])
    return DATES[start - 252 : DATES.get_loc(date) + 1], quarter


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    names: np.ndarray
    returns: np.ndarray
    prices: np.ndarray

    def validate(self):
        require(len(self.dates) > 252, "Need formation period plus a session")
        expected, _ = sessions(self.dates[-1])
        require(self.dates.equals(expected), "Missing, future or shifted sessions")
        require(
            self.names.shape == (800,)
            and self.names.dtype.kind == "U"
            and len(set(self.names)) == 800
            and all(v and v == v.strip() and len(v) <= 60 for v in self.names),
            "Expected 800 unique text identifiers in rank order",
        )
        for v in (self.returns, self.prices):
            require(
                v.shape == (len(expected), 800)
                and v.dtype.kind == "f"
                and not np.isinf(v).any(),
                "Invalid panel",
            )
        require(not (self.returns < -1).any(), "Impossible return")
        data = self.returns[:252]
        usable = (
            (self.prices[251] >= 5)
            & ((self.prices[:252] > 0).mean(0) >= 0.95)
            & (np.isfinite(data) & (data > -1)).all(0)
        ).sum()
        require(usable >= 12, "Too few eligible names")
        return self

    def prefix(self, n):
        from hashlib import sha256

        h = sha256()
        h.update(json.dumps(self.names.tolist()).encode())
        h.update(self.dates[:n].as_unit("ns").asi8.astype("<i8").tobytes())
        for a in (self.returns, self.prices):
            b = a[:n].astype("<f8")
            b[np.isnan(b)] = np.nan
            h.update(b.tobytes())
        return h.hexdigest()

    def save(self, path):
        np.savez_compressed(
            path,
            dates=self.dates.strftime("%Y-%m-%d").to_numpy(dtype=str),
            names=self.names,
            returns=self.returns,
            prices=self.prices,
        )

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as z:
            require(
                set(z.files) == {"dates", "names", "returns", "prices"},
                "Unexpected snapshot fields",
            )
            return cls(
                pd.DatetimeIndex(pd.to_datetime(z["dates"], format="%Y-%m-%d")),
                z["names"],
                z["returns"],
                z["prices"],
            ).validate()


def scan(panel):
    from roundtrip import lot

    panel.validate()
    dates = panel.dates
    _, quarter = sessions(dates[-1])
    events, _, info = form(
        dates,
        panel.names,
        panel.returns,
        panel.prices,
        "bridge",
        set(panel.names[:400]),
        through=min(dates[-1], quarter[-7]),
    )
    market, count = benchmark(panel.returns, panel.prices)
    rows = []
    for event in events:
        day = event["signal"]
        i = dates.get_loc(day)
        left = len(quarter) - 1 - quarter.get_loc(day)
        names = [event["id_a"], event["id_b"]]
        if event["gap"] > 0:
            names.reverse()
        ix = pd.Index(panel.names).get_indexer(names)
        window = panel.returns[i - 251 : i + 1, ix].astype(float)
        feat, _ = signal_features(
            window[None], market[None, i - 251 : i + 1], panel.prices[i, ix][None]
        )
        require(
            abs(feat.gap.iat[0] - abs(event["gap"])) < 1.0e-9 and feat.eligible.iat[0],
            "Signal mismatch",
        )
        version = str(min(2026, day.year))
        value = float(score(MODELS[version]["full"], feat)[0])
        require(np.isfinite(value), "Nonfinite forecast")
        rows.append(
            dict(
                signal=str(day.date()),
                rank=int(event["rank"]),
                long=str(names[0]),
                short=str(names[1]),
                window="standard" if left >= 22 else "late",
                remaining=left,
                expected=value,
                approved=value > 0,
                model=version,
                **lot(feat.iloc[0]),
            )
        )
    return dict(usable=int(count), pairs=int(info["core"]), events=rows)


def outcome(panel, row, holding):
    require(holding in (1, 4), "Only one and four sessions supported")
    start = panel.dates.get_loc(pd.Timestamp(row["signal"])) + 1
    stop = start + holding + 1
    if stop > len(panel.dates):
        return None
    ix = pd.Index(panel.names).get_indexer([row["long"], row["short"]])
    require(ix.min() >= 0, "Unknown security")
    marks = np.column_stack(
        (panel.returns[start:stop, ix], panel.prices[start:stop, ix])
    )
    return dict(
        holding=holding,
        observed=str(panel.dates[stop - 1].date()),
        **unit_return(marks),
    )
