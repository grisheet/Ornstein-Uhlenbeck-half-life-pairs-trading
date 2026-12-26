"""Verify historical single-pair decisions against the two batch forecast files."""

import json
import numpy as np
import pandas as pd
from source import load, IN, REF, OUT, require
from paper import decision
from settle import unit_return


def run():
    t, h, m, p, _, _ = load()
    with np.load(IN / "data.npz") as z:
        signal = z["signal"]
    calendar = pd.DatetimeIndex(
        pd.read_csv(REF / "sessions.csv", parse_dates=["date"]).date
    )
    for phase, prefix in [("signal", "early_"), ("review", "")]:
        ref = pd.read_csv(
            OUT / (prefix + "signals.csv.gz"), float_precision="round_trip"
        ).set_index("eid")
        offset = int(phase == "review")
        count = 0
        exported = False
        for row in t[t.primary & t.signal.dt.year.ge(2005)].itertuples():
            i = row.Index
            if offset and not ref.at[row.eid, "valid"]:
                continue
            end = calendar.get_loc(row.signal)
            dates = calendar[end - 251 : end + 1 + offset]
            r = np.vstack([h[i], p[i, :offset, :2]])
            market = np.r_[signal[i, 0], m[i, : 251 + offset]]
            price = p[i, 0, 2:] if offset else signal[i, 1:]
            event = dict(
                pair=f"pair-{row.eid}",
                as_of=str(dates[-1].date()),
                signal=str(row.signal.date()),
                phase=phase,
                dates=dates.strftime("%Y-%m-%d").tolist(),
                long=r[:, 0].tolist(),
                short=r[:, 1].tolist(),
                market=market.tolist(),
                prices=price.tolist(),
            )
            outcome = decision(event)
            marks = p[i, offset : offset + 1 + outcome["horizon_sessions"]]
            result = unit_return(marks)
            require(
                abs(result["net"] - ref.at[row.eid, "outcome"]) < 1e-11,
                "Future cash flow mismatch",
            )
            np.testing.assert_allclose(
                outcome["expected_net"], ref.at[row.eid, "full"], atol=1.0e-11, rtol=0
            )
            expected = (
                ref.at[row.eid, "eligible"]
                and ref.at[row.eid, "full"] > 0
                and (
                    not offset
                    or not (ref.at[row.eid, "break_flag"] or ref.at[row.eid, "stress"])
                )
            )
            require(
                expected == (outcome["pre_screen"] == "candidate"), "Screen mismatch"
            )
            if not exported and row.book == "recent":
                (OUT / (phase + ".json")).write_text(json.dumps(event))
                exported = True
            count += 1
        print("Isolated forecasts reproduced", phase, count, flush=True)
        require(count == 4545 - offset and exported, "Unexpected number of scores")


if __name__ == "__main__":
    run()
