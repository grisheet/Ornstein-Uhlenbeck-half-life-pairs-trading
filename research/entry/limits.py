"""Risk follow-up. Leave half of each net and beta budget unused at commitment."""

import argparse
import numpy as np
import pandas as pd
from source import load, IN, OUT, REF
from forecast import walk
from early import predict
from portfolio import account, summary, select_book
from checkbook import reconcile
from evidence import PRIMARY


def run(verify=False):
    f, h, m, p, days, _ = load()
    t, _, _ = walk(f, h, m, p, days["rank"])
    with np.load(IN / "data.npz") as z:
        signal = z["signal"]
    early, path, _ = predict(f, h, m, p, days["rank"], signal)
    rows = []
    for group in PRIMARY:
        for method, frame, prices, holding, policy in [
            ("review", t, p, 4, "selected"),
            ("early", early, path, 1, "full"),
        ]:
            q, dates = select_book(frame, days, group)
            for case in ("normal", "joint"):
                for reserve in (0.0, 0.5):
                    daily, trades = account(
                        q, dates, prices, policy, case, holding=holding, reserve=reserve
                    )
                    reconcile(daily, trades, frame, prices, case, holding=holding)
                    stats = summary(daily, trades)
                    alarm = (
                        (abs(daily.beta) > 0.02)
                        | (abs(daily.net) > 0.01)
                        | (daily.gross > 0.5)
                    )
                    rows.append(
                        dict(
                            group=group,
                            model=method,
                            case=case,
                            reserve=reserve,
                            alarm_days=alarm.sum(),
                            **stats,
                        )
                    )
    result = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "limits.csv", index=False)
    if verify:
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / "limits.csv"),
            pd.read_csv(REF / "limits.csv"),
            rtol=1e-8,
            atol=1e-11,
        )
    print(
        result.loc[
            result.group.eq("combined"),
            [
                "model",
                "case",
                "reserve",
                "trades",
                "alarm_days",
                "peak_beta",
                "total",
                "exposure",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
