"""Score previously saved predictions after 22 sessions. No orders or model refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper import digest, write_once
from trades import remaining, simulate


def evaluate(snapshot, quotes):
    """Return independent per-signal research scores. No additional selection."""
    if snapshot.get("orders_enabled") is not False:
        raise ValueError("Expected a research-only snapshot")
    dates = pd.to_datetime([snapshot["as_of"], *snapshot["next_sessions"]])
    if len(dates) != 23 or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Expected signal date followed by 22 distinct sessions")
    result = dict(
        as_of=snapshot["as_of"],
        through=str(dates[-1].date()),
        retrospective_demo=snapshot["retrospective_demo"],
        orders_enabled=False,
        models_hash=snapshot["models_hash"],
        observations=[],
    )
    if not snapshot["forecasts"]:
        return result
    quotes = quotes.copy()
    quotes["date"] = pd.to_datetime(quotes["date"])
    quotes = quotes.set_index(["date", "symbol"]).sort_index()
    if not quotes.index.is_unique:
        raise ValueError("Duplicated symbol and date")
    for row in snapshot["forecasts"]:
        a, b = row["a"], row["b"]
        legs = [a, b] if row["gap"] < 0 else [b, a]
        grid = pd.MultiIndex.from_product([dates, legs], names=["date", "symbol"])
        if not grid.isin(quotes.index).all():
            raise ValueError("Missing rows. Record unavailable marks as explicit blank fields.")
        x = quotes.reindex(grid)
        adj = x.adj.to_numpy(float).reshape(23, 2)
        last = x["last"].to_numpy(float).reshape(23, 2)
        volume = x.volume.to_numpy(float).reshape(23, 2)
        last = np.where((volume > 0) & (last > 0), last, np.nan)
        if not np.isfinite(adj[0]).all() or not np.isfinite(last[0]).all():
            raise ValueError("Missing signal close")
        if (adj <= 0).any() or np.isinf(adj).any() or np.isinf(last).any():
            raise ValueError("Check price data")
        returns = adj[1:] / adj[:-1] - 1
        path = np.column_stack([returns, last[1:]])[None, :, :]
        distance = np.array([abs(row["gap"])])
        left = remaining(path, distance)[0]
        record = dict(
            long=legs[0],
            short=legs[1],
            passes_filter=row["passes_filter"],
            estimated_net=row["model_expected_net"],
            complete=bool(np.isfinite(left[19])),
        )
        for h in (5, 10, 20):
            key = "p" + str(h)
            record[key] = row[key]
            hit = int(left[:h].min() <= 0.5) if np.isfinite(left[h - 1]) else None
            record["hit" + str(h)] = hit
            record["error" + str(h)] = (row[key] - hit) ** 2 if record["complete"] else None
        for label, fee, borrow, lag in [
            ("standard", 10, 200, 1),
            ("double", 20, 400, 1),
            ("delayed", 10, 200, 2),
        ]:
            stats, _, _ = simulate(path, distance, row["research_deadline"], fee, borrow, lag)
            t = stats.iloc[0]
            record[label] = dict(
                reason=t.reason,
                entry=str(dates[lag].date()) if t.filled else None,
                exit=str(dates[t.exit_day].date()) if t.filled else None,
                net_per_gross=float(t.net) if t.filled else None,
            )
        result["observations"].append(record)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("scores"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require Python assertions.")
    payload = args.snapshot.read_bytes()
    original = json.loads(payload)
    now = pd.Timestamp.now(tz="America/New_York")
    last = original["next_sessions"][-1]
    if last > str(now.date()) or (last == str(now.date()) and now.hour < 16):
        raise ValueError("Wait for all 22 sessions to close")
    from io import BytesIO

    raw = args.quotes.read_bytes()
    bars = pd.read_csv(BytesIO(raw), keep_default_na=False, na_values=[""], dtype={"symbol": str})
    scores = evaluate(original, bars)
    scores.update(snapshot_hash=digest(payload), quotes_hash=digest(raw))
    name = args.out / (pd.Timestamp(scores["as_of"]).strftime("%Y-%m-%d") + ".json")
    write_once(name, scores)
    print("Per-signal evaluation saved", name)


if __name__ == "__main__":
    main()
