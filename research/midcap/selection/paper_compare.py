"""Write paired forecasts for research use. No brokerage, network or automated order support."""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE / "code"), str(BASE.parent / "src")]
from panel import form  # noqa: E402
from paper import digest, score, write_once  # noqa: E402
from selector import decide  # noqa: E402
from settle import evaluate  # noqa: E402
from touch import chances, HORIZONS  # noqa: E402


def example():
    with np.load(BASE / "inputs/example.npz") as z:
        names = z["members"].tolist()
        ix = pd.DatetimeIndex(z["dates"])
        a = pd.DataFrame(z["adjusted"], columns=names, index=ix)
        p = pd.DataFrame(z["last"], columns=names, index=ix)
        return a, p, names, pd.DatetimeIndex(z["sessions"]), str(z["form"])


def write_example(root):
    root.mkdir(parents=True, exist_ok=False)
    a, p, names, cal, known = example()
    assert a.index[-1] == pd.Timestamp("2026-11-20")
    pd.DataFrame({"symbol": names, "known_date": known}).to_csv(root / "members.csv", index=False)
    pd.DataFrame({"date": cal}).to_csv(root / "sessions.csv", index=False)
    a.to_csv(root / "adjusted.csv", index_label="date")
    p.to_csv(root / "last.csv", index_label="date")
    (root / "outcomes.csv").write_bytes((BASE / "inputs/example_quotes.csv").read_bytes())


def compare(adjusted, last, names, sessions, known, day):
    day = pd.Timestamp(day)
    cal = pd.DatetimeIndex(sessions)
    original = score(adjusted, last, names, cal, day, cal[0], known)
    previous = original["forecasts"]
    end = adjusted.index.get_loc(day)
    start = adjusted.index.get_loc(cal[0]) - 253
    ix = adjusted.index[start : end + 1]
    changes = adjusted.loc[ix, names].pct_change(fill_method=None).iloc[1:]
    raw = last.loc[ix[1:], names]
    events, _, _ = form(
        changes.index,
        np.array(names, dtype=str),
        changes.to_numpy("f4"),
        raw.to_numpy("f4"),
        "paper",
        through=day,
    )
    chosen = {
        (r["id_a"], r["id_b"]): r for r in events if r["kind"] == "ou" and r["signal"] == day
    }
    assert set(chosen) == {(row["a"], row["b"]) for row in previous}
    parameters = (BASE / "results/parameters.json").read_bytes()
    fitted = json.loads(parameters)["2026"]
    for row in previous:
        f = chosen[row["a"], row["b"]]
        assert abs(f["gap"] - row["gap"]) < 1e-10
        for k in ("p5", "p10", "p20"):
            f[k] = row[k]
        f["deadline"] = row["research_deadline"]
        f["risk"] = max(0.005, 0.5 * f["innovation"] * np.sqrt(f["deadline"]))
        f["cost_units"] = (0.002 + 0.01 * f["deadline"] / 252) / f["risk"]
        v = decide(fitted, pd.DataFrame([f])).iloc[0]
        alt, walk = chances(
            np.array([abs(f["gap"]) / f["innovation"]]), np.array([f["recent_risk"]])
        )
        row["timing_check"] = {
            name: {"p" + str(h): float(prob[0, j]) for j, h in enumerate(HORIZONS)}
            for name, prob in (("student", alt), ("normal", walk))
        }
        row["comparison"] = dict(
            win_probability=float(v.win_prob),
            breakeven_probability=float(v.breakeven),
            training_frequency=float(v.base_prob),
            gain_when_positive=float(v.mean_gain),
            loss_when_negative=float(v.mean_loss),
            net_estimate=float(v.expected_net),
            passes=bool(v.chosen),
        )
    original["selector_hash"] = digest(parameters)
    original["research_only"] = True
    return original


def settle(saved, quotes):
    if saved.get("research_only") is not True:
        raise ValueError("Expected a comparison journal")
    result = evaluate(saved, quotes)
    result["selector_hash"] = saved["selector_hash"]
    for job, pred in zip(result["observations"], saved["forecasts"], strict=True):
        job["timing_check"] = {
            name: dict(
                values,
                **{
                    "error" + str(h): (values["p" + str(h)] - job["hit" + str(h)]) ** 2
                    if job["complete"]
                    else None
                    for h in HORIZONS
                },
            )
            for name, values in pred.get("timing_check", {}).items()
        }
        spec = pred["comparison"]
        value = job["standard"]["net_per_gross"]
        job["comparison"] = dict(
            **spec,
            win_error=None if value is None else (spec["win_probability"] - float(value > 0)) ** 2,
            benchmark_error=None
            if value is None
            else (spec["training_frequency"] - float(value > 0)) ** 2,
            forecast_error=None if value is None else spec["net_estimate"] - value,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--example", type=Path)
    mode.add_argument("--input", type=Path)
    mode.add_argument("--snapshot", type=Path)
    parser.add_argument("--as-of")
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required.")
    if args.example:
        write_example(args.example)
        return
    if args.demo:
        item = compare(*example(), "2026-11-20")
        item["retrospective_demo"] = True
        observed = settle(item, pd.read_csv(BASE / "inputs/example_quotes.csv"))
        print(json.dumps(dict(snapshot=item, review=observed), indent=2, allow_nan=False))
        return
    ny = pd.Timestamp.now(tz="America/New_York")

    def closed(day):
        if day > str(ny.date()) or (day == str(ny.date()) and ny.hour < 16):
            raise ValueError("Use a completed session after final prices are available.")

    if args.snapshot:
        if not args.quotes:
            parser.error("Provide --quotes for subsequent marks")
        saved = args.snapshot.read_bytes()
        obj = json.loads(saved)
        closed(obj["next_sessions"][-1])
        bars = args.quotes.read_bytes()
        data = settle(
            obj,
            pd.read_csv(
                BytesIO(bars), keep_default_na=False, na_values=[""], dtype={"symbol": str}
            ),
        )
        data.update(snapshot_hash=digest(saved), quotes_hash=digest(bars))
        dest = args.out or BASE / "scores"
    else:
        if not args.as_of:
            parser.error("Provide --as-of YYYY-MM-DD")
        day = pd.Timestamp(args.as_of).strftime("%Y-%m-%d")
        closed(day)

        def read(name):
            return pd.read_csv(
                args.input / (name + ".csv"),
                index_col=0,
                parse_dates=True,
                float_precision="round_trip",
            )

        names = pd.read_csv(args.input / "members.csv", dtype=str, keep_default_na=False)
        assert names.known_date.nunique() == 1
        cal = pd.read_csv(args.input / "sessions.csv", parse_dates=["date"]).date
        data = compare(
            read("adjusted"),
            read("last"),
            names.symbol.tolist(),
            cal,
            names.known_date.iloc[0],
            day,
        )
        data["retrospective_demo"] = day <= "2026-12-23" or day != str(ny.date())
        dest = args.out or BASE / "journal"
    file = dest / (pd.Timestamp(data["as_of"]).strftime("%Y-%m-%d") + ".json")
    write_once(file, data)
    print("Research record saved", file)


if __name__ == "__main__":
    main()
