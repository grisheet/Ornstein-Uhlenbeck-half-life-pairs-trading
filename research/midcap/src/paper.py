"""Point-in-time research recorder. No network, orders, account integration or automatic execution."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import predict
from panels import IN, source, trailing_report
from signals import OUT, events


def digest(data):
    return hashlib.sha256(data).hexdigest()


def score(adj, last, members, calendar, day, quarter, form, fitfile=None):
    # Calendar is a pre-announced session list, not a price-history endpoint.
    day = pd.Timestamp(day)
    quarter = pd.Timestamp(quarter)
    form = pd.Timestamp(form)
    cal = pd.DatetimeIndex(calendar)
    assert day in cal and cal.is_monotonic_increasing and cal.is_unique
    assert cal[0] == quarter and day.to_period("Q") == quarter.to_period("Q") == cal[-1].to_period(
        "Q"
    )
    if len(cal) - 1 - cal.get_loc(day) < 22:
        raise ValueError("Inside the final 22 scheduled sessions")
    assert len(members) == len(set(members)) and len(members) >= 100
    assert all(str(x).strip() and pd.notna(x) for x in members)
    u = adj.loc[:day, sorted(members)]
    p = last.loc[:day, sorted(members)]
    assert u.index.is_unique and u.index.is_monotonic_increasing and p.index.equals(u.index)
    assert u.index[-1] == day and u.index[u.index >= quarter].equals(cal[cal <= day])
    k = u.index.get_loc(quarter)
    assert k >= 253 and form <= u.index[k - 1] < quarter
    u = u.iloc[k - 253 :]
    p = p.reindex(u.index)
    assert not np.isinf(u.to_numpy()).any() and not np.isinf(p.to_numpy()).any()
    assert u.where(u > 0).notna().sum().sum() == u.notna().sum().sum()
    r = u.pct_change(fill_method=None).iloc[1:].to_numpy(dtype="f4")
    p = p.iloc[1:]
    a, _, _, meta = events(
        p.index, p.columns.to_numpy(dtype=str), r, p.to_numpy(dtype="f4"), "paper", cutoff=day
    )
    fitfile = Path(fitfile or OUT / "fitted_models.json")
    model = fitfile.read_bytes()
    params = json.loads(model)
    year = 2026 if day.year >= 2026 else day.year
    if year < 2026:
        raise ValueError("Use this recorder only for the frozen 2026 or subsequent paper cycle")
    rows = []
    now = pd.DataFrame([z for z in a if z["signal"] == day])
    if len(now):
        fore = predict(params[str(year)], now)
        for i, t in now.iterrows():
            x = fore.loc[i]
            rows.append(
                dict(
                    a=str(t.id_a),
                    b=str(t.id_b),
                    gap=float(t.gap),
                    half_life=float(t.half_life),
                    p5=float(x.p5),
                    p10=float(x.p10),
                    p20=float(x.p20),
                    research_deadline=int(x.deadline),
                    model_expected_net=float(x.est_net),
                    passes_filter=bool(x.accept),
                )
            )
    input_bytes = (
        u.to_csv(float_format="%.14g").encode()
        + p.to_csv(float_format="%.14g").encode()
        + str((list(cal), form)).encode()
    )
    next_dates = cal[cal.get_loc(day) + 1 : cal.get_loc(day) + 23].strftime("%Y-%m-%d").tolist()
    return dict(
        as_of=str(day.date()),
        next_sessions=next_dates,
        quarter=str(quarter.date()),
        membership_known=str(form.date()),
        model_year=year,
        input_hash=digest(input_bytes),
        models_hash=digest(model),
        coverage=len(members),
        eligible=int(meta["eligible"]),
        pairs=int(meta["pairs"]),
        orders_enabled=False,
        forecasts=rows,
    )


def write_once(path, payload):
    # Exclusive creation prevents accidental rewrites. It is not an independent timestamp authority.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        json.dump(
            dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **payload),
            f,
            indent=2,
            allow_nan=False,
        )


def example_data():
    q = pd.read_csv(OUT / "security_map.csv", parse_dates=["filed", "asof"], keep_default_na=False)
    names, meta = trailing_report(q, pd.Timestamp("2026-09-30"), "verified_ticker")
    a = source("adj")
    p = source("last").where(source("volume") > 0)
    # Only the session dates of later observations are used. No subsequent prices enter the score.
    ext = pd.read_csv(IN / "extension.csv", parse_dates=["date"])
    cal = a.loc["2026-10-01":].index.union(pd.DatetimeIndex(ext.date.unique())).sort_values()
    return a, p, names, cal, meta["filing"]


def demo():
    a, p, names, cal, filed = example_data()
    study = score(a, p, names, cal, "2026-11-20", "2026-10-01", filed)
    study["retrospective_demo"] = True
    return study


def example(root):
    # Historical values for explaining the file format. No price after the signal is in the inputs.
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    a, p, names, cal, filed = example_data()
    i = a.index.get_loc(cal[0])
    idx = a.index[i - 253 : a.index.get_loc("2026-11-20") + 1]
    pd.DataFrame({"date": cal}).to_csv(root / "sessions.csv", index=False)
    pd.DataFrame({"symbol": names, "known_date": filed}).to_csv(root / "members.csv", index=False)
    a.loc[idx, names].to_csv(root / "adjusted.csv", index_label="date")
    p.loc[idx, names].to_csv(root / "last.csv", index_label="date")
    # Preserve the provider's original decimals when writing the example subset.
    x = pd.read_csv(IN / "extension.csv", dtype=str, keep_default_na=False)
    x[x.symbol.isin(["ESNT", "MTG"]) & (x.date >= "2026-11-20")].to_csv(
        root / "outcomes.csv", index=False
    )


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--demo", action="store_true")
    pa.add_argument(
        "--example", type=Path, help="Create example input files for a historical replay"
    )
    pa.add_argument("--input", type=Path)
    pa.add_argument("--as-of")
    pa.add_argument("--out", type=Path, default=Path("journal"))
    args = pa.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable validation checks")
    if args.example:
        example(args.example)
        print("Historical example created in", args.example)
        return
    if args.demo:
        print(json.dumps(demo(), indent=2))
        return
    if args.input is None or args.as_of is None:
        pa.error("Use --demo or provide --input and --as-of")
    root = args.input

    def frame(k):
        return pd.read_csv(root / k, index_col=0, parse_dates=True, float_precision="round_trip")

    names = pd.read_csv(root / "members.csv", dtype={"symbol": str}, keep_default_na=False)
    cal = pd.read_csv(root / "sessions.csv", parse_dates=["date"]).date
    assert names.known_date.nunique() == 1 and names.known_date.notna().all()
    if pd.Timestamp(args.as_of).date() > dt.datetime.now(dt.timezone.utc).date():
        raise ValueError("Future session")
    run = score(
        frame("adjusted.csv"),
        frame("last.csv"),
        names.symbol.tolist(),
        cal,
        args.as_of,
        cal.iloc[0],
        names.known_date.iloc[0],
    )
    ny = pd.Timestamp.now(tz="America/New_York")
    run["retrospective_demo"] = run["as_of"] <= "2026-12-23" or run["as_of"] != str(ny.date())
    if run["as_of"] == str(ny.date()) and ny.hour < 16:
        raise ValueError("Wait for final prices after the market close")
    if run["as_of"] > str(ny.date()):
        raise ValueError("Future session in New York")
    file = args.out / (run["as_of"] + ".json")
    write_once(file, run)
    print("Research snapshot saved", file, "number of signals", len(run["forecasts"]))


if __name__ == "__main__":
    main()
