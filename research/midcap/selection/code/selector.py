"""A two-part return forecast. Fit only on earlier, settled mid-cap observations."""

import json

import numpy as np
import pandas as pd
from bands import IN, OUT
from panel import DESCRIPTORS
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from trades import simulate


def load_data():
    events = pd.read_csv(
        IN / "events.csv.gz",
        parse_dates=["signal", "quarter", "mature"],
        dtype={"id_a": str, "id_b": str},
        float_precision="round_trip",
    )
    days = pd.read_csv(IN / "calendar.csv.gz", parse_dates=["date"])
    with np.load(IN / "marks.npz") as f:
        paths = f["path"]
    assert len(events) == len(paths) and np.array_equal(events.eid, np.arange(len(events)))
    assert not days.duplicated(["book", "date"]).any()
    return events, days, paths


def labels(events, paths):
    """Outcomes are intentionally separate from the signal dictionary."""
    parts = []
    for i in range(0, len(events), 1500):
        block = events.iloc[i : i + 1500]
        idx = block.eid.to_numpy()
        t, _, _ = simulate(paths[idx], abs(block.gap.to_numpy()), block.deadline.to_numpy())
        part = t[
            ["filled", "gross", "fees", "borrow", "net", "reason", "exit_day", "midpoint"]
        ].copy()
        part.index = idx
        parts.append(part)
    return pd.concat(parts).rename_axis("eid")


def select_training(x, calendar, year):
    start = pd.Timestamp(year, 1, 1)
    history = calendar[calendar < start]
    end = history[-5] if year <= 2025 else pd.Timestamp("2025-01-01")
    active = (
        (x.book == "rank")
        & x.kind.eq("ou")
        & (x.signal >= pd.Timestamp(max(1995, year - 15), 1, 1))
        & (x.mature < end)
        & x.filled
    )
    return x.loc[active].copy(), end


def estimate(train):
    assert train.kind.eq("ou").all() and train.book.eq("rank").all() and train.filled.all()
    x = train[DESCRIPTORS].to_numpy()
    y = train.net.to_numpy()
    risk = train.risk.to_numpy()
    win = y > 0
    assert np.isfinite(x).all() and np.isfinite(y).all() and min(np.bincount(win.astype(int))) > 10
    w = 1 / np.sqrt(train.groupby("signal").eid.transform("size").to_numpy())
    w = w / w.mean()
    center = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.maximum(1e-14, np.average((x - center) ** 2, axis=0, weights=w)))
    z = ((x - center) / sd).clip(-5, 5)
    freq = float(np.average(win, weights=w))
    model = {
        "features": DESCRIPTORS,
        "center": center.tolist(),
        "sd": sd.tolist(),
        "frequency": freq,
    }
    clf = LogisticRegression(C=10 / len(train), tol=1e-10, max_iter=1500)
    clf.fit(z, win, sample_weight=w)
    assert clf.n_iter_[0] < clf.max_iter
    model["win"] = [float(clf.intercept_.item()), *clf.coef_[0].tolist()]
    magnitude = np.minimum(abs(y) / risk, 3.0)
    for side, use in [("gain", win), ("loss", ~win)]:
        reg = Ridge(alpha=0.5 * w[use].sum())
        reg.fit(z[use], magnitude[use], sample_weight=w[use])
        model[side] = [float(reg.intercept_), *reg.coef_.tolist()]
    return model


def decide(model, frame):
    assert model["features"] == DESCRIPTORS
    z = ((frame[DESCRIPTORS].to_numpy() - model["center"]) / model["sd"]).clip(-5, 5)
    assert np.isfinite(z).all()

    def apply(key):
        q = model[key]
        return z @ np.array(q[1:]) + q[0]

    p = expit(apply("win"))
    s = frame.risk.to_numpy()
    gain = s * np.clip(apply("gain"), 0.03, 3.0)
    loss = s * np.clip(apply("loss"), 0.03, 3.0)
    estimate = p * gain - (1.0 - p) * loss
    return pd.DataFrame(
        dict(
            win_prob=p,
            base_prob=model["frequency"],
            mean_gain=gain,
            mean_loss=loss,
            breakeven=loss / (gain + loss),
            expected_net=estimate,
            chosen=estimate > 0,
        ),
        index=frame.index,
    )


def forecast(events, days, paths):
    lab = labels(events, paths)
    cal = pd.DatetimeIndex(days[days.book == "rank"].date)
    f = events.join(lab, on="eid", validate="one_to_one")
    registry = []
    models = {}
    chunks = []
    for year in range(2005, 2027):
        historical, until = select_training(f, cal, year)
        test = events[events.primary & (events.signal.dt.year == year)].copy()
        assert len(test) > 0 and historical.mature.max() < until <= test.signal.min()
        assert not set(historical.eid).intersection(test.eid)
        model = estimate(historical)
        models[year] = model
        registry.append(
            dict(
                year=year,
                first=historical.signal.min(),
                last_mature=historical.mature.max(),
                before=until,
                first_test=test.signal.min(),
                examples=len(historical),
                dates=historical.signal.nunique(),
                base_rate=model["frequency"],
                primary=int(historical.primary.sum()),
            )
        )
        a = test[test.kind == "ou"]
        conv = a.join(decide(model, a))
        b = test[test.kind == "shock"].copy()
        b["chosen"] = b.accept
        chunks.extend([conv, b])
    joined = pd.concat(chunks).sort_values("eid").reset_index(drop=True)
    assert joined.eid.is_unique
    assert (
        joined.loc[joined.kind.eq("ou"), "chosen"]
        == (
            joined.loc[joined.kind.eq("ou"), "win_prob"]
            > joined.loc[joined.kind.eq("ou"), "breakeven"]
        )
    ).all()
    return joined.join(lab, on="eid"), pd.DataFrame(registry), models


def run():
    events, days, paths = load_data()
    results, records, models = forecast(events, days, paths)
    records.to_csv(OUT / "training.csv", index=False)
    with (OUT / "parameters.json").open("w") as f:
        json.dump(models, f, indent=1, allow_nan=False)
    fields = [
        "eid",
        "book",
        "kind",
        "quarter",
        "signal",
        "mature",
        "rank",
        "id_a",
        "id_b",
        "gap",
        "deadline",
        "accept",
        "chosen",
        "p5",
        "p10",
        "p20",
        "est_net",
        "est_ret10",
        "pretrend",
        "win_prob",
        "base_prob",
        "mean_gain",
        "mean_loss",
        "breakeven",
        "expected_net",
        "filled",
        "reason",
        "exit_day",
        "midpoint",
        "gross",
        "fees",
        "borrow",
        "net",
    ]
    results[fields].to_csv(
        OUT / "scored_events.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Saved", len(results), "tests and", len(models), "annual fits")
    print(records.loc[records.year.isin([2005, 2015, 2025, 2026])].to_string(index=False))


if __name__ == "__main__":
    run()
