"""Price-based entry and stopping decisions with annual, strictly earlier training windows."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from formation import FEATURES, CONTEXT
from engine import Book, Fills

ROOT = Path(__file__).resolve().parents[1]
IN, OUT = ROOT / "inputs", ROOT / "output"
GZIP = {"method": "gzip", "mtime": 0}
FEATURES0 = FEATURES + CONTEXT + ["cost_to_risk"]
STATE = ["remaining", "move1", "move5", "relative_vol", "best", "worst", "market_move"]
MIN_FIT = 60


def inputs():
    t = pd.read_csv(
        IN / "events.csv.gz",
        dtype={"id_a": str, "id_b": str, "upper_id": str},
        parse_dates=["signal", "quarter", "mature"],
        float_precision="round_trip",
    )
    with np.load(IN / "marks.npz") as z:
        paths = z["path"]
    assert np.array_equal(t.eid, np.arange(len(t))) and paths.shape == (len(t), 22, 4)
    days = pd.read_csv(IN / "sessions.csv.gz", parse_dates=["date"])
    calendars = {k: pd.DatetimeIndex(x.date) for k, x in days.groupby("book")}
    assert calendars["cross"].equals(calendars["rank"][calendars["rank"].year >= 2005])
    assert (t.signal.dt.to_period("Q") == t.quarter.dt.to_period("Q")).all()
    assert np.isfinite(t[FEATURES + CONTEXT]).all().all()
    assert not t.duplicated(["book", "signal", "rank"]).any()
    for name, g in t.groupby("book"):
        ix = calendars[name]
        pos = ix.get_indexer(g.signal)
        assert ix.is_monotonic_increasing and ix.is_unique and pos.min() >= 0
        assert (ix[pos + 22] == g.mature).all()
        assert (g.mature.dt.to_period("Q") == g.signal.dt.to_period("Q")).all()
        for d, y in g[g.primary].groupby("quarter"):
            assert d == ix[ix.to_period("Q") == d.to_period("Q")][0]
            p = y[["id_a", "id_b"]].drop_duplicates()
            assert len(p) <= 80 and len(set(p.id_a) | set(p.id_b)) == 2 * len(p)
            if name == "cross":
                assert ((y.upper_id == y.id_a) ^ (y.upper_id == y.id_b)).all()
    return t, paths, calendars


def as_book(name, ix, s, paths):
    quarters = ix[~ix.to_period("Q").duplicated()]
    return Book(
        name,
        ix,
        s.reset_index(drop=True),
        paths,
        pd.Series(pd.NaT, index=quarters, dtype="datetime64[ns]"),
    )


def labels(t, paths, calendars):
    # One independent unit pair per row. There is no portfolio sizing or selection here.
    net = np.zeros((len(t), 3))
    for name, g in t.groupby("book"):
        f = g.sort_values(["signal", "rank"])
        for i, h in enumerate((5, 10, 20)):
            b = as_book(name, calendars[name], f.assign(deadline=h), paths[f.index])
            v = Fills(b)
            y = (v.gross - 10 * v.fees - 2 * v.carry).sum(axis=1)
            net[f.index, i] = np.where(v.filled, y, np.nan)
    assert (np.isnan(net).all(axis=1) == np.isnan(net).any(axis=1)).all()
    return net


def scale(frame):
    return np.maximum(0.005, frame.innovation.to_numpy() * 0.5 * np.sqrt(10))


def features(frame, marks=None, entry=1):
    """The input is physically restricted to observed closes by the caller."""
    sigma = frame.innovation.to_numpy()
    risk = scale(frame)
    x = frame[FEATURES + CONTEXT].copy()
    x["cost_to_risk"] = (0.002 + 0.01 * 10 / 252) / risk
    if marks is None:
        return x, np.ones(len(frame), bool)
    n, h, k = marks.shape
    assert h in (5, 10) and n == len(frame) and k == 4
    returns, price = marks[:, :, :2], marks[:, :, 2:]
    good = np.isfinite(returns) & (returns > -1) & np.isfinite(price) & (price != 0)
    moves = np.log1p(np.where(good, returns, 0.0))
    changes = moves[:, :, 0] - moves[:, :, 1]
    progress = np.cumsum(changes, axis=1) / abs(frame.gap.to_numpy()[:, None])
    eligible = good.all(axis=(1, 2)) & (abs(progress[:, entry - 1 :]) < 0.5).all(axis=1)
    x["remaining"] = 1 - progress[:, -1]
    x["move1"] = changes[:, -1] / sigma
    x["move5"] = changes[:, -5:].sum(axis=1) / (sigma * np.sqrt(5))
    x["relative_vol"] = changes.std(axis=1, ddof=1) / sigma
    x["best"] = progress.max(axis=1)
    x["worst"] = progress.min(axis=1)
    x["market_move"] = moves.sum(axis=(1, 2)) / (2 * sigma * np.sqrt(h))
    assert list(x) == FEATURES0 + STATE
    return x, eligible


def fit(x, y, dates, stage):
    assert x.index.equals(dates.index) and len(y) == len(x)
    fields = FEATURES0 + (STATE if stage else [])
    assert list(x.columns) == fields
    if len(x) < MIN_FIT:
        return dict(features=fields, default={0: 0.0, 5: 1.0, 10: 0.0}[stage], n=len(x))
    z = x.to_numpy()
    w = 1.0 / np.sqrt(dates.groupby(dates).transform("size").to_numpy())
    w = w / w.sum()
    center = w @ z
    sd = np.sqrt(np.maximum(w @ ((z - center) ** 2), 1e-14))
    v = np.clip((z - center) / sd, -5, 5)
    X = np.column_stack([np.ones(len(v)), v])
    ridge = np.diag([0.0] + [0.5] * z.shape[1])
    cross = X.T * w
    beta = np.linalg.solve(cross @ X + ridge, cross @ np.clip(y, -4, 4))
    assert np.isfinite(beta).all()
    return dict(
        features=fields, mean=center.tolist(), sd=sd.tolist(), beta=beta.tolist(), n=len(x)
    )


def apply(model, x):
    assert list(x) == model["features"]
    if "default" in model:
        return np.full(len(x), model["default"])
    z = np.clip((x.to_numpy() - model["mean"]) / model["sd"], -5, 5)
    return model["beta"][0] + z @ np.asarray(model["beta"][1:])


def review(model, frame, marks=None, entry=1):
    x, still = features(frame, marks, entry)
    return np.where(still, apply(model, x) * scale(frame), np.nan)


def training(t, calendar, yr):
    cutoff = calendar[calendar < pd.Timestamp(min(yr, 2025), 1, 1)][-5]
    ok = t.book.eq("rank") & t.signal.ge(pd.Timestamp(yr - 15, 1, 1)) & t.mature.lt(cutoff)
    return ok.to_numpy(), cutoff


def annual(t, paths, cal, net, omit=None, delayed=True):
    # Each training observation has its own vintage's continuation decisions.
    # A later fit is never used to choose an earlier label.
    raw = {h: features(t, paths[:, :h] if h else None) for h in (0, 5, 10)}
    risk = scale(t)
    filled = np.isfinite(net[:, 0])
    scores = {h: np.full(len(t), np.nan) for h in raw}
    horizon = np.full(len(t), 10)
    after5 = net[:, 1].copy()
    selected = net[:, 1].copy()
    registry = []
    models = {}
    for yr in range(1985, 2027):
        use = t.signal.dt.year.eq(yr).to_numpy()
        before, cut = training(t, cal, yr)
        if omit is not None:
            before &= t.signal.dt.year.ne(omit).to_numpy()
        assert before.any() and use.any() and t.mature[before].max() < cut < t.signal[use].min()
        assert not np.any(before & use) and t.loc[before, "book"].eq("rank").all()
        y = {0: selected, 5: after5 - net[:, 0], 10: net[:, 2] - net[:, 1]}
        model = {}
        for h, (x, eligible) in raw.items():
            sample = before & filled & eligible
            answer = y[h][sample] / risk[sample]
            assert np.isfinite(answer).all()
            m = fit(x[sample], answer, t.signal[sample], h)
            model[str(h)] = m
            activate = use & eligible
            scores[h][activate] = apply(m, x[activate]) * risk[activate]
            registry.append(
                dict(
                    year=yr,
                    review=h,
                    first_signal=t.signal[sample].min(),
                    latest_outcome=t.mature[sample].max(),
                    before=cut,
                    first_test=t.signal[use].min(),
                    rows=int(sample.sum()),
                    dates=t.signal[sample].nunique(),
                    training_pairs=int((sample & ~t.primary).sum()),
                    mean_label=y[h][sample].mean(),
                    default="default" in m,
                )
            )
        models[str(yr)] = model
        extend10 = scores[10][use] > 0
        extend5 = scores[5][use] > 0
        after5[use] = np.where(extend10, net[use, 2], net[use, 1])
        selected[use] = np.where(extend5, after5[use], net[use, 0])
        horizon[use] = np.where(extend5, np.where(extend10, 20, 10), 5)
    out = t[
        [
            "eid",
            "book",
            "primary",
            "signal",
            "quarter",
            "mature",
            "rank",
            "id_a",
            "id_b",
            "gap",
            "innovation",
        ]
    ].copy()
    out["eligible5"] = raw[5][1]
    out["eligible10"] = raw[10][1]
    for h in raw:
        out["score" + str(h)] = scores[h]
    out["deadline"] = horizon
    out["direct_approval"] = out.score0 > 0
    out["filled"] = filled
    out[["net5", "net10", "net20"]] = net
    out["net"] = selected
    out["extend5_net"] = after5
    if not delayed:
        return out, pd.DataFrame(registry), models
    # If entry is delayed, a first-day barrier before the fill cannot end the trade.
    delayed = {}
    for h in (5, 10):
        delayed[h] = np.full(len(t), np.nan)
        for yr, model in models.items():
            sel = t.signal.dt.year.eq(int(yr)).to_numpy()
            delayed[h][sel] = review(model[str(h)], t[sel], paths[sel, :h], entry=2)
        out["late_score" + str(h)] = delayed[h]
    out["late_deadline"] = np.where(delayed[5] > 0, np.where(delayed[10] > 0, 20, 10), 5)
    return out, pd.DataFrame(registry), models


def run():
    OUT.mkdir(exist_ok=True)
    t, paths, days = inputs()
    net = labels(t, paths, days)
    events, fits, models = annual(t, paths, days["rank"], net)
    events.to_csv(OUT / "forecasts.csv.gz", index=False, compression=GZIP)
    fits.to_csv(OUT / "windows.csv", index=False)
    (OUT / "models.json").write_text(json.dumps(models, sort_keys=True, allow_nan=False))
    print("Annual models", len(models), "training windows", len(fits), "signals", len(events))
    print("Fallbacks", fits.loc[fits.default, ["year", "review"]].values.tolist())


if __name__ == "__main__":
    run()
