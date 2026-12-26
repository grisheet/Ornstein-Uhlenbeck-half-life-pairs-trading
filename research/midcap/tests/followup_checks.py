"""Validate the analysis addendum and two-step offline paper evaluation."""

import json

import numpy as np
import pandas as pd
import pytest

from panels import IN
from paper import example, score
from settle import evaluate
from signals import CACHE, OUT, events


@pytest.fixture
def example_pair():
    saved = json.loads((OUT / "paper_demo.json").read_text())
    bars = pd.read_csv(IN / "extension.csv")
    return saved, bars[bars.symbol.isin(["MTG", "ESNT"])].copy()


def test_outcome_agrees_with_supplement(example_pair):
    snap, bars = example_pair
    expected = pd.read_csv(OUT / "extension.csv").query("id_a=='ESNT'").iloc[0]
    study = evaluate(snap, bars)
    assert study["retrospective_demo"] and not study["orders_enabled"]
    trial = study["observations"][0]
    assert trial["standard"]["exit"] == expected.hypothetical_exit
    assert trial["standard"]["entry"] == expected.first_fill
    assert trial["standard"]["reason"] == expected.reason
    assert trial["complete"] and trial["hit20"] == 0 and trial["short"] == "ESNT"
    assert trial["standard"]["net_per_gross"] == pytest.approx(expected.net, abs=1e-12)
    assert trial["double"]["net_per_gross"] < trial["standard"]["net_per_gross"]


def test_outcome_requires_each_dated_record(example_pair):
    snap, bars = example_pair
    with pytest.raises(ValueError, match="Missing rows"):
        evaluate(snap, bars.iloc[:-1])
    with pytest.raises(ValueError, match="Duplicated"):
        evaluate(snap, pd.concat([bars, bars.tail(1)]))


def test_explicit_missing_price_is_retained(example_pair):
    snap, bars = example_pair
    bars.loc[bars.date == "2026-11-23", "last"] = np.nan
    trial = evaluate(snap, bars)["observations"][0]
    assert not trial["complete"] and trial["error20"] is None
    assert trial["standard"]["net_per_gross"] is None and trial["standard"]["reason"] == "no_fill"


def test_declined_trade_still_scored(example_pair):
    snap, bars = example_pair
    snap["forecasts"][0]["passes_filter"] = False
    trial = evaluate(snap, bars)["observations"][0]
    assert not trial["passes_filter"] and trial["hit5"] == 0 and trial["error5"] > 0
    snap["forecasts"] = []
    assert evaluate(snap, bars)["observations"] == []


def test_missing_quote_disables_new_signal():
    with np.load(CACHE / "recent-202610.npz") as q:
        names = q["names"]
        ds = pd.DatetimeIndex(q["dates"])
        price = q["prices"]
        ret = q["returns"]

    def count():
        rows = events(ds, names, ret, price, "paper", cutoff="2026-11-20")[0]
        return sum(
            1
            for row in rows
            if row["signal"] == pd.Timestamp("2026-11-20") and row["id_a"] == "ESNT"
        )

    assert count() == 1
    price[252, list(names).index("ESNT")] = np.nan
    assert count() == 0


def test_example_files_recreate_frozen_input(tmp_path, example_pair):
    root = tmp_path / "replay"
    example(root)
    snap, _ = example_pair

    def prices(name):
        return pd.read_csv(
            root / (name + ".csv"), index_col=0, parse_dates=True, float_precision="round_trip"
        )

    names = pd.read_csv(root / "members.csv")
    cal = pd.read_csv(root / "sessions.csv", parse_dates=["date"]).date
    record = score(
        prices("adjusted"),
        prices("last"),
        names.symbol.tolist(),
        cal,
        snap["as_of"],
        cal.iloc[0],
        names.known_date[0],
    )
    assert record["input_hash"] == snap["input_hash"]
    assert record["forecasts"][0]["p10"] == pytest.approx(snap["forecasts"][0]["p10"], abs=1e-10)
    assert record["next_sessions"] == snap["next_sessions"]
    subset = pd.read_csv(root / "outcomes.csv")
    expected = evaluate(snap, pd.read_csv(IN / "extension.csv"))
    assert evaluate(snap, subset) == expected


def test_trade_estimates_are_per_gross():
    orders = pd.read_csv(OUT / "candidate_trades.csv")
    estimates = pd.read_csv(OUT / "trade_estimates.csv")
    for sample, z in orders.groupby("sample"):
        a = estimates[(estimates["sample"] == sample) & (estimates.group == "accepted")].iloc[0]
        assert a.n == len(z)
        assert a.observed == pytest.approx((z.net_dollars / z.notional).mean(), abs=1e-11)
        assert a.observed == pytest.approx(a.gross - a.fees - a.borrow, abs=1e-11)
        assert a.predicted == pytest.approx(z.est_net.mean(), abs=1e-11)
