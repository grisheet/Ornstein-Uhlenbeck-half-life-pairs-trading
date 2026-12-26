"""Local synthetic panels only. The observer must never change the scanner."""

from contextlib import closing
import json
import sqlite3
import numpy as np
import pandas as pd
import pytest
from monitor import append, report, readonly, forecast_today, REF, FROZEN
from journal import append as scan_close
from scanner import CLOCK, MODELS
from demo import partial, sample


@pytest.fixture
def books():
    with (
        closing(sqlite3.connect(":memory:")) as scanner,
        closing(sqlite3.connect(":memory:")) as observer,
    ):
        yield scanner, observer, sample()


def record(books, n, track=True):
    src, out, p = books
    t = partial(p, 252 + n)
    now = CLOCK.at[t.dates[-1], "close"]
    s = scan_close(src, t, [], "replay", now)
    if track:
        changed = src.total_changes
        result = append(src, out, t, "replay", now)
        assert changed == src.total_changes
        assert len(result["forecasts"]) == len(s["signals"])
        return result
    return s


def test_parameters_frozen():
    config = json.loads(FROZEN.read_text())
    table = pd.read_csv(REF / "scale.csv", float_precision="round_trip").set_index(
        "year"
    )
    for yr in ["2024", "2025"]:
        assert config[yr]["models"]["one"] == MODELS[yr]["full"]
        assert config[yr]["factor"] == table.loc[int(yr), "factor"]
        assert config[yr]["prior"] == table.loc[int(yr), "prior"]


def test_all_signals_and_no_early_outcome(books):
    _, out, p = books
    first = record(books, 1)
    signal = first["forecasts"][0]
    assert not signal["approved"] and signal["net"]["four"] > 0
    assert signal["fit"] == "2025"
    for n in range(2, 6):
        assert record(books, n)["outcomes"] == []
        report_now = report(out, "replay")["groups"][0]
        assert report_now["pending"] == 1 and report_now["movement_mse"]["zero"] is None
    actual = record(books, 6)["outcomes"][0]
    assert actual["change"] == pytest.approx(0.0344)
    final = report(out, "replay")
    assert final["observer_days"] == 6 and final["missing_observer_days"] == 0
    view = final["groups"][0]
    assert view["complete"] == 1 and view["approved"] == 0
    for kind, value in signal["movement"].items():
        assert view["movement_mse"][kind] == pytest.approx(
            (actual["change"] - value) ** 2
        )
    for kind, value in signal["net"].items():
        assert view["payoff_mse"][kind] == pytest.approx((actual["net"] - value) ** 2)


@pytest.mark.parametrize(("offset", "field"), [(253, "canceled"), (254, "gaps")])
def test_missing_paths_count_for_net_only(books, offset, field):
    _, out, p = books
    record(books, 1)
    p.prices[offset, 0] = np.nan
    row = record(books, 6)
    assert len(row["outcomes"]) == 1 and row["outcomes"][0]["change"] is None
    group = report(out, "replay")["groups"][0]
    assert group[field] == 1 and group["settled"] == 1 and group["complete"] == 0
    assert group["movement_mse"]["scaled"] is None and group["payoff_mse"]["one"] >= 0.0


def test_missing_decision_stays_missing(books):
    src, out, p = books
    first = record(books, 1, track=False)
    second = record(books, 2)
    assert second["forecasts"] == [] and second["missed_observer_signals"] == 1
    with pytest.raises(ValueError, match="backfill"):
        forecast_today(partial(p, 254), first["signals"])
    with pytest.raises(ValueError, match="latest"):
        append(src, out, partial(p, 253), "replay", pd.Timestamp.now(tz="UTC"))
    record(books, 6)
    r = report(out, "replay")
    assert r["missing_observer_days"] == 4 and r["groups"][0]["settled"] == 0


def test_changed_database_and_duplicate(books):
    src, out, p = books
    first = record(books, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        append(src, out, partial(p, 253), "replay", pd.Timestamp.now(tz="UTC"))
    record(books, 2, track=False)
    src.execute(
        "UPDATE snapshots SET record=record || ' ' WHERE day=?", (first["day"],)
    )
    with pytest.raises(ValueError, match="history changed"):
        append(src, out, partial(p, 254), "replay", pd.Timestamp.now(tz="UTC"))
    assert report(out, "replay")["observer_days"] == 1


def test_must_bind_to_latest_source_and_mode(books):
    src, out, p = books
    record(books, 1, track=False)
    t = partial(p, 253)
    now = CLOCK.at[t.dates[-1], "close"]
    with pytest.raises(ValueError, match="mode"):
        append(src, out, t, "paper", now)
    with pytest.raises(ValueError, match="latest completed"):
        append(src, out, t, "paper", now - pd.Timedelta(minutes=1))
    p.returns[0, 100] += 0.001
    with pytest.raises(ValueError, match="Different input"):
        append(src, out, t, "replay", now)


def test_skipped_observer_settlement_is_recovered(books):
    src, out, p = books
    record(books, 1)
    record(books, 6, track=False)
    # A scanner outcome cannot be credited before the observer has seen that panel.
    assert report(out, "replay")["groups"][0]["pending"] == 1
    current = append(src, out, p, "replay", CLOCK.at[p.dates[-1], "close"])
    assert len(current["outcomes"]) == 1
    assert report(out, "replay")["groups"][0]["pending"] == 0


def test_scanner_is_read_only(tmp_path):
    path = tmp_path / "scanner.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE note(k)")
    with (
        closing(readonly(path)) as db,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        db.execute("INSERT INTO note VALUES ('x')")
    with pytest.raises(ValueError, match="No existing"):
        readonly(tmp_path / "new.sqlite")
