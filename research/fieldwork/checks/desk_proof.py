"""Exercise the isolated research ledger and failures. Temporary paths and synthetic panels only."""

import json
from contextlib import closing
import sqlite3
from hashlib import sha256
import pandas as pd
import numpy as np
import pytest
import desk
import review
import ledger
import watch
from scanner import CLOCK
from demo import sample, partial, observation


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as connection:
        yield connection


def stage(db, p, n, tape=None, **kwargs):
    return ledger.append(
        db,
        partial(p, n),
        [] if tape is None else tape,
        "replay",
        {"source": "synthetic"},
        **kwargs,
    )


def fill(db, alter=None):
    p = sample()
    for n in range(253, 259):
        tape = [observation(p, n - 1)] if n > 253 else []
        if tape and alter:
            alter(n, tape)
        record = stage(db, p, n, tape)
    return record


def test_full_demo_has_paired_quotes_and_no_live_state():
    v = desk.exercise()
    assert not v["capital_authorized"] and v["decision"] == "hold"
    assert v["standard"]["positive"] == 0 and v["standard"]["signals"] == 1
    assert v["standard"]["quote_status"] == {"priced": 1}
    assert v["scheduled"] == 251 and not desk.incident(v)


def test_atomic_failure_and_retry(db, monkeypatch):
    p = sample()
    first = stage(db, p, 253)

    def fail(*_):
        raise ValueError("Interrupted after scanner")

    with monkeypatch.context() as m:
        m.setattr(ledger, "shadow", fail)
        with pytest.raises(ValueError, match="Interrupted"):
            stage(db, p, 254)
    assert db.execute("SELECT count(*) FROM closes").fetchone() == (1,)
    assert ledger.history(db, "replay", ledger.version())[0] == first["receipt"]
    stage(db, p, 254, [observation(p, 253)])
    assert review.report(db, "replay")["sessions"] == 2


def test_out_of_order_wrong_mode_and_anchor(db):
    p = sample()
    stage(db, p, 253)
    with pytest.raises(ValueError, match="Duplicate"):
        stage(db, p, 253)
    with pytest.raises(ValueError, match="mode"):
        review.report(db, "paper")
    with pytest.raises(ValueError, match="release"):
        ledger.history(db, "replay", "older")
    with pytest.raises(ValueError, match="receipt"):
        review.report(db, "replay", "other")
    p.returns[100, 5] = 0.12
    with pytest.raises(ValueError, match="changed"):
        stage(db, p, 254)


def test_receipt_detects_edit_and_truncation(db):
    p = sample()
    first = stage(db, p, 253)
    second = stage(db, p, 254)
    assert review.report(db, "replay", first["receipt"])["receipt"] == second["receipt"]
    db.execute("DELETE FROM closes WHERE day=?", (second["day"],))
    with pytest.raises(ValueError, match="receipt"):
        review.report(db, "replay", second["receipt"])
    db.execute("UPDATE closes SET packet=packet||' '")
    with pytest.raises(ValueError, match="Receipt"):
        review.report(db, "replay")


def test_late_start_cannot_backfill(db):
    stage(db, sample(), 254)
    v = review.report(db, "replay")
    assert v["missed_signals"] == 1 and v["standard"]["signals"] == 0
    assert v["missing_closed_sessions"] == ["2027-01-04"] and desk.incident(v)


def test_missing_price_path_pending_and_stop(db, tmp_path):
    p = sample()
    stage(db, p, 253)
    stop = tmp_path / "STOP"
    stop.touch()
    with pytest.raises(ValueError, match="stop"):
        stage(db, p, 254, stop=stop)
    view = review.report(db, "replay", stopped=True)
    assert {"manual_stop", "pending_outcomes"}.issubset(view["blockers"])
    assert desk.incident(view)


@pytest.mark.parametrize(
    "name",
    [
        "missing_carry",
        "thin_exit",
        "loan_interrupted",
        "missing_loan",
        "loan_denied",
        "insufficient_loan",
    ],
)
def test_unavailable_prices_or_borrow_cannot_pass(db, name):
    def damage(n, tape):
        q = tape[0]
        if n == 255 and name == "missing_carry":
            tape.clear()
        if n == 258 and name == "thin_exit":
            q["short_ask_size"] = 0
        if n == 255 and name == "loan_interrupted":
            q["loan"]["status"] = "denied"
        if n == 254:
            if name == "missing_loan":
                q["loan"] = None
            if name == "loan_denied":
                q["loan"]["status"] = "denied"
            if name == "insufficient_loan":
                q["loan"]["shares"] = 0

    fill(db, damage)
    v = review.report(db, "replay")
    assert v["standard"]["quote_status"] == {name: 1}
    assert v["standard"]["mean_lot"] is None
    assert "unpriced_primary_lots" in v["blockers"] and desk.incident(v)


def test_loan_total_and_independent_cash(db):
    fill(db)
    _, rows = ledger.history(db, "replay", ledger.version())
    scans = [json.loads(r["scanner"][-1]) for r in rows]
    book = {(v["day"], q["long"], q["short"]): q for v in scans for q in v["tape"]}
    event = scans[0]["signals"][0]
    result = scans[-1]["settled"][0]
    q = result["quote_test"]
    carry = sum(
        16 * 0.07 * sample().prices[i, 400] * days / 360
        for i, days in zip(range(253, 257), [1, 1, 1, 3], strict=True)
    )
    assert q["borrow"] == pytest.approx(carry)
    stressed = review.quote_cash(event, result, book)
    assert stressed < q["net_fraction"]
    q["borrow"] += 1
    with pytest.raises(ValueError, match="borrow"):
        review.quote_cash(event, result, book)


def test_duplicate_quote_rolls_back(db):
    p = sample()
    stage(db, p, 253)
    with pytest.raises(ValueError, match="Duplicate"):
        stage(db, p, 254, [observation(p, 253)] * 2)
    assert review.report(db, "replay")["sessions"] == 1


def test_good_results_can_only_reach_review():
    a = dict(
        signals=30,
        movements=30,
        pending=0,
        priced_positive=30,
        quote_status={"priced": 30},
        improvement={k: 1.0 for k in ["net_four", "scaled", "prior", "zero"]},
        stressed_mean_lot=0.001,
    )
    b = dict(pending=0)
    assert not review.reasons("paper", False, 0, 0, a, b)
    assert review.reasons("replay", False, 0, 0, a, b) == ["replay_only"]
    assert "fewer_than_30_lots" in review.reasons(
        "paper", False, 0, 0, dict(a, priced_positive=29), b
    )
    assert "no_gain_vs_zero" in review.reasons(
        "paper", False, 0, 0, dict(a, improvement={"zero": 0}), b
    )


def write_feed(folder, ranked=False):
    folder.mkdir(parents=True)
    p = partial(sample(), 253)
    day = p.dates[-1]
    close = CLOCK.at[day, "close"]
    if ranked:
        # Test only. The worker reads this from pytest's temporary directory under a fake clock.
        names = np.array([f"TEST{i:04d}" for i in range(2500)])
        pd.DataFrame(
            dict(
                date=str(p.dates[251].date()),
                id=names,
                market_cap=np.arange(2500, 0, -1),
            )
        ).to_csv(folder / "stocks.csv", index=False)
        pd.DataFrame(
            dict(
                date=np.repeat(p.dates.strftime("%Y-%m-%d"), 800),
                id=np.tile(names[-800:], 253),
                price=p.prices.ravel(),
                total_return=p.returns.ravel(),
            )
        ).to_csv(folder / "bars.csv", index=False)
    else:
        p.save(folder / "panel.npz")
    (folder / "tape.json").write_text("[]")
    meta = dict(
        session=str(day.date()),
        source="isolated test fixture" if ranked else "synthetic",
        as_of=close.isoformat(),
        hashes={
            file.name: sha256(file.read_bytes()).hexdigest()
            for file in folder.iterdir()
        },
    )
    (folder / "manifest.json").write_text(json.dumps(meta))
    return close


def test_drop_file_and_manifest(tmp_path, monkeypatch):
    folder = tmp_path / "inbox"
    home = tmp_path / "journal"
    now = write_feed(folder)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: now))
    result = desk.process("ingest", "replay", folder, None, home)
    assert result["signals"] == 1
    assert (
        desk.process("status", "replay", None, result["receipt"], home)["sessions"] == 1
    )
    with pytest.raises(ValueError, match="synthetic"):
        desk.load(folder, "paper", now)
    with pytest.raises(ValueError, match="before close"):
        desk.load(folder, "replay", now - pd.Timedelta(minutes=1))
    (folder / "tape.json").write_text("[ ]")
    with pytest.raises(ValueError, match="Digest"):
        desk.load(folder, "replay", now)
    with pytest.raises(ValueError, match="Duplicate JSON"):
        desk.parse('{"a":1,"a":2}')


def test_scheduler_with_isolated_clock(tmp_path, monkeypatch):
    inbox = tmp_path / "drop"
    home = tmp_path / "local"
    vault = tmp_path / "receipts"
    vault.mkdir()
    now = write_feed(inbox / "2027-01-04", True) + pd.Timedelta(minutes=5)
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: now))
    view = watch.collect(inbox, vault, home)
    assert view["sessions"] == 1 and view["next_observations"][0]["day"] == "2027-01-05"
    assert view["decision"] == "hold" and not view["capital_authorized"]
    assert watch.collect(inbox, vault, home) == view
    receipt = vault / "close-2027-01-04.json"
    data = receipt.read_text()
    receipt.unlink()
    assert watch.collect(inbox, vault, home) == view and receipt.read_text() == data
    for key, reason in [
        ("manifest", "manifest mismatch"),
        ("version", "Unexpected receipt"),
    ]:
        receipt.write_text(json.dumps({**json.loads(data), key: "changed"}))
        with pytest.raises(ValueError, match=reason):
            watch.collect(inbox, vault, home)
    receipt.write_text(data.replace(view["receipt"], "corrupted"))
    with pytest.raises(ValueError, match="disagree"):
        watch.collect(inbox, vault, home)
    (home / "STOP").touch()
    with pytest.raises(ValueError, match="stop"):
        watch.collect(inbox, vault, home)


def test_receipt_mismatch_and_recovery():
    assert watch.check_chain({}, []) == ledger.GENESIS
    assert watch.check_chain({}, [("day", "a")]) == "a"
    with pytest.raises(ValueError, match="disagree"):
        watch.check_chain({"day": "a"}, [])
    with pytest.raises(ValueError, match="unconfirmed"):
        watch.check_chain({}, [("day", "a"), ("later", "b")])


def test_latest_closed_session_and_deadline():
    with pytest.raises(ValueError, match="No 2027"):
        desk.latest(pd.Timestamp("2026-12-31T23:00Z"))
    assert desk.latest(pd.Timestamp("2027-01-09T19:00Z")) == "2027-01-08"
    with pytest.raises(ValueError, match="next open"):
        desk.latest(pd.Timestamp("2027-01-11T14:30Z"))


def test_release_stops_on_first_day_parameter_drift(monkeypatch):
    original = ledger.digest

    def changed(p):
        return "changed" if p.name == "early_models.json" else original(p)

    monkeypatch.setattr(ledger, "digest", changed)
    with pytest.raises(ValueError, match="Frozen runtime"):
        ledger.version()
