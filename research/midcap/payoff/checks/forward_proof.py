from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from forward import example, simulate, record_one, read, export, date, confirm, summary
from policy import OUT


@pytest.mark.parametrize("case", ["rank", "cross", "quiet", "recent", "upper", "later"])
def test_no_future_information(case):
    data = example(case)
    full = simulate(data)
    early = simulate(data.prefix(19))
    assert full[:19] == early
    alternate = data.returns.copy()
    alternate[252 + 19 :] = 0.0
    assert simulate(replace(data, returns=alternate))[:19] == early
    assert full[-1]["positions"] == 0 and full[-1]["queued"] == 0


def test_no_unauthorized_changes(tmp_path):
    p = example("rank")
    first = record_one(p.prefix(1), date(p.dates[252]), tmp_path)
    with pytest.raises(ValueError):
        record_one(p.prefix(1), date(p.dates[252]), tmp_path)
    with pytest.raises(ValueError):
        record_one(p.prefix(3), date(p.dates[254]), tmp_path)
    with pytest.raises(ValueError):
        record_one(p.prefix(2), date(p.dates[252]), tmp_path)
    p2 = p.prefix(2)
    p2.returns[100, 6] = 0.012345
    with pytest.raises(ValueError):
        record_one(p2, date(p.dates[253]), tmp_path)
    second = record_one(p.prefix(2), date(p.dates[253]), tmp_path)
    assert second["summary"]["previous"] == first["sha256"]
    confirm(simulate(p.prefix(2)), tmp_path)
    file = next(tmp_path.glob("*.json"))
    file.write_text("{}")
    with pytest.raises(ValueError):
        confirm(simulate(p.prefix(2)), tmp_path)


def test_csv_round_trip(tmp_path):
    p = example("rank").prefix(2)
    folder = tmp_path / "in"
    export(p, folder)
    z = read(folder)
    assert simulate(z) == simulate(p)
    with pytest.raises(FileExistsError):
        export(p, folder)
    days = pd.read_csv(folder / "sessions.csv")
    days = days.iloc[1:].copy()
    days.to_csv(folder / "sessions.csv", index=False)
    with pytest.raises(ValueError):
        read(folder)


def test_duplicate_identity():
    p = example("upper")
    ids = p.names.copy()
    ids[0] = ids[1]
    with pytest.raises(ValueError):
        replace(p, names=ids)


def test_recent_approval_and_limit():
    r = simulate(example("recent"))
    s = summary(r)
    assert s["entries"] == s["exits"] == 1 and s["reviews"] == 2
    assert s["balance"] == pytest.approx(9984.33299512, abs=1e-6)
    assert [x["date"] for x in r if any(e["action"] == "entry_fill" for e in x["events"])] == [
        "2026-05-08"
    ]
    assert not any(x["eligible_close"] for x in r[-22:])


def test_uncertainty_and_influence():
    primary = pd.read_csv(OUT / "decisions.csv")
    assert len(primary) == 10
    bench = pd.read_csv(OUT / "short_summary.csv").set_index("group")
    v = pd.read_csv(OUT / "short_periods.csv")
    for row in v.itertuples():
        assert (1 + row.within) * (1 + row.without) - 1 == pytest.approx(
            bench.loc[row.group, row.case], abs=1e-10
        )
    old = pd.read_csv(OUT / "training_years.csv")
    assert old.groupby("group").omitted.nunique().eq(55).all()
    np.testing.assert_allclose(
        old.query("group=='combined'").base, bench.loc["combined", "standard"]
    )
