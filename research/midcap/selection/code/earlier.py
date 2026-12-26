"""Retrieve the previous frozen 2017–22 ledger, requiring the original aggregate match."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "validation"
sys.path[0:0] = [str(ROOT / "src"), str(ROOT / "model")]
import numpy as np  # noqa: E402
from revision import CFG, audit, bt, prices, ranked  # noqa: E402
from selection import NTEST, NTRAIN  # noqa: E402


def run():
    df = prices("midcaps")
    hi = len(df) - NTEST
    lo = hi - NTEST
    train = df.iloc[lo - NTRAIN : lo]
    ps = ranked(train, "midcaps", ["old_annual"])["old_annual"]
    px = df.iloc[lo - 252 : hi][sorted({s for pair in ps for s in (pair.a, pair.b)})]
    assert not px.isna().any().any()
    res = bt.run_backtest(px, ps, df.index[lo], CFG, bt.prepare_signals(px, ps))
    audit(res, px, ps)
    t = res.trades.copy()
    assert len(t) == 201 and len(ps) == 53
    assert np.isclose(t.net_pnl.sum(), 0.014589350147180324, rtol=0, atol=1e-10)
    t["beta"] = t.pair.map({p.name: p.beta for p in ps})
    t["block"] = df.index[lo]
    t.to_csv(Path(__file__).resolve().parents[1] / "work/earlier.csv", index=False)
    print(res.returns.index[0], res.returns.index[-1], len(ps), len(t), t.net_pnl.sum())


if __name__ == "__main__":
    run()
