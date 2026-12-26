"""Regression tests for the exploratory extension."""
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import backtest as bt
import gated_engine
from pairs import PairSpec
from revision import prices,boundaries,ranked,RESULT,ROOT
from universe import names,manifest
from midcap import list_mid
def test_split_integrity():
    p=prices('original')
    seen=set()
    for part in ['development','check','final']:
        for i,j in boundaries(p,part):
            assert seen.isdisjoint(p.index[i:j])
            seen.update(p.index[i:j])
    assert seen==set(p.loc['1992-03-01':].index)
def test_no_shared_symbols_with_midcap():
    assert set(list_mid().Symbol).isdisjoint(set(names('original'))|set(manifest().index)|set(names('etf')))
def test_training_without_future():
    df=prices('original')
    lo,hi=next(boundaries(df,'final'))
    choices=ranked(df.iloc[lo-1802:lo],'original',['neutral'])['neutral']
    assert choices and all(s.beta==1 for s in choices)
    symbols=[s for q in choices for s in (q.a,q.b)]
    assert len(symbols)==len(set(symbols))
    df.iloc[lo:,:]=1.
    assert choices==ranked(df.iloc[lo-1802:lo],'original',['neutral'])['neutral']
def test_gated_version_same_if_all_allowed():
    p=pd.read_csv(ROOT/'model/data/prices.csv',parse_dates=True,index_col=0)
    tab=pd.read_csv(ROOT/'model/csv/pair_selection.csv')
    pairs=[PairSpec(r.group,r.A,r.B,r.alpha,r.beta) for r in tab[tab.selected].itertuples()]
    start=pd.Timestamp('2022-03-01')
    original=bt.run_backtest(p,pairs,start)
    for allow in [True,False]:
        gate={q.name:np.full(len(original.returns),allow) for q in pairs}
        r=gated_engine.run_backtest(p,pairs,start,gate=gate)
        if allow:
            pd.testing.assert_frame_equal(r.trades,original.trades)
            pd.testing.assert_series_equal(r.equity,original.equity)
        else:assert not len(r.trades) and r.equity.eq(1).all()
def test_winner_recalculated_from_development():
    from evaluate import savedchoice
    dev=pd.read_csv(RESULT/'development.csv')
    assert pd.to_datetime(dev.end).max()<pd.Timestamp('2015-03-01')
    double=dev[dev.rule.str.endswith('_double')]
    counts=double.pivot(index='rule',columns='panel',values='trades')
    ok=counts[(counts.original>=40)&(counts.stocks>=150)]
    pick=double[double.rule.isin(ok.index)].groupby('rule').sharpe.mean().idxmax()
    assert pick==savedchoice()+'_double'
