"""Regression and temporal integrity checks for the supplement."""
import numpy as np
import pandas as pd
from unittest.mock import patch
from universe import groups
from run import CFG,unscaled,audit,specs
import backtest as bt
from selection import prices,windows,screening,NTRAIN,NTEST,fast_pair
from analysis import grouped_paths,load_panel
from statsmodels.tsa.stattools import coint

def test_bootstrap_against_literal_index_sample():
    z=np.arange(106).reshape(-1,2)/100
    for length in (1,10,53):
        n,k=divmod(len(z),length)
        ids=np.random.default_rng(100).integers(len(z),size=(30,n+1))
        raw=(ids[:,:,None]+np.arange(length))%len(z)
        reference=z[raw.reshape(30,-1)[:,:len(z)]].sum(axis=1)
        np.testing.assert_allclose(grouped_paths(z,length,np.random.default_rng(100),30),reference,atol=1e-11)

def test_same_entry_rules_after_ablation():
    assert unscaled(.02,42,1.,3,CFG)==bt.position_weight(.02,42,1.,3,CFG.fixed_size())
    assert bt.position_weight(.02,42,1.,3,CFG)<unscaled(.02,42,1.,3,CFG)
    assert bt.position_weight(.02,11,1.,3,CFG)==unscaled(.02,11,1.,3,CFG)
    assert bt.time_stop_days(42,CFG)==126 and bt.stop_z_level(42,CFG)==4
    assert bt.time_stop_days(42,CFG.fixed_size())==60

def test_distinct_extensions():
    allpairs=[frozenset([a,b]) for label in ['original','etf','stocks','industry'] for _,a,b in groups(label)]
    assert len(allpairs)==len(set(allpairs))
def test_schedules_only_move_forward():
    for book in ['original','etf','industry','stocks']:
        df=prices(book)
        for mode in ['frozen','annual']:
            indices=list(windows(df,book,mode))
            for n,(lo,hi) in enumerate(indices):
                assert lo>=NTRAIN and lo<hi and (n==0 or lo==indices[n-1][1])
                if mode=='frozen':assert hi-lo==NTEST
                if book=='original': assert df.index[hi-1]<pd.Timestamp('2022-03-01')

def test_future_replacement_cannot_change_earlier_ledger():
    df=prices('original')
    lo,hi=next(windows(df,'original','frozen'))
    changed=df.copy()
    rng=np.random.default_rng(743)
    cut=lo+930
    changed.iloc[cut:]*=np.exp(rng.normal(0,.15,size=changed.iloc[cut:].shape))
    def execute(pr):
        screen=screening(pr.iloc[lo-NTRAIN:lo],'original')
        ps=specs(screen[screen.selected])
        r=bt.run_backtest(pr.iloc[lo-NTRAIN:hi],ps,pr.index[lo],CFG)
        return screen,r.equity.iloc[:cut-lo],r.trades[r.trades.exit_date<pr.index[cut]]
    before,after=execute(df),execute(changed)
    assert len(before[2])>0
    for i in (0,2):pd.testing.assert_frame_equal(before[i],after[i])
    pd.testing.assert_series_equal(before[1],after[1])
def test_cash_when_none():
    df=prices('original').iloc[:NTRAIN+NTEST]
    res=bt.run_backtest(df,[],df.index[NTRAIN],CFG)
    assert len(res.trades)==0 and (res.returns==0).all() and (res.equity==1).all()
def test_adf_against_reference():
    rng=np.random.default_rng(42)
    for rho in [.6,.97,.985,1]:
        x=np.cumsum(rng.normal(0,.015,NTRAIN))
        err=rng.normal(0,.01,NTRAIN)
        for j in range(1,NTRAIN):err[j]+=rho*err[j-1]
        y=.5*x+err
        result=fast_pair(y,x)
        reference=coint(y,x,trend='c',autolag='aic')
        np.testing.assert_allclose([result[4],result[3]],reference[:2],atol=1e-8)
