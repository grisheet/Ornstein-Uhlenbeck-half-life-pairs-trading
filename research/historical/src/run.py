"""Retrospective block validation. The repository engine and the target fit are unmodified."""
from dataclasses import replace
from unittest.mock import patch
from contextlib import nullcontext
import json,sys,time
import numpy as np
import pandas as pd
import backtest as bt
from pairs import PairSpec
from universe import ROOT
from selection import NTRAIN,prices,screening,windows
OUT=ROOT/'output'
CFG=bt.BacktestConfig()
weight=bt.position_weight
def unscaled(sigma,hl,beta,n,cfg):
    # Disable ONLY the half-life multiplier within position_weight.
    return weight(sigma,hl,beta,n,cfg.fixed_size())

def specs(frame):
    return [PairSpec(t.group,t.a,t.b,t.alpha,t.beta) for t in frame.itertuples()]

def audit(r,px,universe):
    # A second, direct calculation on each ledger item. Never use these diagnostics to trade.
    assert len(r.returns)>0 and r.returns.notna().all() and r.equity.min()>0
    assert abs(r.equity.iloc[-1]-1-r.pair_pnl.to_numpy().sum())<1e-9
    assert np.allclose(r.pair_pnl.sum(axis=1),r.equity.diff().fillna(r.equity.iloc[0]-1),atol=1e-10)
    if not len(r.trades):return
    assert abs(r.equity.iloc[-1]-1-r.trades.net_pnl.sum())<1e-9
    assert r.trades.gross_frac_of_equity.max()<=r.config.pair_gross_cap+1e-10
    assert (r.trades.duration_days<=r.trades.time_stop_days).all()
    lookup={p.name:p for p in universe}
    for t in r.trades.itertuples():
        assert px.index.get_loc(t.entry_date)==px.index.get_loc(t.signal_date)+1
        if t.exit_reason!='end_of_sample':
            assert px.index.get_loc(t.exit_date)==px.index.get_loc(t.exit_signal_date)+1
        else:assert t.exit_date==r.returns.index[-1]
        p=lookup[t.pair]
        change=px.loc[t.entry_date:t.exit_date,[p.a,p.b]].to_numpy()
        relative=change/change[0]
        dollars=(1 if t.direction=='long_spread' else -1)*np.array([1,-p.beta])*t.gross_notional/(1+abs(p.beta))
        gross=(relative[-1]-1)@dollars
        fee=(relative[-1]+1)@abs(dollars)*r.config.commission_bps*1e-4*r.config.cost_mult
        borrow=relative[:-1].sum(axis=0)@np.maximum(-dollars,0)*r.config.borrow_bps*1e-4*r.config.cost_mult/252
        assert abs(gross-t.gross_pnl)+abs(fee-t.commission)+abs(borrow-t.borrow)<1e-9

def diagnostics(t,signals,lookup):
    x=signals[t.pair].spread
    i=x.index.get_loc(t.signal_date)
    k=int(round(t.half_life_entry))
    gap=t.spread_signal-t.mu_entry
    # The signal-day price gap is the forecast origin, not the next-close fill.
    future=(x.iloc[i+1:i+k+1]-t.mu_entry)/gap
    until_exit=(x.loc[t.entry_date:t.exit_date]-t.mu_entry)/gap
    ratio=future.iloc[-1] if len(future)==k else np.nan
    return dict(group=lookup[t.pair].group,beta=lookup[t.pair].beta,horizon=k,remaining=ratio,
                ou_expected=np.exp(-k*t.theta_entry),hit_by_horizon=bool(future.min()<=.5) if len(future)==k else np.nan,
                hit_by_exit=bool(until_exit.min()<=.5),forecast_complete=len(future)==k)

def run_book(book,schedule):
    t0=time.perf_counter()
    df=prices(book)
    directory=OUT/(book+'_'+schedule)
    directory.mkdir(parents=True,exist_ok=True)
    daily,counts,ledgers,scans=[],[],[],[]
    for lo,hi in windows(df,book,schedule):
        train=df.iloc[lo-NTRAIN:lo]
        start,end=df.index[lo],df.index[hi-1]
        tab=screening(train,book)
        assert train.index[-1]<start
        if tab.empty:
            assert not daily, 'unexpected empty panel after first eligible window'
            continue
        meta=dict(train_start=train.index[0],train_end=train.index[-1],start=start,end=end)
        scans.append(tab.assign(**meta))
        picks=tab.loc[tab.selected]
        main=specs(picks)
        fallback=main if main else specs(tab[tab.hl_ok].head(3))
        strict=specs(tab[tab.bh])
        allspec=list({p.name:p for p in main+fallback+strict}.values())
        tickers=sorted({s for p in allspec for s in (p.a,p.b)})
        raw=df.iloc[lo-CFG.window:hi][tickers]
        missing=raw.isna().sum().sum()
        if missing:
            print('Missing active-window observation',book,start,raw.isna().sum()[raw.isna().sum()>0].to_dict())
            assert not raw.ffill(limit=1).isna().any().any()
        px=raw.ffill(limit=1)
        signals=bt.prepare_signals(px,allspec)
        lookup={p.name:p for p in allspec}
        index=df.index[lo:hi]
        panel=pd.DataFrame(index=index)
        panel['block']=start
        runs={
            'model':(main,CFG),'no_scale':(main,CFG),'fixed':(main,CFG.fixed_size()),
            'zero_cost':(main,replace(CFG,cost_mult=0.)),
            'double_cost':(main,replace(CFG,cost_mult=2.)),
            'bh':(strict,CFG),'positive_beta':([p for p in main if p.beta>0],CFG),
            'fallback':(fallback,CFG)}
        stored={}
        for label,(univ,cfg) in runs.items():
            if label=='fallback' and main or label=='positive_beta' and len(univ)==len(main):
                result=stored['model']
            else:
                with patch.object(bt,'position_weight',unscaled) if label=='no_scale' else nullcontext():
                    result=bt.run_backtest(px,univ,start,cfg,signals=signals)
            stored[label]=result
            assert result.returns.index.equals(index)
            if label in ('model','fixed','no_scale'):audit(result,px,univ)
            panel[label]=result.returns
            if label in ('model','no_scale','fixed'):panel[label+'_gross']=result.gross_exposure
            tr=result.trades
            counts.append(dict(**meta,variant=label,eligible=len(tab),passed=len(picks),surviving_bh=len(strict),selected=len(univ),
                selected_pairs=' '.join(p.name for p in univ),trades=len(tr),winners=int((tr.net_pnl>0).sum()) if len(tr) else 0,
                missing=int(missing),gross=result.gross_exposure.mean(),ret=result.equity.iloc[-1]-1,
                costs=float((tr.commission+tr.borrow).sum()) if len(tr) else 0.))
            if label in ('model','no_scale','fixed','bh') and len(tr):
                ledger=tr.copy()
                if label=='model':
                    ledger=pd.concat([ledger,pd.DataFrame([diagnostics(t,signals,lookup) for t in tr.itertuples()])],axis=1)
                ledgers.append(ledger.assign(variant=label,block=start))
        daily.append(panel)
        print(book,schedule,start.date(),end.date(),'candidates',len(tab),'selected',len(picks),'trades',len(stored['model'].trades),'time',round(time.perf_counter()-t0,2),flush=True)
    series=pd.concat(daily)
    assert series.index.is_unique and series.index.equals(df.loc[series.index[0]:series.index[-1]].index)
    assert not series.isna().any().any()
    series.to_csv(directory/'daily.csv.gz',index_label='date',compression={'method':'gzip','mtime':0})
    pd.concat(scans).to_csv(directory/'selection.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(counts).to_csv(directory/'windows.csv',index=False)
    pd.concat(ledgers,ignore_index=True).to_csv(directory/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    for book in sys.argv[1:] or ['original','etf','industry','stocks']:
        for schedule in ('frozen','annual'):run_book(book,schedule)
