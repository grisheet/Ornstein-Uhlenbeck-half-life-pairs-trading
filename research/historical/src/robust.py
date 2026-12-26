"""Additional stock panel checks. These are descriptive and do not replace the original design."""
from dataclasses import replace
import sys
import pandas as pd
import numpy as np
from selection import NTRAIN,prices,screening,windows
from run import OUT,CFG,bt,specs,audit
from analysis import metrics,load_panel
from universe import ROOT
def execute():
    book='stocks'
    df=prices(book)
    scan=pd.read_csv(OUT/'stocks_frozen'/'selection.csv.gz',float_precision='round_trip',parse_dates=['start'])
    ledgers={k:[] for k in ['as_replayed','no_large_training_day','triple_cost','four_times_cost','drop_top_pair','omit_overlap','omit_original_tickers']}
    old=set(pd.read_csv(ROOT/'model/data/prices.csv',nrows=1).columns)
    old.discard('Date')
    p,t,w=load_panel('stocks','frozen')
    t=t[t.variant=='model']
    highest=t.groupby('pair').net_pnl.sum().idxmax()
    intervals=[]
    for lo,hi in windows(df,book,'frozen'):
        start=df.index[lo]
        tab=scan[(scan.start==start)&scan.selected]
        if not len(scan[scan.start==start]):continue
        ps=specs(tab)
        tickers=sorted({n for spec in ps for n in (spec.a,spec.b)})
        raw=df.iloc[lo-NTRAIN:hi][tickers]
        training_move=raw.iloc[:NTRAIN].pct_change(fill_method=None).abs().max()
        px=raw.iloc[NTRAIN-CFG.window:]
        sig=bt.prepare_signals(px,ps)
        assigned=set()
        for k in ledgers:
            cfg=CFG
            universe=ps
            if k=='no_large_training_day':universe=[q for q in ps if max(training_move[q.a],training_move[q.b])<.40]
            elif k=='triple_cost':cfg=replace(CFG,cost_mult=3)
            elif k=='four_times_cost':cfg=replace(CFG,cost_mult=4)
            elif k=='drop_top_pair':universe=[q for q in ps if q.name!=highest]
            elif k=='omit_overlap':
                universe=[]
                for q in ps:
                    if q.a in assigned or q.b in assigned:continue
                    assigned.update([q.a,q.b])
                    universe.append(q)
            elif k=='omit_original_tickers':universe=[q for q in ps if q.a not in old and q.b not in old]
            rr=bt.run_backtest(px,universe,start,cfg,sig)
            ledgers[k].append(rr.returns)
            intervals.append(dict(name=k,start=start,end=df.index[hi-1],selected=len(universe),trades=len(rr.trades),total_return=rr.equity.iloc[-1]-1))
    details=pd.DataFrame(intervals)
    daily=pd.DataFrame({k:pd.concat(vs) for k,vs in ledgers.items()})
    np.testing.assert_allclose(daily.as_replayed,p.model,atol=1e-11)
    table=pd.DataFrame([dict(variant=k,trades=details.loc[details.name==k,'trades'].sum(),**metrics(daily[k])) for k in ledgers])
    table.to_csv(OUT/'stock_checks.csv',index=False)
    details.to_csv(OUT/'stock_check_windows.csv',index=False)
    print('Top pair by sum of within-cycle P&L',highest)
    print(table[['variant','trades','cagr','total_return','max_drawdown']].to_string(index=False))
if __name__=='__main__':execute()
