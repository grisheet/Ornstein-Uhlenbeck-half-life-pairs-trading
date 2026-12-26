"""Exploratory friction sensitivity for the locked revision. Hold borrow at 50 bp per year."""
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from revision import RESULT,CFG,bt,PairSpec,prices,boundaries
from evaluate import savedchoice
from analysis import metrics
import sys
def costs(book):
    assert savedchoice()=='neutral'
    out=RESULT/(book+'_final')
    px=prices(book)
    ledger=pd.read_csv(out/'selection.csv',parse_dates=['start'],float_precision='round_trip')
    frozen=pd.read_csv(out/'daily.csv.gz',index_col=0,parse_dates=True)
    blocks=[]
    for i,j in boundaries(px,'final'):
        group=ledger[(ledger.rule=='neutral') & (ledger.start==px.index[i])]
        specs=[PairSpec(row.sector,*row.pair.split('/'),row.alpha,row.beta) for row in group.itertuples()]
        cols=sorted({t for p in specs for t in [p.a,p.b]})
        z=px.iloc[i-252:j][cols].ffill(limit=1)
        assert not z.isna().any().any()
        blocks.append((z,specs,px.index[i],bt.prepare_signals(z,specs)))
    cache={}
    def run(fee):
        if fee in cache:return cache[fee]
        days=[]
        n=0
        for z,specs,start,signals in blocks:
            cfg=replace(CFG,commission_bps=float(fee))
            r=bt.run_backtest(z,specs,start,cfg,signals)
            days.append(r.returns)
            n+=len(r.trades)
        series=pd.concat(days)
        if fee==5.0:
            np.testing.assert_allclose(series,frozen.neutral,rtol=1e-7,atol=1e-10)
        cache[fee]=dict(panel=book,fee_bps=fee,borrow_bps=50,trades=n,**metrics(series))
        return cache[fee]
    levels=[0.,1.,2.,3.,4.,5.,10.]
    values=[run(fee) for fee in levels]
    def total(f):return run(f)['total_return']
    be=float(brentq(total,0,10,xtol=.00001)) if total(0)*total(10)<=0 else np.nan
    tab=pd.DataFrame(values).assign(break_even_bps=be)
    print(tab[['panel','trades','fee_bps','total_return','cagr','break_even_bps']].to_string(index=False),flush=True)
    tab.to_csv(RESULT/(book+'_execution.csv'),index=False)
if __name__=='__main__':
    for b in sys.argv[1:] or ['original','stocks','midcaps']:costs(b)
