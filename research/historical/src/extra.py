"""Sensitivity only. Alternate cycles reuse history. Never treat them as independent observations."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import backtest as bt
from universe import ROOT
from analysis import load_panel,BOOKS,metrics
from selection import NTRAIN,NTEST,prices,screening,windows
from run import CFG,OUT,specs,audit,unscaled
from unittest.mock import patch
def aligned(book):
    df=prices(book)
    # Move the refit grid back by approximately 1, 2, 3 or 4 years. Evaluate
    # overlapping histories as a sensitivity, with matching dates for all five shifts.
    earlier=0 if book!='original' else NTEST
    assert not earlier or df.index[len(df)-earlier]==pd.Timestamp('2022-03-01')
    output={}
    for shift in (0,240,481,721,962):
        if not shift:
            output[shift]=load_panel(book,'frozen')[0].model
            continue
        sub=df.iloc[:len(df)-shift]
        if earlier:sub=sub.iloc[:-earlier]
        pieces=[]
        for lo,hi in windows(sub,'offset','frozen'):
            train=sub.iloc[lo-NTRAIN:lo]
            tab=screening(train,book)
            if not len(tab):
                assert not pieces
                continue
            main=specs(tab[tab.selected])
            names=sorted({s for p in main for s in [p.a,p.b]})
            px=sub.iloc[lo-CFG.window:hi][names].ffill(limit=1)
            assert not px.isna().any().any()
            r=bt.run_backtest(px,main,sub.index[lo],CFG)
            pieces.append(r.returns)
        output[shift]=pd.concat(pieces)
    common=pd.concat(output,axis=1,join='inner')
    assert not common.isna().any().any()
    out=[]
    for k in output:
        out.append(dict(book=book,offset=k,start=common.index[0],end=common.index[-1],**metrics(common[k])))
    pd.DataFrame(out).to_csv(OUT/(book+'_offsets.csv'),index=False)
    print(book,common.index[0],common.index[-1],'common CAGRs',[round(r['cagr']*100,3) for r in out],flush=True)
def last_period():
    from pairs import select_pairs
    from universe import groups
    d=pd.read_csv(ROOT/'model/data/prices.csv',index_col=0,parse_dates=True)
    tab,main=select_pairs(d.iloc[:NTRAIN],groups('original'))
    history=load_panel('original','frozen')[0]
    out=[]
    for key,cfg in [('model',CFG),('no_scale',CFG),('fixed',CFG.fixed_size())]:
        if key=='no_scale':
            with patch.object(bt,'position_weight',unscaled):r=bt.run_backtest(d,main,d.index[NTRAIN],cfg)
        else:r=bt.run_backtest(d,main,d.index[NTRAIN],cfg)
        audit(r,d,main)
        for tag,ret in [('published',r.returns),('earlier_and_published',pd.concat([history[key],r.returns]))]:
            assert ret.index.is_unique
            out.append(dict(variant=key,sample=tag,start=ret.index[0],end=ret.index[-1],**metrics(ret)))
    pd.DataFrame(out).to_csv(OUT/'original_combined.csv',index=False)
def trim_and_time(book):
    # Descriptive disjoint calendar cross-checks, including dates before the original training data.
    p,t,w=load_panel(book,'frozen')
    t=t.query('variant=="model"')
    rows=[]
    for name,q in [('pre_2015',p.loc[:'2014-12-31']),('2015_on',p.loc['2015-01-01':]),('pre_2008',p.loc[:'2007-12-31']),
            ('2008_on',p.loc['2008-01-01':]),('recent',p.loc['2022-03-01':])]:
        if len(q)>252:
            n=t.entry_date.between(q.index[0],q.index[-1]).sum()
            rows.append(dict(book=book,sample=name,start=q.index[0],end=q.index[-1],trades=n,**metrics(q.model)))
    pd.DataFrame(rows).to_csv(OUT/(book+'_subperiods.csv'),index=False)
if __name__=='__main__':
    last_period()
    for book in sys.argv[1:] or BOOKS:
        trim_and_time(book)
        aligned(book)
