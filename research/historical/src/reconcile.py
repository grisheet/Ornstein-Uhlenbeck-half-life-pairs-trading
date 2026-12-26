"""Check saved tables against performance, source dates and the locked choice."""
import pandas as pd
import numpy as np
from evaluate import savedchoice
from analysis import BOOKS,OUT,metrics,load_panel
from revision import RESULT,ROOT
from pathlib import Path
import hashlib
def check():
    for manifest in ['design.sha256','improvement/plan.sha256','improvement/choice.sha256']:
        for line in (ROOT/manifest).read_text().splitlines():
            h,path=line.split(None,1)
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
    winner=savedchoice()
    perf=pd.read_csv(OUT/'performance.csv')
    for b in BOOKS:
        for sched in ['frozen','annual']:
            p,t,w=load_panel(b,sched)
            for r in perf[(perf.book==b)&(perf.schedule==sched)].itertuples():
                assert abs(r.total_return-(np.prod(1+p[r.variant])-1))<1e-9
                assert np.isclose(metrics(p[r.variant])['cagr'],r.cagr,atol=1e-10)
                assert r.trades==w[w.variant==r.variant].trades.sum()
            assert len(t[t.variant=='model'])==w[w.variant=='model'].trades.sum()
    alltr=pd.read_csv(OUT/'all_baseline_trades.csv')
    assert alltr.panel.value_counts().to_dict()==dict(original=52,stocks=1191,etf=266,industry=192,published=4)
    totals=pd.read_csv(OUT/'reference_check.csv')
    assert totals.n.sum()==5293 and totals.mismatches.sum()==0
    rev=pd.read_csv(RESULT/'revised_trades.csv')
    for name in ['original','stocks','midcaps']:
        e=pd.read_csv(RESULT/(name+'_evaluation.csv'))
        c=pd.read_csv(RESULT/(name+'_execution.csv'))
        np.testing.assert_allclose(c[c.fee_bps==5].total_return,e[(e.period=='final')&(e.rule==winner)].total_return,atol=1e-10)
        for part in ['check','final']:
            sub=RESULT/(name+'_'+part)
            d=pd.read_csv(sub/'daily.csv.gz')
            sel=pd.read_csv(sub/'selection.csv')
            assert (sel.formed<sel.start).all()
            for _,g in sel[sel.rule==winner].groupby('start'):
                assert g.beta.eq(1.).all()
                legs=[sym for pair in g.pair for sym in pair.split('/')]
                assert len(set(legs))==len(legs)
            for r in e[(e.period==part)&(e.rule!='frozen_control')].itertuples():
                assert abs((1+d[r.rule]).prod()-1-r.total_return)<1e-9
                if r.rule==winner:
                    assert len(rev[(rev.panel==name)&(rev['sample']==part)])==r.trades
    last=pd.read_csv(RESULT/'final_comparison.csv').set_index('panel')
    days=pd.read_csv(RESULT/'final_daily.csv',parse_dates=['date'])
    bil=pd.read_csv(ROOT/'inputs/BIL.csv',index_col=0,parse_dates=True).BIL
    spy=pd.read_csv(ROOT/'model/data/prices.csv',index_col=0,parse_dates=True).SPY.loc[bil.index]
    for book in last.index:
        match=last.loc[book]
        block=days.loc[days.panel==book].set_index('date')
        assert block.index.equals(bil.index) and len(block)==1202
        for field,index in [('original','original_return'),('revision','revised_return'),('revision_double','revised_double_cost_return'),
                            ('no_scale','no_scale_return'),('BIL_net','bill_fund_net_return'),('SPY_net','SPY_net_return')]:
            assert abs((1+block[field]).prod()-1-match[index])<1e-10
        assert match.no_scale_trades==match.no_scale_matches==match.original_trades
        for asset,col in [(bil,'bill_fund_net_return'),(spy,'SPY_net_return')]:
            assert abs((asset.iloc[-1]/asset.iloc[0])*(1-.0005)/(1+.0005)-1-match[col])<1e-10
        er=pd.read_csv(RESULT/(book+'_evaluation.csv'))
        er=er[er.period=='final'].set_index('rule')
        assert abs(er.loc[winner].total_return-match.revised_return)<1e-10
        assert abs(er.loc['frozen_control'].total_return-match.original_return)<1e-10
    m=RESULT/'midcaps_final'
    flat=pd.read_csv(m/'frozen_control.csv')
    fc=pd.read_csv(m/'frozen_forecasts.csv')
    assert len(flat)==len(fc)==last.loc['midcaps'].original_trades
    assert flat.pair.nunique()==42 and fc.remaining.count()==last.loc['midcaps'].usable_forecasts
    assert abs(flat.net_pnl.sum()-last.loc['midcaps'].original_return)<1e-10
    assert abs(fc.remaining.mean()-last.loc['midcaps'].observed_fraction)<1e-10
    print('Verified all 1,202 final comparison dates, both fund benchmarks and the separate 160-trade mid-cap control.')
    print(len(alltr),'baseline ledger records and',len(rev),'revision ledger records verified. Counts are separate.')
if __name__=='__main__':check()
