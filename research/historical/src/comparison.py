"""Descriptive checks on the final comparison. No new signals, selections or optimization."""
import numpy as np
import pandas as pd
from unittest.mock import patch
from analysis import metrics, grouped_paths, ci
from revision import ROOT, RESULT, ranked, prices, CFG, bt, audit
from run import unscaled, diagnostics
from universe import groups
from pairs import select_pairs

def buy_hold(price):
    # Pay the strategy's per-side trading assumption on one purchase and one sale.
    fee=CFG.commission_bps*1e-4
    assert price.notna().all() and price.gt(0).all()
    series=price.pct_change(fill_method=None)
    series.iloc[0]=1/(1+fee)-1
    series.iloc[-1]=(1+series.iloc[-1])*(1-fee)-1
    total=(price.iloc[-1]/price.iloc[0])*(1-fee)/(1+fee)-1
    np.testing.assert_allclose(metrics(series)['total_return'],total,atol=1e-12)
    return series

def compare():
    calendar=pd.read_csv(ROOT/'model/data/prices.csv',index_col=0,parse_dates=True)
    ix=calendar.index[1802:]
    bil=pd.read_csv(ROOT/'inputs/BIL.csv',index_col=0,parse_dates=True,float_precision='round_trip').BIL
    assert bil.index.equals(ix)
    fund=buy_hold(bil)
    market=buy_hold(calendar.loc[ix,'SPY'])
    rf=pd.read_csv(ROOT/'inputs/factors.csv',index_col=0,parse_dates=True)['RF']
    assert rf.index.intersection(ix).equals(ix[:len(ix.intersection(rf.index))])
    aligned=ix.intersection(rf.index)
    # Start both alternatives at the same first close and end on the last shared close.
    cash=rf.loc[aligned].copy()
    cash.iloc[0]=0.
    spy=calendar.loc[aligned,'SPY'].pct_change().fillna(0)
    summary=[]; rows=[]; ranges=[]; history=[]
    for bindex,book in enumerate(('original','stocks','midcaps')):
        path=RESULT/(book+'_final')
        orig=pd.read_csv(path/'control_returns.csv',index_col=0,parse_dates=True).iloc[:,0]
        rev=pd.read_csv(path/'daily.csv.gz',index_col=0,parse_dates=True)
        assert orig.index.equals(ix) and rev.index.equals(ix)
        if book=='original':
            df=calendar
            _,ps=select_pairs(df.iloc[:1802],groups('original'))
        else:
            df=prices(book)
            i=df.index.get_loc(ix[0])
            ps=ranked(df.iloc[i-1802:i],book,['old_annual'])['old_annual']
        lookup={p.name:p for p in ps}
        start=df.index.get_loc(ix[0])
        raw=df.iloc[start-252:][sorted({a for p in ps for a in (p.a,p.b)})]
        assert not raw.isna().any().any()
        sig=bt.prepare_signals(raw,ps)
        full=bt.run_backtest(raw,ps,ix[0],CFG,sig)
        with patch.object(bt,'position_weight',unscaled):
            base=bt.run_backtest(raw,ps,ix[0],CFG,sig)
        for r in [full,base]:
            audit(r,raw,ps)
            assert r.returns.index.equals(ix)
        np.testing.assert_allclose(full.returns,orig,atol=1e-10)
        cols=['pair','signal_date','entry_date','exit_date']
        aligned_orders=full.trades.merge(base.trades,on=cols)
        e=pd.read_csv(RESULT/(book+'_evaluation.csv'))
        e=e[e.period=='final'].set_index('rule')
        assert np.isclose(e.loc['frozen_control','total_return'],metrics(orig)['total_return'])
        assert len(full.trades)==e.loc['frozen_control','trades']
        diag=pd.DataFrame([diagnostics(t,sig,lookup) for t in full.trades.itertuples()]).dropna(subset=['remaining'])
        if book=='midcaps':
            pd.DataFrame([dict(pair=p.name,sector=p.group,alpha=p.alpha,beta=p.beta,formed=df.index[start-1],
                               start=ix[0],end=ix[-1]) for p in ps]).to_csv(path/'frozen_selection.csv',index=False)
            pd.concat([full.trades[cols],pd.DataFrame([diagnostics(t,sig,lookup) for t in full.trades.itertuples()])],
                      axis=1).to_csv(path/'frozen_forecasts.csv',index=False)
        rng=np.random.default_rng(6001+bindex)
        for length in (63,252):
            delta=orig-base.returns
            vals=grouped_paths(delta.to_numpy()[:,None],length,rng)[:,0]*252/len(ix)
            lo,hi=ci(vals)
            ranges.append(dict(panel=book,measure='original_minus_no_scale',block_length=length,annual_mean=252*delta.mean(),
                               lo95=lo,hi95=hi))
        history.append(pd.DataFrame({'panel':book,'date':ix,'original':orig,'no_scale':base.returns,
                                    'revision':rev.neutral,'revision_double':rev.neutral_double,
                                    'BIL_net':fund,'SPY_net':market,'french_RF':cash.reindex(ix)}))
        rows.append(dict(panel=book,start=aligned[0],end=aligned[-1],sessions=len(aligned),omitted_sessions=len(ix)-len(aligned),
                         original_total=metrics(orig.loc[aligned])['total_return'],revised_total=metrics(rev.neutral.loc[aligned])['total_return'],
                         bill_proxy_total=metrics(cash)['total_return'],SPY_total=metrics(spy)['total_return']))
        summary.append(dict(panel=book,start=ix[0],end=ix[-1],original_trades=len(full.trades),original_wins=int((full.trades.net_pnl>0).sum()),
                            original_return=metrics(orig)['total_return'],original_per_year=metrics(orig)['cagr'],
                            original_worst_drawdown=metrics(orig)['max_drawdown'],revised_trades=int(e.loc['neutral','trades']),
                            revised_wins=int(e.loc['neutral','wins']),revised_return=metrics(rev.neutral)['total_return'],
                            revised_per_year=metrics(rev.neutral)['cagr'],revised_worst_drawdown=metrics(rev.neutral)['max_drawdown'],
                            revised_double_cost_return=metrics(rev.neutral_double)['total_return'],
                            no_scale_trades=len(base.trades),no_scale_matches=len(aligned_orders),
                            no_scale_return=metrics(base.returns)['total_return'],original_annual_vol=metrics(orig)['ann_vol'],
                            no_scale_annual_vol=metrics(base.returns)['ann_vol'],bill_fund_net_return=metrics(fund)['total_return'],
                            SPY_net_return=metrics(market)['total_return'],usable_forecasts=len(diag),
                            expected_fraction=diag.ou_expected.mean(),observed_fraction=diag.remaining.mean()))
    pd.concat(history).to_csv(RESULT/'final_daily.csv',index=False)
    for name,records in [('final_comparison',summary),('final_sizing_ranges',ranges),('final_benchmarks',rows)]:
        table=pd.DataFrame(records)
        table.to_csv(RESULT/(name+'.csv'),index=False)
        print(table.round(6).to_string(index=False))
if __name__=='__main__':compare()
