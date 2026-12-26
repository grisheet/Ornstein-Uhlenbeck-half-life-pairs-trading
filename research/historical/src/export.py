"""Plain-text exports for readers, without duplicated benchmarks in the public ledger."""
import pandas as pd
import numpy as np
from universe import ROOT,groups
from analysis import load_panel,OUT,metrics
from pairs import select_pairs
from run import bt,CFG,diagnostics
from revision import RESULT
from evaluate import savedchoice
def published():
    df=pd.read_csv(ROOT/'model/data/prices.csv',index_col=0,parse_dates=True)
    tab,ps=select_pairs(df.iloc[:1802],groups('original'))
    signals=bt.prepare_signals(df,ps)
    r=bt.run_backtest(df,ps,df.index[1802],CFG,signals)
    t=r.trades.copy()
    diag=pd.DataFrame([diagnostics(row,signals,{p.name:p for p in ps}) for row in t.itertuples()])
    t=pd.concat([t,diag],axis=1)
    t=t.assign(panel='published',block=df.index[1802],pair_net_return_pct=100*t.net_return_on_gross,
               gap_left_pct=100*t.remaining,predicted_pct=100*t.ou_expected)
    summary=[]
    d,_,w=load_panel('original','frozen')
    for v in ['model','fallback']:
        series=pd.concat([d[v],r.returns])
        summary.append(dict(variant=v,trades=4+w.loc[w.variant==v,'trades'].sum(),start=series.index[0],end=series.index[-1],
                        **metrics(series)))
    pd.DataFrame(summary).to_csv(OUT/'original_extension.csv',index=False)
    m=pd.read_csv(OUT/'trades.csv')
    ledger=pd.concat([m[m.panel=='original'],t[m.columns],m[m.panel!='original']],ignore_index=True)
    assert len(ledger)==1705
    ledger.to_csv(OUT/'all_baseline_trades.csv',index=False,float_format='%.8f')
def revision():
    winner=savedchoice()
    logs=[];combined=[]
    for name in ['original','stocks','midcaps']:
        series=[]
        for part in ('check','final'):
            directory=RESULT/(name+'_'+part)
            trades=pd.read_csv(directory/'trades.csv.gz')
            trades=trades[trades.rule==winner].copy()
            trades['panel']=name
            trades['sample']=part
            logs.append(trades)
            series.append(pd.read_csv(directory/'daily.csv.gz',parse_dates=True,index_col=0))
        x=pd.concat(series)
        assert x.index.is_unique and x.index.is_monotonic_increasing
        for col in x.columns:combined.append(dict(panel=name,rule=col,start=x.index[0],end=x.index[-1],**metrics(x[col])))
    pd.DataFrame(combined).to_csv(RESULT/'combined_periods.csv',index=False)
    pd.concat(logs,ignore_index=True).to_csv(RESULT/'revised_trades.csv',index=False,float_format='%.9g')
if __name__=='__main__':published();revision()
