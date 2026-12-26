"""Exact replay of published files. No execution logic changes."""
import numpy as np
import pandas as pd
from universe import ROOT,groups
import pairs,backtest as bt,data
def check():
    m=ROOT/'model'
    df=pd.read_csv(m/'data/prices.csv',index_col=0,parse_dates=True)
    train,test=data.split_formation_trading(df)
    tab,selected=pairs.select_pairs(train,groups('original'))
    print('baseline',len(train),len(test),test.index[[0,-1]],[p.name for p in selected])
    expected=pd.read_csv(m/'csv/pair_selection.csv')
    assert list(expected.pair)==list(tab.pair) and np.max(np.abs(tab.eg_pvalue-expected.eg_pvalue))<1e-8
    assert list(tab.selected)==list(expected.selected)
    daily=pd.read_csv(m/'csv/equity_curves.csv',index_col=0,parse_dates=True)
    old=pd.read_csv(m/'csv/trade_log.csv',parse_dates=['signal_date','entry_date','exit_signal_date','exit_date'])
    assert daily.index.equals(test.index)
    for col,config in [('sel_hl',bt.BacktestConfig()),('sel_fixed',bt.BacktestConfig().fixed_size())]:
        r=bt.run_backtest(df,selected,test.index[0],config)
        e=np.max(np.abs(r.equity-daily[col]))
        print(col,len(r.trades),r.equity.iloc[-1]-1,'max error',e)
        assert e<1e-9
        if col=='sel_hl':
            pd.testing.assert_frame_equal(old[r.trades.columns],r.trades,check_dtype=False,check_exact=False,atol=1e-9,rtol=1e-9)
            t=r.trades
            print('winners',int((t.net_pnl>0).sum()),'sized down',int((t.half_life_entry>20).sum()))
if __name__=='__main__':check()
