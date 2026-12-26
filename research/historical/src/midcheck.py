"""Audit the one missing quote. Evaluate variance, concentration and costs of the frozen comparator."""
from revision import *
from evaluate import savedchoice
from selection import NTRAIN,NTEST
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
def gap_check(df):
    x=df['CBSH'].dropna()
    missing=df.loc[x.index[0]:,'CBSH'].index[df.loc[x.index[0]:,'CBSH'].isna()]
    assert len(missing)==1
    d=missing[0]
    s=pd.read_csv(RESULT/'midcaps_final/selection.csv',parse_dates=['start'])
    out=[]
    for gated in (True,False):
        paths=[];n=0
        for lo,hi in boundaries(df,'final'):
            g=s[(s.rule==savedchoice())&(s.start==df.index[lo])]
            ps=[PairSpec(r.sector,*r.pair.split('/'),r.alpha,1.) for r in g.itertuples()]
            raw=df.iloc[lo-252:hi][sorted({sym for p in ps for sym in (p.a,p.b)})]
            # Test the conservative alternative of refusing new orders with missing data within the fit window.
            valid={p.name:raw[[p.a,p.b]].notna().all(axis=1).rolling(252).sum().iloc[252:].eq(252).to_numpy() for p in ps}
            r=gated_engine.run_backtest(raw.ffill(limit=1),ps,df.index[lo],CFG,gate=valid if gated else None)
            if len(r.trades):
                hit=r.trades[r.trades.pair.str.contains('CBSH')]
                assert not ((hit.entry_date<=d)&(hit.exit_date>=d)).any()
            n+=len(r.trades)
            paths.append(r.returns)
        out.append(dict(skip_incomplete=gated,missing=d,trades=n,**metrics(pd.concat(paths))))
    tab=pd.DataFrame(out)
    tab.to_csv(RESULT/'missing_check.csv',index=False)
    print(tab[['skip_incomplete','trades','total_return']].to_string(index=False),flush=True)
def frozen(df):
    records=[]; stresses=[]
    for hi in reversed(range(len(df),NTRAIN+NTEST-1,-NTEST)):
        lo=hi-NTEST
        train=df.iloc[lo-NTRAIN:lo]
        ps=ranked(train,'midcaps',['old_annual'])['old_annual']
        cols=sorted({sym for p in ps for sym in (p.a,p.b)})
        px=df.iloc[lo-252:hi][cols]
        assert not px.isna().any().any()
        for spec in ps:
            assert coint(np.log(train[spec.a]),np.log(train[spec.b]),trend='c',autolag='AIC')[1]<.05
        sig=bt.prepare_signals(px,ps)
        for mult in [1,2]:
            cfg=replace(CFG,cost_mult=mult)
            r=bt.run_backtest(px,ps,df.index[lo],cfg,sig)
            audit(r,px,ps)
            draws=grouped_paths(r.returns.to_numpy()[:,None],252,np.random.default_rng(871+hi))*252/len(r.returns)
            low,up=ci(draws[:,0])
            records.append(dict(start=r.returns.index[0],end=r.returns.index[-1],costs=mult,trades=len(r.trades),pairs=len(ps),
                           active=r.trades.pair.nunique(),low95=low,high95=up,**metrics(r.returns)))
            if hi!=len(df) or mult!=1:continue
            target=pd.read_csv(RESULT/'midcaps_final/control_returns.csv',index_col=0).iloc[:,0].to_numpy()
            np.testing.assert_allclose(target,r.returns,atol=1e-10)
            best=r.trades.groupby('pair').net_pnl.sum().idxmax()
            for label,univ in [('leave_out_top_pair',[s for s in ps if s.name!=best]),
                               ('positive_hedges',[s for s in ps if s.beta>0]),
                               ('exclude_regional_banks',[s for s in ps if s.group!='Regional Banks'])]:
                check=bt.run_backtest(px,univ,df.index[lo],cfg,sig)
                stresses.append(dict(name=label,best=best,trades=len(check.trades),**metrics(check.returns)))
    tab=pd.DataFrame(records)
    tab.to_csv(RESULT/'midcaps_frozen_sensitivity.csv',index=False)
    pd.DataFrame(stresses).to_csv(RESULT/'midcaps_influence.csv',index=False)
    print(tab[['start','end','costs','trades','active','total_return','cagr','low95','high95']].to_string(index=False))
if __name__=='__main__':
    df=prices('midcaps')
    gap_check(df)
    frozen(df)
