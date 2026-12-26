"""Only evaluate the locked winner and incumbent controls. No parameter search."""
from revision import *
from hashlib import sha256
def savedchoice():
    cfile=RESULT/'choice.json'
    winner=json.loads(cfile.read_text())['winner']
    assert sha256(cfile.read_bytes()).hexdigest()==(RESULT/'choice.sha256').read_text().strip().split()[0]
    return winner
def final_benchmark(book,df,ix):
    if book=='stocks':
        d=load_panel('stocks','frozen')[0].loc[ix,'model']
        all_t=load_panel('stocks','frozen')[1]
        tr=all_t[(all_t.variant=='model')&(all_t.block==ix[0])]
        return d,len(tr)
    if book=='original':
        p=pd.read_csv(ROOT/'model/csv/equity_curves.csv',parse_dates=True,index_col=0)
        assert p.index.equals(ix)
        return p.sel_hl.pct_change().fillna(0),4
    if book=='midcaps':
        i=df.index.get_loc(ix[0])
        specs=ranked(df.iloc[i-1802:i],book,['old_annual'])['old_annual']
        cols=sorted({a for s in specs for a in (s.a,s.b)})
        px=df.iloc[i-252:][cols]
        assert not px.isna().any().any()
        r=bt.run_backtest(px,specs,ix[0],CFG)
        audit(r,px,specs)
        r.trades.to_csv(RESULT/(book+'_final/frozen_control.csv'),index=False)
        return r.returns,len(r.trades)
    raise ValueError(book)
def evaluate_one(book):
    winner=savedchoice()
    print('frozen winner',winner,flush=True)
    df=prices(book)
    rows=[];stats=[]
    rng=np.random.default_rng(23401+['original','stocks','midcaps'].index(book))
    for part in ['check','final']:
        x,t,w=execute(df,book,part,[winner,'old_annual'])
        rows.extend(describe(book,part,x,t,w))
        compare=pd.DataFrame(dict(revision=x[winner],vs_annual=x[winner]-x.old_annual,revision_double=x[winner+'_double']))
        if part=='final':
            fixed,n=final_benchmark(book,df,x.index)
            assert fixed.index.equals(x.index)
            rows.append(dict(panel=book,period=part,rule='frozen_control',start=x.index[0],end=x.index[-1],trades=n,
                             windows=1,**metrics(fixed)))
            compare['vs_frozen']=x[winner]-fixed
            fixed.to_csv(RESULT/(book+'_final/control_returns.csv'),index_label='date')
        for length in [63,252]:
            sampled=grouped_paths(compare.to_numpy(),length,rng)*252/len(x)
            for j,key in enumerate(compare.columns):
                lower,upper=ci(sampled[:,j])
                stats.append(dict(panel=book,period=part,measure=key,days=length,annualized=compare[key].mean()*252,
                                  lo95=lower,hi95=upper))
    pd.DataFrame(rows).to_csv(RESULT/(book+'_evaluation.csv'),index=False)
    pd.DataFrame(stats).to_csv(RESULT/(book+'_ranges.csv'),index=False)
    print(pd.DataFrame(rows)[['panel','period','rule','trades','total_return','cagr','max_drawdown']].round(5).to_string(index=False))
if __name__=='__main__':
    for key in sys.argv[1:] or ['original','stocks','midcaps']:evaluate_one(key)
