"""Protocol in improvement/PLAN.md. No current year quotes in pair selection."""
from pathlib import Path
import sys,json
from dataclasses import replace
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
import backtest as bt
import gated_engine
from pairs import PairSpec
from ou import fit_ou_ols
from universe import groups,manifest,ROOT
from selection import fast_pair,prices
from run import audit,CFG
from analysis import metrics,grouped_paths,ci,load_panel
from midcap import midgroups
RESULT=ROOT/'improvement'
TOPICS=['recent','returns','short','turn','neutral']
YEARS={'development':(1992,2015),'check':(2015,2022),'final':(2022,2027)}
def boundaries(df,part):
    for yr in range(*YEARS[part]):
        lo=df.index.searchsorted(f'{yr}-03-01')
        hi=df.index.searchsorted(f'{yr+1}-03-01')
        assert hi>lo and lo>=1802
        yield lo,hi
def corr(x,y):
    u=x-x.mean();v=y-y.mean()
    if (u@u)*(v@v)<=0:return 0.,float('nan')
    return (u@v)/np.sqrt((u@u)*(v@v)),(u@v)/(v@v)
@lru_cache(None)
def candidates(book):
    return groups(book) if book!='midcaps' else midgroups()
@lru_cache(None)
def adds():
    return manifest()['Date added'].to_dict()
def ranked(train,book,rules):
    choices={k:[] for k in rules}
    added=adds() if book=='stocks' else {}
    def logs(part):return {t:np.log(part[t].to_numpy()) for t in part.columns[part.notna().all()]}
    old=logs(train) if 'old_annual' in rules else {}
    new=logs(train.iloc[-756:])
    for gr,a,b in candidates(book):
        if added and max(added[a],added[b])>train.index[-1]:continue
        if a not in new or b not in new:continue
        if a in old and b in old:
            al,be,h,p,_,_=fast_pair(old[a],old[b])
            if p<.05 and 2<=h<=60:
                choices['old_annual'].append((p,PairSpec(gr,a,b,al,be)))
        x,y=new[a],new[b]
        u,v=x[-252:],y[-252:]
        r,be=corr(np.diff(u),np.diff(v))
        if r<.40: continue
        if 'recent' in choices:
            al0,be0,h0,p0,_,_=fast_pair(x,y)
            if (be0>0 and p0<.05 and 2<=h0<=60 and np.diff(u-be0*v).std(ddof=1)/(1+be0)>=.001):
                choices['recent'].append((p0,PairSpec(gr,a,b,al0,be0)))
        if r<.55 or not .5<=be<=2: continue
        r0,_=corr(np.diff(x[:-252]),np.diff(y[:-252]))
        if r0<.55:continue
        for dollar in (False,True):
            use=[k for k in rules if k not in ('recent','old_annual') and (k=='neutral')==dollar]
            if not use:continue
            beta=1. if dollar else be
            spread=u-beta*v
            if np.diff(spread).std(ddof=1)/(1+beta)<.001:continue
            if not 2<=fit_ou_ols(spread).half_life<=60:continue
            for key in use:
                choices[key].append((-min(r0,r),PairSpec(gr,a,b,float(spread.mean()),float(beta))))
    result={}
    for key,options in choices.items():
        chosen=[]; used=set()
        for _,pair in sorted(options,key=lambda arg:(arg[0],arg[1].name)):
            if key!='old_annual' and (pair.a in used or pair.b in used):continue
            chosen.append(pair)
            used.update([pair.a,pair.b])
        result[key]=chosen
    return result
def execute(df,book,part,rules):
    out=RESULT/(book+'_'+part)
    out.mkdir(exist_ok=True)
    days=[];logs=[];windows=[];selected=[]
    for lo,hi in boundaries(df,part):
        train=df.iloc[lo-1802:lo]
        selected_by_rule=ranked(train,book,rules)
        daily=pd.DataFrame(index=df.index[lo:hi])
        for key,specs in selected_by_rule.items():
            window=126 if key=='short' else 252
            tickers=sorted({t for s in specs for t in [s.a,s.b]})
            for s in specs:
                selected.append(dict(rule=key,formed=train.index[-1],start=df.index[lo],end=df.index[hi-1],pair=s.name,
                                     sector=s.group,alpha=s.alpha,beta=s.beta))
            px=df.iloc[lo-252:hi][tickers]
            assert px.index.is_unique
            nmiss=int(px.isna().sum().sum())
            if nmiss:
                print('gaps',book,key,df.index[lo],px.isna().sum()[px.isna().sum()>0].to_dict(),flush=True)
                px=px.ffill(limit=1)
                assert not px.isna().any().any()
            signals=bt.prepare_signals(px,specs,window)
            gates={k:((s.spread-s.mu).abs()<(s.spread.shift()-s.mu).abs()).loc[daily.index].to_numpy()
                   for k,s in signals.items()} if key=='turn' else None
            for charge in [1,2]:
                cfg=replace(CFG,window=window,cost_mult=charge)
                if gates is None:
                    r=bt.run_backtest(px,specs,daily.index[0],cfg,signals)
                else:
                    r=gated_engine.run_backtest(px,specs,daily.index[0],cfg,signals,gates)
                label=key if charge==1 else key+'_double'
                daily[label]=r.returns
                assert r.returns.index.equals(daily.index)
                audit(r,px,specs)
                windows.append(dict(rule=label,formed=train.index[-1],start=daily.index[0],end=daily.index[-1],
                                    pairs=len(specs),trades=len(r.trades),net=r.equity.iloc[-1]-1,gross=r.gross_exposure.mean(),
                                    missing=nmiss))
                if len(r.trades):logs.append(r.trades.assign(rule=label,block=daily.index[0]))
        days.append(daily)
        print(book,part,daily.index[0].date(),[len(selected_by_rule[k]) for k in rules],flush=True)
    returns=pd.concat(days)
    assert returns.index.is_unique and not returns.isna().any().any()
    assert df.loc[returns.index[0]:returns.index[-1]].index.equals(returns.index)
    trades=pd.concat(logs,ignore_index=True) if logs else pd.DataFrame(columns=['rule','net_pnl'])
    trades.to_csv(out/'trades.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(selected).to_csv(out/'selection.csv',index=False)
    wr=pd.DataFrame(windows)
    wr.to_csv(out/'periods.csv',index=False)
    returns.to_csv(out/'daily.csv.gz',index_label='date',compression={'method':'gzip','mtime':0})
    return returns,trades,wr
def describe(book,part,x,t,w):
    rows=[]
    for key in x.columns:
        z=t[t.rule==key];v=w[w.rule==key]
        rows.append(dict(panel=book,period=part,rule=key,start=x.index[0],end=x.index[-1],trades=len(z),
                    wins=int((z.net_pnl>0).sum()),years_up=int((v.net>0).sum()),windows=len(v),
                    avg_gross=np.average(v.gross,weights=[len(x.loc[r.start:r.end]) for r in v.itertuples()]),**metrics(x[key])))
    return rows
def development():
    records=[]
    for book in ['original','stocks']:
        df=prices(book).loc[:'2015-02-28']
        ret,t,w=execute(df,book,'development',TOPICS)
        records+=describe(book,'development',ret,t,w)
    frame=pd.DataFrame(records)
    frame.to_csv(RESULT/'development.csv',index=False)
    scores=[]
    for name in TOPICS:
        z=frame[frame.rule==name+'_double'].set_index('panel')
        ok=z.loc['original','trades']>=40 and z.loc['stocks','trades']>=150
        scores.append(dict(rule=name,eligible=bool(ok),score=float(z.sharpe.mean()) if ok else None))
    eligible=[r for r in scores if r['eligible']]
    assert eligible
    winner=max(eligible,key=lambda s:s['score'])['rule']
    summary=dict(winner=winner,scores=scores)
    (RESULT/'choice.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':development()
