"""Reinvestment, diagnostics and paired calendar-block uncertainty for OU research."""
from pathlib import Path
import io,zipfile,sys
import numpy as np
import pandas as pd
from universe import ROOT
from backtest import performance_metrics
OUT=ROOT/'output'
REPS=50000
SEED=849571
BOOKS=['original','stocks','etf','industry']
SCHEDULES=['frozen','annual']
def grouped_paths(x,length,rng,nrep=REPS):
    # One start per contiguous block. Wrap at end. Last block trimmed to sample size.
    n,d=x.shape
    nb,tail=divmod(n,length)
    pref=np.vstack((np.zeros((1,d)),np.cumsum(np.concatenate([x,x[:length]]),axis=0)))
    total=pref[length:length+n]-pref[:n]
    extra=pref[tail:tail+n]-pref[:n]
    combined=np.empty((nrep,d))
    for i in range(0,nrep,1000):
        m=min(1000,nrep-i)
        ids=rng.integers(n,size=(m,nb+1))
        combined[i:i+m]=total[ids[:,:nb]].sum(axis=1)+extra[ids[:,nb]]
    return combined
def ci(vals,alpha=.05):
    return np.nanquantile(vals,[alpha/2,1-alpha/2])
def annual(r):return float(r.mean()*252)
def metrics(v):
    return dict(**performance_metrics(v),annual_mean=annual(v))
def load_panel(book,sched):
    dd=OUT/(book+'_'+sched)
    p=pd.read_csv(dd/'daily.csv.gz',index_col=0,parse_dates=True,float_precision='round_trip')
    t=pd.read_csv(dd/'trades.csv.gz',parse_dates=['entry_date','exit_date','signal_date','block'])
    w=pd.read_csv(dd/'windows.csv',parse_dates=['start','end','train_start','train_end'])
    return p,t,w
def analyse(book,sched,metrics_rows,ci_rows,diag_rows,block_rows,year_rows):
    p,t,w=load_panel(book,sched)
    meta=dict(book=book,schedule=sched)
    v=t.query('variant=="model"').copy()
    order_keys=['pair','signal_date','entry_date','exit_date']
    other=t.query('variant=="no_scale"')
    match=v.merge(other,on=order_keys)
    assert len(p)>1202
    for key,q in w.groupby('variant'):
        r=p[key]
        m=metrics(r)
        assert abs((1+q.ret).prod()-1-m['total_return'])<1e-9
        assert q.trades.sum()==len(t[t.variant==key]) if key in ('model','fixed','bh','no_scale') else True
        metrics_rows.append(dict(**meta,variant=key,start=p.index[0],end=p.index[-1],sessions=len(p),windows=len(q),
          positive_windows=int((q.ret>0).sum()),idle_windows=int((q.trades==0).sum()),eligible=q.eligible.sum(),
          selected=q.selected.sum(),trades=q.trades.sum(),net_winners=q.winners.sum(),win_rate=q.winners.sum()/q.trades.sum() if q.trades.sum() else np.nan,
          avg_gross=np.average(q.gross,weights=(p.groupby('block').size().to_numpy())),**m))
    m=w.query('variant=="model"')
    for rr in m.itertuples():
        otherperiods=m[m.start!=rr.start]
        block_rows.append(dict(**meta,start=rr.start,end=rr.end,selected=rr.selected,eligible=rr.eligible,bh=rr.surviving_bh,
         pairs=rr.selected_pairs,trades=rr.trades,winners=rr.winners,net=rr.ret,compounded_if_omitted=(1+otherperiods.ret).prod()-1))
    for yr,qs in p.groupby(p.index.year):
        year_rows.append(dict(**meta,year=yr,first=qs.index[0],last=qs.index[-1],trades=(v.entry_date.dt.year==yr).sum(),
          **{k:(1+qs[k]).prod()-1 for k in ['model','no_scale','fixed','zero_cost','double_cost','bh']}))
    # Diagnostics assign all simultaneous trades to a single calendar on their signal date.
    u=v.dropna(subset=['remaining']).copy()
    u['error']=u.remaining-u.ou_expected
    u['flat_error']=u.remaining-1
    u['sq_delta']=u.error**2-u.flat_error**2
    u['level_delta']=u.sq_delta*(u.spread_signal-u.mu_entry)**2
    u['n']=1.
    events=u.groupby('signal_date')[['n','remaining','error','sq_delta','level_delta']].sum().reindex(p.index,fill_value=0)
    a=p.model
    baseline=p.no_scale
    samevol=a.std()/baseline.std()
    ar=pd.DataFrame(dict(model=a,sizing=a-baseline,fixed_diff=a-p.fixed,matched_vol=a-baseline*samevol,
                         fixed=p.fixed,no_scale=baseline,zero_cost=p.zero_cost,double_cost=p.double_cost))
    z=np.column_stack([ar.to_numpy(),events.to_numpy()])
    trimmed=u.remaining.sort_values().iloc[max(1,int(len(u)*.01)):-max(1,int(len(u)*.01))]
    diag_rows.append(dict(**meta,traded_pairs=v.pair.nunique(),active_days=(p.model_gross>0).sum(),exposed_pct=(p.model_gross>0).mean(),
         negative_beta=int((v.beta<0).sum()),boundary=int((v.exit_reason=='end_of_sample').sum()),hit_by_exit=v.hit_by_exit.mean(),
         paired_trades=len(match),changed_size=(abs(match.weight_a_x-match.weight_a_y)>1e-7).sum(),
         full_forecasts=len(u),remaining=u.remaining.mean(),expected=u.ou_expected.mean(),trimmed=trimmed.mean(),
         median=u.remaining.median(),gap_hit=u.hit_by_horizon.mean(),half_or_better=(u.remaining<=.5).mean(),
         rmse_ou=np.sqrt((u.error**2).mean()),rmse_flat=np.sqrt((u.flat_error**2).mean()),
         level_ou=np.sqrt(((u.error*(u.spread_signal-u.mu_entry))**2).mean()),
         level_flat=np.sqrt(((u.flat_error*(u.spread_signal-u.mu_entry))**2).mean()),
         days_median=u.horizon.median(),entry_hl=v.half_life_entry.median(),
         atrisk_fraction=(v.half_life_entry>20).mean(),best_pair=v.groupby('pair').net_pnl.sum().idxmax(),
         worst_pair=v.groupby('pair').net_pnl.sum().idxmin(),max_gross=p.model_gross.max(),
         active_years=(v.signal_date.dt.year.nunique()),top_year_trades=int(v.signal_date.dt.year.value_counts().max())))
    for length in [63,252,1202]:
        if sched=='annual' and length!=252:continue
        rng=np.random.default_rng(SEED+length+100*BOOKS.index(book)+SCHEDULES.index(sched))
        draws=grouped_paths(z,length,rng)
        point=z.sum(axis=0)
        for j,name in enumerate([*ar.columns,*events.columns]):
            if name=='n':continue
            if j<len(ar.columns):
                val=point[j]*252/len(p); sim=draws[:,j]*252/len(p)
            else:
                val=point[j]/point[len(ar.columns)]
                ok=draws[:,len(ar.columns)]>0
                sim=draws[ok,j]/draws[ok,len(ar.columns)]
            low,high=ci(sim)
            bon_l,bon_h=ci(sim,.05/8)
            two_l,two_h=ci(sim,.05/2)
            ci_rows.append(dict(**meta,measure=name,days_per_block=length,estimate=val,lo95=low,hi95=high,
                                lo_family8=bon_l,hi_family8=bon_h,lo_family2=two_l,hi_family2=two_h,
                                dispersion=sim.std(ddof=1),draws=len(sim)))
    print('summarized',book,sched,len(p),len(v),flush=True)
def summarize(books):
    records=[[] for _ in range(5)]
    for book in books:
        for sched in SCHEDULES:analyse(book,sched,*records)
    for label,data in zip(['performance','intervals','diagnostics','windows','annual_returns'],records):
        pd.DataFrame(data).to_csv(OUT/(label+'.csv'),index=False)
if __name__=='__main__':summarize(sys.argv[1:] or BOOKS)
