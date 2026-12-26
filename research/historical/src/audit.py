"""Reconstruct entry signal and original gap forecast directly from raw adjusted inputs."""
import sys
import numpy as np
import pandas as pd
from selection import prices,windows
from analysis import BOOKS,SCHEDULES,OUT,load_panel
from universe import ROOT,manifest
from ou import fit_ou_ols

def validate(book):
    px=prices(book)
    added=manifest()['Date added']
    records=[]
    for sched in SCHEDULES:
        p,t,w=load_panel(book,sched)
        m=t[t.variant=='model'].copy()
        assert not w.missing.any()
        lines=pd.read_csv(OUT/(book+'_'+sched)/'selection.csv.gz',parse_dates=['train_start','train_end','start','end'])
        assert (lines.train_end<lines.start).all()
        if book=='stocks':
            assert (lines.a.map(added)<=lines.train_end).all() and (lines.b.map(added)<=lines.train_end).all()
        selected=lines[lines.selected].set_index(['start','pair'])
        assert selected.index.is_unique
        r=px.pct_change(fill_method=None).abs()
        counts=0; high=0.; events=0; max_in_training=0.; comparisons=[]
        for (date,pair),u in selected.iterrows():
            hightrain=r.loc[u.train_start:u.train_end,[u.a,u.b]].iloc[1:].max().max()
            if hightrain>=.40:counts+=1
            max_in_training=max(hightrain,max_in_training)
        for order in m.itertuples():
            spec=selected.loc[(order.block,order.pair)]
            i=px.index.get_loc(order.signal_date)
            k=int(order.horizon)
            assert px.index[i+1]==order.entry_date
            horizon=i+k
            grossmove=r.loc[order.entry_date:order.exit_date,[spec.a,spec.b]].iloc[1:].max().max()
            high=max(high,grossmove)
            events+=int(grossmove>=.40)
            a,b=px[spec.a].to_numpy(),px[spec.b].to_numpy()
            y=slice(i-251,i+1)
            spread=np.log(a[y])-spec.beta*np.log(b[y])-spec.alpha
            fit=fit_ou_ols(spread)
            np.testing.assert_allclose([fit.mu,fit.half_life,fit.theta_daily,(spread[-1]-fit.mu)/fit.stationary_sd],
                [order.mu_entry,order.half_life_entry,order.theta_entry,order.z_signal],rtol=1e-7,atol=1e-8)
            assert 2<=fit.half_life<=60 and 2<abs(order.z_signal)<order.stop_z and k==round(fit.half_life)
            if horizon<len(px):
                future=np.log(a[horizon])-spec.beta*np.log(b[horizon])-spec.alpha
                expected=(future-fit.mu)/(spread[-1]-fit.mu)
                if px.index[horizon]<=spec.end:
                    np.testing.assert_allclose(expected,order.remaining,atol=1e-7)
                else:assert pd.isna(order.remaining)
                comparisons.append(expected)
        # Extend a few censored observations beyond selection boundaries, diagnostic only.
        print(book,sched,'reconstructed',len(m),'including boundary',len(comparisons),
          'mean remaining',round(np.mean(comparisons),5),'selected with >=40% day in formation',counts,
          'exposed to >=40% move',events,'largest daily leg',round(high,4),flush=True)
        records.append(dict(book=book,schedule=sched,orders=len(m),full_horizons=len(comparisons),remaining_postwindow=np.mean(comparisons),selected_with_big_move=counts,
          biggest_training_day=max_in_training,trades_with_big_move=events,max_day_while_in_trade=high,
          collinear=lines.collinear.sum(),unique_eligible=lines.pair.nunique(),selected_unique=lines[lines.selected].pair.nunique(),
          tickers=len(set(lines.a).union(lines.b))))
    return records
if __name__=='__main__':
    out=[r for b in (sys.argv[1:] or BOOKS) for r in validate(b)]
    pd.DataFrame(out).to_csv(OUT/'audit.csv',index=False)
