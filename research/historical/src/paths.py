"""Within-window, post-exit-inclusive forecast paths and readable ledgers."""
import numpy as np
import pandas as pd
from analysis import BOOKS,OUT,load_panel
from selection import prices
from universe import ROOT
def gap_path(book):
    p,t,w=load_panel(book,'frozen')
    px=prices(book)
    m=t[t.variant=='model'].copy()
    # Share a clean table with no re-runs or duplicate controls.
    m['panel']=book
    m['horizon']=m.horizon.astype(int)
    m['pair_net_return_pct']=100*m.net_return_on_gross
    m['gap_left_pct']=100*m.remaining
    m['predicted_pct']=100*m.ou_expected
    col=['panel','block','pair','group','signal_date','entry_date','exit_date','direction','exit_reason',
          'duration_days','half_life_entry','z_signal','beta','gross_frac_of_equity',
          'pair_net_return_pct','horizon','predicted_pct','gap_left_pct','hit_by_exit']
    m=m[col]
    use=m.dropna(subset=['gap_left_pct'])
    paths=[]; expected=[]; at=np.linspace(0,1,21)
    for r in use.itertuples():
        i=px.index.get_loc(r.signal_date)
        a,b=r.pair.split('/')
        x=px[a].to_numpy()
        y=px[b].to_numpy()
        span=slice(i,i+r.horizon+1)
        v=np.log(x[span])-r.beta*np.log(y[span])
        pre=slice(i-251,i+1)
        from ou import fit_ou_ols
        mu=fit_ou_ols(np.log(x[pre])-r.beta*np.log(y[pre])).mu
        signed=(v-mu)/(v[0]-mu)
        assert abs(signed[-1]*100-r.gap_left_pct)<1e-5
        positions=np.rint(at*r.horizon).astype(int)
        paths.append(signed[positions])
        expected.append(np.exp(-np.log(2)*positions/r.half_life_entry))
    frame=pd.DataFrame({'panel':book,'trades':len(use),'fraction':at,'gap':np.mean(paths,axis=0),
                      'model':np.mean(expected,axis=0),'median':np.median(paths,axis=0)})
    return frame,m
if __name__=='__main__':
    results=[gap_path(b) for b in BOOKS]
    pd.concat([r[0] for r in results]).to_csv(OUT/'forecast_paths.csv',index=False)
    pd.concat([r[1] for r in results]).to_csv(OUT/'trades.csv',index=False,float_format='%.8f')
