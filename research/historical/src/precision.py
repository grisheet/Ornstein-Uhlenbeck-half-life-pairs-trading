"""Monte Carlo precision check for the borderline lower stock-profit bound. Fixed 1M draws per length."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from analysis import load_panel,OUT

def refine(a,length,nrep=1000000):
    x=np.asarray(a)*252/len(a)
    n=len(x)
    full,tail=divmod(n,length)
    prefix=np.r_[0.,np.cumsum(np.r_[x,x[:length]])]
    totals=prefix[length:length+n]-prefix[:n]
    tails=prefix[tail:tail+n]-prefix[:n]
    rng=np.random.default_rng(778219+length)
    draws=np.empty(nrep)
    for i in range(0,nrep,4000):
        m=min(4000,nrep-i)
        ids=rng.integers(n,size=(m,full+1))
        draws[i:i+m]=totals[ids[:,:full]].sum(axis=1)+tails[ids[:,full]]
    q=.05/16
    lows=np.quantile(draws,[q,1-q,.025,.975])
    left,right=binom.interval(.95,nrep,q)
    samples=np.sort(draws)
    return dict(length=length,samples=nrep,lo_family8=lows[0],hi_family8=lows[1],lo95=lows[2],hi95=lows[3],
                lower_bound_MC_low=samples[int(left)-1],lower_bound_MC_high=samples[int(right)])
if __name__=='__main__':
    a=load_panel('stocks','frozen')[0].model
    rows=[refine(a,k) for k in [63,252,1202]]
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'stock_precision.csv',index=False)
    print(results.to_string(index=False))
