"""Same Engle-Granger/AIC decisions as pairs.py. Check against statsmodels separately."""
import math
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.stats.multitest import multipletests
from ou import fit_ou_ols
from universe import groups,manifest,ROOT
NTRAIN=1802
NTEST=1202

def residual_adf(x):
    # Nested least squares on identical rows, then refit the chosen lag on all its rows.
    d=np.diff(x)
    L=int(np.ceil(12*(len(x)/100)**.25))
    w=sliding_window_view(d,L+1)[:,::-1]
    Z=np.column_stack((x[L:-1],w[:,1:],w[:,0]))
    # Cholesky of cross product gives the same nested RSS as thin QR.
    R=np.linalg.cholesky(Z.T@Z).T
    rss=np.cumsum(R[::-1,-1]**2)[::-1][1:]
    k=int(np.argmin(len(Z)*np.log(rss/len(Z))+2*np.arange(1,L+2)))
    w=sliding_window_view(d,k+1)[:,::-1]
    X=np.column_stack((x[k:-1],w[:,1:]))
    y=d[k:]
    g=X.T@X
    inv=np.linalg.inv(g)
    pars=np.linalg.solve(g,X.T@y)
    err=y-X@pars
    return pars[0]/np.sqrt((err@err)/(len(y)-len(pars))*inv[0,0])

def fast_pair(loga,logb):
    y=loga-loga.mean()
    b=logb-logb.mean()
    beta=(b@y)/(b@b)
    alpha=loga.mean()-beta*logb.mean()
    x=loga-beta*logb-alpha
    fit=fit_ou_ols(x)
    collinear=(x@x)/(y@y)<=100*np.sqrt(np.finfo(float).eps)
    stat=-np.inf if collinear else residual_adf(x)
    p=float(mackinnonp(stat,regression='c',N=2))
    return alpha,beta,fit.half_life,p,stat,collinear

def screening(train,book):
    assert len(train)==NTRAIN and train.index.is_monotonic_increasing
    available=train.notna().all(axis=0)
    xs={t:np.log(train[t].to_numpy()) for t in available[available].index}
    added=manifest()['Date added'].to_dict() if book=='stocks' else {}
    rows=[]
    for g,a,b in groups(book):
        if a not in xs or b not in xs:continue
        if added and max(added[a],added[b])>train.index[-1]:continue
        alpha,beta,h,p,stat,c=fast_pair(xs[a],xs[b])
        rows.append(dict(pair=a+'/'+b,group=g,a=a,b=b,alpha=alpha,beta=beta,hl=h,p=p,stat=stat,collinear=c))
    if not rows:return pd.DataFrame()
    tab=pd.DataFrame(rows)
    tab['q']=multipletests(tab.p,alpha=.05,method='fdr_bh')[1]
    tab['hl_ok']=tab.hl.between(2,60)
    tab['selected']=tab.hl_ok & (tab.p<.05)
    tab['bh']=tab.hl_ok & (tab.q<=.05)
    return tab.sort_values('p',kind='stable').reset_index(drop=True)

def prices(book):
    df=pd.read_csv(ROOT/'inputs'/(book+'.csv.gz'),index_col=0,parse_dates=True,float_precision='round_trip')
    assert df.index.is_unique and df.index.is_monotonic_increasing
    return df
def windows(df,book,schedule):
    # Use the date index only to fix block endpoints. The earlier original test stops
    # before the first date of the published out-of-sample run.
    end=len(df) if book!='original' else df.index.get_loc('2022-03-01')
    if schedule=='frozen':
        for hi in reversed(range(end,NTRAIN+NTEST-1,-NTEST)):
            yield hi-NTEST,hi
    else:
        for year in df.index[:end].year.unique():
            i=df.index.searchsorted(pd.Timestamp(int(year),1,1))
            j=min(df.index.searchsorted(pd.Timestamp(int(year)+1,1,1)),end)
            if i>=NTRAIN and i<j:yield i,j
