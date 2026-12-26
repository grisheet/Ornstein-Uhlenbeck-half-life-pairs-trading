"""Recheck every frozen-window candidate using statsmodels and the original fit functions."""
from concurrent.futures import ProcessPoolExecutor
import sys,time,os
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests
from pairs import hedge_ratio
from ou import fit_ou_ols
from analysis import OUT,BOOKS
from selection import prices,NTRAIN
from universe import groups,manifest
from functools import lru_cache

@lru_cache(maxsize=4)
def raw(book):
    return prices(book)

def check(job):
    book,block=job
    d=raw(book)
    t0=block.train_start.iloc[0]
    t1=block.train_end.iloc[0]
    train=d.loc[t0:t1]
    assert len(train)==NTRAIN
    present=set(train.dropna(axis=1).columns)
    if book=='stocks':
        m=manifest()
        present.intersection_update(set(m.index[m['Date added']<=t1]))
    eligible={(a,b) for group,a,b in groups(book) if a in present and b in present}
    assert eligible==set(zip(block.a,block.b))
    lp=np.log(train[sorted(present)])
    results=[]
    for row in block.itertuples():
        x,y=lp[row.a],lp[row.b]
        p=coint(x,y,trend='c',autolag='AIC')[1]
        alpha,beta=hedge_ratio(x,y)
        fit=fit_ou_ols(x-beta*y-alpha)
        keep=(p<.05 and 2<=fit.half_life<=60)
        assert keep==row.selected and abs(alpha-row.alpha)+abs(beta-row.beta)<1e-8
        assert np.isclose(fit.half_life,row.hl,rtol=1e-7,atol=1e-9)
        results.append(p)
    q=multipletests(np.array(results),alpha=.05,method='fdr_bh')[1]
    assert (block.bh==((q<=.05)&block.hl_ok)).all()
    diff=np.max(np.abs(np.array(results)-block.p))
    assert diff<1e-8
    return dict(panel=book,formation_end=t1,n=len(block),max_abs_p_difference=diff,selected=block.selected.sum(),bh_selected=block.bh.sum(),mismatches=0)
if __name__=='__main__':
    jobs=[]
    for name in BOOKS:
        tab=pd.read_csv(OUT/(name+'_frozen/selection.csv.gz'),parse_dates=['train_start','train_end'])
        jobs.extend((name,g) for _,g in tab.groupby('train_end'))
    jobs.sort(key=lambda pair:len(pair[1]),reverse=True)
    rows=[]
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=2) as pool:
        for it in as_completed([pool.submit(check,j) for j in jobs]):
            row=it.result()
            rows.append(row)
            print(row['panel'],row['formation_end'].date(),row['n'],sum(q['n'] for q in rows),flush=True)
    c=pd.DataFrame(rows).sort_values(['panel','formation_end'])
    c.to_csv(OUT/'reference_check.csv',index=False)
    print('verified',c.n.sum(),c.max_abs_p_difference.max())
