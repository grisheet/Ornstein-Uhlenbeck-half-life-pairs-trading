"""Independent security panel. Fetch only absent symbols via the same USD Yahoo data path."""
from universe import ROOT
from ingest import readone
import pandas as pd,numpy as np,sys
from itertools import combinations
from download import get
def list_mid():
    return pd.read_csv(ROOT/'improvement/midcaps.csv')
def midgroups():
    return [(g,a,b) for g,df in list_mid().groupby('GICS Sub-Industry') for a,b in combinations(sorted(df.Symbol),2)]
def write_mid():
    ix=readone('^GSPC').loc['2007-01-01':].index
    vals={}; recs=[]
    for name in list_mid().Symbol:
        if not (ROOT/('prices/'+name+'.json')).exists():
            recs.append(dict(symbol=name,missing='no history'))
            continue
        s=readone(name).reindex(ix)
        vals[name]=s
        recs.append(dict(symbol=name,first=s.first_valid_index(),last=s.last_valid_index(),
                     missing=s.loc[s.first_valid_index():].isna().sum(),
                     biggest_day=s.pct_change(fill_method=None).abs().max()))
    px=pd.DataFrame(vals)
    px.to_csv(ROOT/'inputs/midcaps.csv.gz',index_label='Date',compression={'method':'gzip','mtime':0,'compresslevel':4})
    pd.DataFrame(recs).to_csv(ROOT/'inputs/midcaps_coverage.csv',index=False)
    print(px.shape)
if __name__=='__main__':
    import download
    download.URL=download.URL.replace('315532800','1167609600')
    for i,t in enumerate(list_mid().Symbol):
        if i%20==0:print(i,t,flush=True)
        get(t)
    write_mid()
