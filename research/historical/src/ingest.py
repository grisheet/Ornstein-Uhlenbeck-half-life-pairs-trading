"""Build source panels and data quality audit. Never use interpolation from the future."""
import zipfile,json,io,sys,hashlib
import numpy as np
import pandas as pd
from universe import ROOT,names,groups,CUTOFF
OUT=ROOT/'inputs'
SRC=ROOT/'prices'
def readone(t):
    d=json.loads((SRC/(t+'.json')).read_text())['chart']['result'][0]
    assert d['meta']['currency']=='USD' and d['meta']['symbol'].upper()==t
    ix=pd.to_datetime(d['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    assert ix.is_unique and ix.is_monotonic_increasing
    s=pd.Series(d['indicators']['adjclose'][0]['adjclose'], index=ix, name=t).loc[:CUTOFF]
    assert (s.dropna()>0).all() and np.isfinite(s.dropna()).all()
    return s

def loadff():
    with zipfile.ZipFile(ROOT/'ff49.zip') as z:
        text=z.read(z.namelist()[0]).decode('latin-1').replace('\r','')
    # Use only value weighted section (dividends included).
    block=text.split('Average Value Weighted Returns -- Daily')[1].lstrip().split('\n\n')[0]
    r=pd.read_csv(io.StringIO(block),index_col=0,na_values=[-99.99,-999.0])
    r.index=pd.to_datetime(r.index.astype(str),format='%Y%m%d')
    r.columns=r.columns.str.strip()
    r=r.loc['1956-01-01':CUTOFF,names('industry')]/100
    assert r.index.is_unique and r.index.is_monotonic_increasing and (r.fillna(0)>-1).all().all()
    print('French',text.splitlines()[0],'value weighted',r.index[[0,-1]],'nulls',int(r.isna().sum().sum()))
    return (1+r).cumprod()

def write(book,df):
    print(book,df.shape,df.index[[0,-1]],int(df.isna().sum().sum()))
    df.to_csv(OUT/(book+'.csv.gz'),index_label='Date',compression={'method':'gzip','mtime':0,'compresslevel':4})
    jumps=df.pct_change(fill_method=None).stack()
    jumps[jumps.abs()>=.40].rename('day_return').rename_axis(['date','symbol']).to_csv(OUT/(book+'_large_moves.csv'))

def load(book):
    if book=='industry':
        write(book,loadff())
        return
    cal=readone('^GSPC').index
    columns={}
    records=[]
    for t in names(book):
        if not (SRC/(t+'.json')).is_file():
            print('Missing',t)
            records.append(dict(symbol=t,status='missing'))
            continue
        x=readone(t)
        s=x.reindex(cal)
        live=s.loc[s.first_valid_index():]
        r=live.pct_change(fill_method=None).abs()
        rec=dict(symbol=t,first=s.first_valid_index(),last=s.last_valid_index(),missing=int(live.isna().sum()),extra=len(x.index.difference(cal)),max_abs_day=r.max(),worst_date=r.idxmax() if r.notna().any() else None)
        if rec['missing'] or rec['extra'] or rec['max_abs_day']>=.7:print('check',rec)
        records.append(rec)
        columns[t]=s
    df=pd.DataFrame(columns,index=cal)
    pd.DataFrame(records).to_csv(OUT/(book+'_coverage.csv'),index=False)
    if book=='original':
        cached=pd.read_csv(ROOT/'model/data/prices.csv',index_col=0,parse_dates=True)
        assert df.loc[cached.index[0]:].index.equals(cached.index)
        diff=(df.loc[cached.index].pct_change(fill_method=None)-cached.pct_change(fill_method=None)).abs().max()
        print('largest overlap daily return difference',diff.max(),diff.idxmax())
        diff.to_csv(OUT/'source_diff.csv')
    write(book,df)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for b in sys.argv[1:] or ['original','etf','industry','stocks']:load(b)
