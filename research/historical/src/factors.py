"""Three-factor attribution, diagnostic only. Use zero-yield books as excess-return overlays."""
from io import StringIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
import statsmodels.api as sm
from analysis import OUT,ROOT,BOOKS,load_panel
def markets():
    path=ROOT/'inputs'/'factors.csv'
    if path.exists():return pd.read_csv(path,index_col=0,parse_dates=True)
    with ZipFile(ROOT/'ff3.zip') as z:
        text=z.read(z.namelist()[0]).decode('latin-1').replace('\r','')
    tbl=text[text.find(',Mkt-RF'):].split('\n\n')[0]
    factors=pd.read_csv(StringIO(tbl),index_col=0)/100
    factors.index=pd.to_datetime(factors.index.astype(str),format='%Y%m%d')
    factors=factors.loc['1956-01-01':]
    assert (factors.abs()<1).all().all()
    factors.to_csv(path,index_label='date')
    return factors
def diagnostic(books):
    market=markets()
    res=[]
    for book in books:
        daily=load_panel(book,'frozen')[0]
        x=daily[['model']].join(market,how='inner')
        assert x.index[-1]==min(daily.index[-1],market.index[-1])
        fit=sm.OLS(x.model,sm.add_constant(x[['Mkt-RF','SMB','HML']])).fit(cov_type='HAC',cov_kwds={'maxlags':63})
        ci=fit.conf_int().loc['const'].values*252
        res.append(dict(book=book,start=x.index[0],end=x.index[-1],matched_sessions=len(x),missing_sessions=len(daily)-len(x),
            annual_mean=x.model.mean()*252,alpha=fit.params['const']*252,lo=ci[0],hi=ci[1],
            mkt_beta=fit.params['Mkt-RF'],smb_beta=fit.params.SMB,hml_beta=fit.params.HML,
            compound_rf=(1+x.RF).prod()**(252/len(x))-1,compound_market=(1+x['Mkt-RF']+x.RF).prod()**(252/len(x))-1))
    frame=pd.DataFrame(res)
    frame.to_csv(OUT/'factors.csv',index=False)
    print(frame.to_string(index=False))
if __name__=='__main__':diagnostic(BOOKS)
