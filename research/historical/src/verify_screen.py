import sys
from selection import *
from pairs import select_pairs
from universe import ROOT
def verify(book):
    df=prices(book)
    errors=[]
    trials=0
    for lo,hi in windows(df,book,'frozen'):
        train=df.iloc[lo-NTRAIN:lo]
        tab=screening(train,book)
        if tab.empty:continue
        # All original candidates. Extensions sample randomly and include nearest threshold.
        if book!='original':
            tab=pd.concat([tab.sample(min(5,len(tab)),random_state=lo),
                           tab.loc[(tab.p-.05).abs().nsmallest(2).index]]).drop_duplicates('pair')
        ref,_=select_pairs(train,[(t.group,t.a,t.b) for t in tab.itertuples()])
        ref=ref.set_index('pair').loc[tab.pair]
        for var,field in [('p','eg_pvalue'),('alpha','alpha'),('beta','beta'),('hl','half_life_days')]:
            got,expected=tab[var].to_numpy(),ref[field].to_numpy()
            np.testing.assert_allclose(got,expected,rtol=1e-7,atol=1e-9)
            if var=='p':errors.extend(abs(got-expected))
        assert (ref.selected.to_numpy()==tab.selected.to_numpy()).all()
        trials+=len(tab)
    print(book,trials,'matching classifications, largest p discrepancy',max(errors))
if __name__=='__main__':
    for b in sys.argv[1:] or ['original','etf','stocks','industry']:verify(b)
