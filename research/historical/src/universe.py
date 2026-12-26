from itertools import combinations
from pathlib import Path
import pandas as pd
import data

ROOT=Path(__file__).resolve().parent.parent
CUTOFF='2026-12-11'
# Original 1996 WEBS single-country class, SPDR sectors and iShares US style boxes.
ETF={'Country':'EWA EWO EWK EWC EWQ EWG EWH EWI EWJ EWM EWW EWN EWS EWP EWD EWL EWU',
     'Sector':'XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY',
     'Style':'IWB IWD IWF IWM IWN IWO IWR IWS IWP'}
IND={'Staples':'Agric Food Soda Beer Smoke Hshld','Consumer':'Toys Fun Books Clths Txtls PerSv',
     'Health':'Hlth MedEq Drugs','Materials':'Chems Rubbr BldMt Cnstr Steel FabPr Paper Boxes',
     'Equipment':'Mach ElcEq Autos Aero Ships Guns Trans','Resources':'Gold Mines Coal Oil Util',
     'Technology':'Telcm BusSv Hardw Softw Chips LabEq','Distribution':'Whlsl Rtail Meals',
     'Finance':'Banks Insur RlEst Fin'}
def manifest():
    df=pd.read_csv(ROOT/'constituents.csv',parse_dates=['Date added'])
    df['Symbol']=df.Symbol.str.replace('.','-',regex=False)
    return (df[df['Date added']<=CUTOFF].sort_values('Symbol').drop_duplicates('CIK')).set_index('Symbol')
def groups(book):
    orig=data.candidate_pairs()
    if book=='original':return orig
    if book=='stocks':
        g={key:list(df.index) for key,df in manifest().groupby('GICS Sub-Industry')}
    else:
        g={key:val.split() for key,val in (ETF if book=='etf' else IND).items()}
    excluded={frozenset([a,b]) for _,a,b in orig}
    return [(k,a,b) for k,L in g.items() for a,b in combinations(sorted(L),2) if frozenset([a,b]) not in excluded]
def names(book):
    return sorted(set(t for _,a,b in groups(book) for t in [a,b]))
