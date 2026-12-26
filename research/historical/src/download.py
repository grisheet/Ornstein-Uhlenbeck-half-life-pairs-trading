"""Fetch public daily series sequentially. Keep raw responses unchanged for auditing."""
import subprocess, time, json, datetime,sys
from urllib.parse import quote
from universe import ROOT,names,groups
D=ROOT/'prices'
D.mkdir(exist_ok=True)
URL='https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&period1=315532800&period2=1797033600&events=div%2Csplits'
def get(t):
    p=D/(t+'.json')
    if p.exists():return
    url=URL.format(quote(t,safe=''))
    for delay in [3,15,45]:
        time.sleep(.52)
        result=subprocess.run(['curl','--compressed','--max-time','35','--fail-with-body','-sSL','-A','Mozilla/5.0 (compatible; OU-Research/1.0)',url],capture_output=True)
        try:
            obj=json.loads(result.stdout)['chart']['result'][0]
            assert obj['meta']['symbol'].upper()==t and obj['indicators']['adjclose'] and obj['meta']['currency']=='USD'
            n=len(obj['timestamp'])
            assert n==len(obj['indicators']['adjclose'][0]['adjclose'])
            p.write_bytes(result.stdout)
            return
        except (ValueError,KeyError,IndexError,AssertionError,TypeError):
            print('retry',t,result.stderr[:130],result.stdout[:100],flush=True)
            if b'404' in result.stderr:break
            time.sleep(delay)
    print('MISSING',t,flush=True)
if __name__=='__main__':
    tickers=list(dict.fromkeys(['^GSPC']+names('original')+names('etf')+names('stocks')))
    print([(g,len(groups(g)),len(names(g))) for g in ['original','etf','stocks','industry']],len(tickers),flush=True)
    for i,t in enumerate(sys.argv[1:] or tickers):
        get(t)
        if i%10==0:print(datetime.datetime.now().isoformat(),i,t,flush=True)
