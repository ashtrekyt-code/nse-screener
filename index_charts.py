"""Daily NSE index history with optional, price-checked intraday candles."""
import csv
import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo('Asia/Kolkata')
now = datetime.now(IST)
today = now.date()
path = Path('index-history.json')
fast_path = Path('index-intraday.json')
meta_path = Path('index-status.json')
prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
history = json.loads(path.read_text()) if path.exists() else {}
cutoff = today - timedelta(days=790)


def key(name):
    return re.sub('[^a-z0-9]', '', name.lower().replace('&', 'and'))


def num(s):
    try:
        v = float(s.replace(',', '').strip())
        return round(v, 3) if math.isfinite(v) and v > 0 else None
    except (ValueError, AttributeError):
        return None


def download(d):
    date = d.isoformat()
    url = 'https://nsearchives.nseindia.com/content/indices/ind_close_all_' + d.strftime('%d%m%Y') + '.csv'
    try:
        r = requests.get(url, timeout=(5, 12), headers={'User-Agent':'Mozilla/5.0','Accept':'text/csv,*/*'})
        if r.status_code == 404:
            return date, {}
        r.raise_for_status()
        data = csv.reader(io.StringIO(r.content.decode('utf-8-sig', errors='replace')))
        header = [key(c) for c in next(data)]
        if header[0] != 'indexname' or 'closingindexvalue' not in header:
            print(date, 'Unexpected columns', header[:7])
            return date, None
        out = {}
        for fields in data:
            if len(fields)<6:
                continue
            name = ' '.join(fields[0].strip().split())
            if not name or datetime.strptime(fields[1].strip(), '%d-%m-%Y').date() != d:
                continue
            o,h,l,c = map(num, fields[2:6])
            if not c:
                continue
            if not (o and h and l and l <= min(o,c) <= max(o,c) <= h):
                o = h = l = None
            out[name] = [o,h,l,c]
        if len(out)>=20 and any(key(n)=='nifty50' for n in out):
            return date, out
        print(date, 'Incomplete report', len(out), fields[:6])
    except Exception as err:
        print('Unavailable:', date, str(err)[:110])
    return date, None


# Only fetch history gaps and recent exchange holidays. Do not erase prior good snapshots.
history = {k:v for k,v in history.items() if k >= cutoff.isoformat()}
missing = []
for age in range(791):
    d = today - timedelta(days=age)
    if d == today and now.hour < 16:
        continue
    stored = history.get(d.isoformat())
    if stored is None or (not stored and age < 8):
        missing.append(d)

print('Reports due:',len(missing))

def fetch(d):
    time.sleep(.35)
    return download(d)

if missing:
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(date,snapshot) in enumerate(pool.map(fetch, missing),1):
            if snapshot is not None:
                history[date] = snapshot
            if i in (5, 20) or i%100==0:
                count=sum(bool(r) for r in history.values())
                print(i, 'requested;',count,'sessions available')
                if not count and i>=20:
                    pool.shutdown(wait=False,cancel_futures=True)
                    raise RuntimeError('No valid daily reports returned')

sessions=sorted(k for k,v in history.items() if v)
if not sessions:
    raise RuntimeError('No valid sessions')
latest=sessions[-1]
names={key(n):n for n in history[latest]}
print('Latest:',latest,len(names),'indices;',len(sessions),'sessions')
print('Available indices:', ' | '.join(names.values()))

def save(p, data):
    p.write_text(json.dumps(data, allow_nan=False, separators=(',',':'), sort_keys=True))

save(path, history)

# Check each vendor symbol against two completed NSE closes before showing fast charts.
quotes = {
 'nifty50':'^NSEI', 'niftybank':'^NSEBANK', 'niftyauto':'^CNXAUTO NIFTY_AUTO.NS',
 'niftypharma':'^CNXPHARMA NIFTY_PHARMA.NS', 'niftyit':'^CNXIT NIFTY_IT.NS',
 'niftymetal':'^CNXMETAL NIFTY_METAL.NS', 'niftyrealty':'^CNXREALTY NIFTY_REALTY.NS',
 'niftyfmcg':'^CNXFMCG NIFTY_FMCG.NS', 'niftymedia':'^CNXMEDIA NIFTY_MEDIA.NS',
 'niftypsubank':'^CNXPSUBANK NIFTY_PSU_BANK.NS', 'niftyprivatebank':'NIFTY_PVT_BANK.NS',
 'niftyenergy':'^CNXENERGY NIFTY_ENERGY.NS', 'niftyinfra':'^CNXINFRA NIFTY_INFRA.NS',
 'niftyinfrastructure':'^CNXINFRA NIFTY_INFRA.NS', 'nifty100':'^CNX100',
 'nifty200':'^CNX200', 'nifty500':'^CRSLDX', 'niftynext50':'^NSMIDCP',
 'niftymidcap100':'NIFTY_MIDCAP_100.NS ^CNXMIDCAP', 'niftysmallcap100':'NIFTY_SMLCAP_100.NS',
 'niftyfinancialservices':'NIFTY_FIN_SERVICE.NS ^CNXFIN', 'niftyfinservice':'NIFTY_FIN_SERVICE.NS ^CNXFIN',
 'niftyhealthcareindex':'NIFTY_HEALTHCARE.NS', 'niftyhealthcare':'NIFTY_HEALTHCARE.NS',
 'niftyconsumerdurables':'NIFTY_CONSR_DURBL.NS','niftyoilandgas':'NIFTY_OIL_AND_GAS.NS',
 'niftyindiaconsumption':'^CNXCONSUM NIFTY_CONSUMPTION.NS','niftycommodities':'^CNXCMDT',
 'niftycpse':'CPSE.NS','niftymnc':'^CNXMNC','niftyservicessector':'^CNXSERVICE',
 'niftypses':'^CNXPSE','niftypse':'^CNXPSE','indiavix':'^INDIAVIX',
 'niftymidcap50':'^NSEMDCP50', 'niftymidcapselect':'NIFTY_MID_SELECT.NS',
 'niftymidcap150':'NIFTY_MIDCAP_150.NS','niftysmallcap250':'NIFTY_SMLCAP_250.NS'
}
fast=json.loads(fast_path.read_text()) if fast_path.exists() else {}
fast={k:v for k,v in fast.items() if k in names and v and v[-1][0][:10]>=(today-timedelta(days=5)).isoformat()}
lookup={d:{key(n):v[3] for n,v in history[d].items()} for d in sessions[-12:]}
try:
    tickers=sorted({s for k in names for s in quotes.get(k,'').split()})
    bars=yf.download(tickers, interval='15m', period='1mo', group_by='ticker', auto_adjust=False,
                     threads=6, ignore_tz=False, progress=False, timeout=10)
    bars.index=bars.index.tz_convert(IST)
    bars=bars[bars.index+pd.Timedelta(minutes=15)<=now-timedelta(minutes=15)].between_time('09:15','15:15')
    for k in names:
        for symbol in quotes.get(k,'').split():
            if symbol not in bars.columns.get_level_values(0):
                continue
            data=bars[symbol][['Open','High','Low','Close']].dropna().sort_index()
            data=data[(data.Low>0)&(data.High>=data.Low)]
            if data.empty:
                continue
            closes={t.strftime('%Y-%m-%d'):c for t,c in data.Close.items() if (t.hour,t.minute)==(15,15)}
            errors=[abs(closes[d]/lookup[d][k]-1) for d in sorted(set(closes)&set(lookup)) if k in lookup[d]]
            if len(errors)<2 or max(errors[-2:])>.012:
                continue
            series=[[t.strftime('%Y-%m-%d %H:%M'),*[round(float(v),2) for v in row]] for t,*row in data.tail(500).itertuples(name=None)]
            if series[-1][0][:10]>=latest and (k not in fast or fast[k][-1][0]<=series[-1][0]):
                fast[k]=series
            break
except Exception as exc:
    print('Intraday unavailable:',str(exc)[:130])
print('Intraday:', ', '.join(fast))
save(fast_path,fast)
meta={'latest':latest,'count':len(names),'days':len(sessions),'fast':{k:v[-1][0] for k,v in fast.items()}}
if meta != prev:
    save(meta_path,meta)
