"""Refresh IPO reference data and completed, delayed candles independently of the long-history screens."""
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

IST = ZoneInfo('Asia/Kolkata')
now = datetime.now(IST)
cut = now - timedelta(minutes=15)
today = now.date()
start = (pd.Timestamp(today) - pd.DateOffset(years=2)).date()
output = Path('ipo-data.json')
old = json.loads(output.read_text()) if output.exists() else {}
prior = {row['symbol']: row for row in old.get('rows', []) if start.isoformat() <= row['date'] <= today.isoformat()}
records = {key: dict(row) for key, row in prior.items()}
http = requests.Session()
http.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36', 'Accept-Language':'en-IN,en;q=0.9'})


def get(url):
    r = http.get(url, timeout=18)
    r.raise_for_status()
    return r.content.decode('utf-8-sig', errors='replace')


def day(s):
    m = re.search(r'(\d{1,2})[\s-]+([a-zA-Z]{3})[\s\W]+(\d{2,4})', s)
    if m:
        d, month, year = m.groups()
        return datetime.strptime(f'{d}-{month}-{year[-2:]}', '%d-%b-%y').date()


def number(text):
    m = re.search(r'\d+(?:\.\d+)?', text.replace(',', ''))
    return float(m[0]) if m else None


def norm(name):
    return re.sub('[^a-z0-9]', '', re.sub(r'\b(limited|ltd|pvt|private|and|the)\b', '', name.lower()))


def score(a, b):
    a, b = norm(a), norm(b)
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
        return 0.99 if a != b else 1.0
    return SequenceMatcher(None, a, b).ratio()


companies = {}

def register(text, board):
    for raw in csv.DictReader(StringIO(text)):
        row = {str(k).strip().upper(): str(v).strip() for k, v in raw.items()}
        symbol = row.get('SYMBOL', '')
        date = day(row.get('DATE OF LISTING', row.get('LISTING DATE', '')))
        name = row.get('NAME OF COMPANY') or row.get('COMPANY NAME') or row.get('NAME')
        if name and date and start <= date <= today and re.fullmatch(r'[A-Z0-9&.\-]+', symbol):
            companies[symbol] = (date, name, board)


register(Path('symbols.csv').read_text(encoding='utf-8-sig'), 'Mainboard')
for board, path in [('Mainboard', 'content/equities/EQUITY_L.csv'), ('SME', 'emerge/corporates/content/SME_EQUITY_L.csv')]:
    try:
        source = get('https://nsearchives.nseindia.com/' + path)
        register(source, board)
        print(board, source.splitlines()[0][:120], len(companies), 'recent NSE entries including transfers')
    except Exception as error:
        print(board, error)

issues = defaultdict(list)

def add_issue(name, date, issue, qib, total, opening):
    if date and start <= date <= today and issue and issue > 0:
        issues[date].append(dict(title=name, issue=issue, qib=qib, total=total, opening=opening or None))


for year in range(today.year, start.year-1, -1):
    if year < today.year and old.get('complete_years', {}).get(str(year)) == today.isoformat():
        continue
    try:
        page = BeautifulSoup(get(f'https://trendlyne.com/ipo/screener/year-{year}/'), 'html.parser')
        count = 0
        for tr in page.select('tr'):
            cells = [t.get_text(' ', strip=True) for t in tr.select('td')]
            if len(cells) < 11:
                continue
            d = day(cells[3])
            if d and d.year == year:
                count += 1
                add_issue(cells[0], d, *[number(cells[j]) for j in (5, 6, 9, 10)])
        print(year, count, 'IPO records', page.title.get_text(strip=True)[:90] if page.title else '')
        if count > 100:
            old.setdefault('complete_years', {})[str(year)] = today.isoformat()
    except Exception as error:
        print(year, error)

for symbol, (date, name, board) in companies.items():
    ranked = sorted(((score(name, x['title']), x) for x in issues[date]), key=lambda v: -v[0])
    if not ranked or ranked[0][0] < .63 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .09):
        continue
    info = ranked[0][1]
    if sum(score(n, info['title']) >= ranked[0][0] for d, n, _ in companies.values() if d == date) > 1:
        continue
    record = records.setdefault(symbol, {})
    record.update(symbol=symbol, date=date.isoformat(), name=name, board=board)
    for k in ['issue', 'qib', 'total', 'opening']:
        if info[k] is not None or k not in record:
            record[k] = info[k]

print('Confirmed IPOs:', len(records), 'including', sum(x['board']=='SME' for x in records.values()), 'SMEs')
if not records:
    raise RuntimeError('No confirmed IPOs available. Keeping prior publication.')


def bars(frame, date, intraday):
    df = frame[['Open', 'High', 'Low', 'Close', 'Volume']].dropna().sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(IST)
    else:
        df.index = df.index.tz_localize(IST)
    df = df[(df.index >= pd.Timestamp(date, tz=IST)) & (df.Volume > 0) & (df.Low > 0)]
    if intraday:
        df = df[df.index + pd.Timedelta(minutes=15) <= cut].between_time('09:15', '15:15')
    else:
        df = df[df.index + pd.Timedelta(hours=15, minutes=30) <= cut]
    fmt = '%Y-%m-%d %H:%M' if intraday else '%Y-%m-%d'
    return [[stamp.strftime(fmt), *[round(float(a), 3) for a in values[:4]], int(values[4])]
            for stamp, *values in df.tail(180).itertuples(name=None)]


def refresh(key):
    intraday = key == 'intra'
    targets = sorted(records, key=lambda s: records[s]['date'], reverse=True)
    if not intraday:
        # One fetch per trading day, plus another after the cash close.
        mark = str(today) + ('-close' if cut.hour*60+cut.minute >= 930 else '-am')
        targets = [s for s in targets if not records[s].get(key) or records[s].get('daily_check') != mark]
    size = 36
    for i in range(0, len(targets), size):
        names = targets[i:i+size]
        try:
            frame = yf.download([s+'.NS' for s in names], interval='15m' if intraday else '1d',
                                period='1mo' if intraday else '1y', group_by='ticker', auto_adjust=True,
                                ignore_tz=not intraday, progress=False, threads=8, timeout=10)
            for s in names:
                try:
                    row = records[s]
                    data = frame[s+'.NS'] if isinstance(frame.columns, pd.MultiIndex) else frame
                    series = bars(data, row['date'], intraday)
                    previous = row.get(key, [])
                    if series and (not previous or series[-1][0] >= previous[-1][0]):
                        row[key] = series
                        if not intraday:
                            row['daily_check'] = mark
                except (KeyError, ValueError, TypeError, IndexError) as error:
                    print(s, str(error)[:90])
        except Exception as error:
            print('Batch unavailable', str(error)[:160])
        print(key, i+len(names), '/', len(targets), 'with data:', sum(bool(r.get(key)) for r in records.values()))


refresh('intra')
refresh('daily')
rows = sorted(records.values(), key=lambda row: (row['date'], row['symbol']), reverse=True)
if not any(r.get('intra') or r.get('daily') for r in rows):
    raise RuntimeError('No candles received')
result = dict(asof=now.isoformat(timespec='seconds'), rows=rows, complete_years=old.get('complete_years', {}))
output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
Path('ipo-status.json').write_text(json.dumps({'asof':result['asof'], 'count':len(rows)}))
