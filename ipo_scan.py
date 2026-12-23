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
        row = {str(k).strip().upper().replace('_', ' '): str(v).strip() for k, v in raw.items()}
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


# The versioned baseline uses Trendlyne annual IPO screener tables (listing OPEN).
# Following the initial import, join new issues to NSE by name, date and symbol.
# Date-scoped issuer aliases from NSE name changes (CML70658 and CML72266)
# and abbreviations used in the historical table.
aliases = {
    ('02 Jun 25', 'Schloss Bangalore'): 'Leela Palaces Hotels & Resorts',
    ('13 Jan 25', 'Standard Glass Lining'): 'Standard Engineering Technology',
    ('30 Dec 25', 'EPW'): 'EPW India',
    ('06 Nov 26', 'Hgs'): 'HGS India',
}
# Fixed price offers with no separate QIB multiple in the IPO report.
# Sources: StockScans offer reservations and https://www.indiainfoline.com/ipo/basis-of-allotment
fixed_issues = {
    "YOGIRAJ": "2026-12-14",
    "SBTAPES": "2026-12-11",
    "AIRPRO": "2026-12-04",
    "VINOD": "2026-09-17",
    "TEJA": "2026-07-07",
    "VICTORYEV": "2026-01-14",
    "SHRIKANHA": "2025-12-10",
    "GREENLEAF": "2025-10-09",
    "VIJAYPD": "2025-10-07",
    "GURUNANAK": "2025-10-01",
    "MEDISTEP": "2025-08-18",
    "SMARTEN": "2025-07-14",
    "INTEGRITY": "2025-05-20",
    "IWARE": "2025-05-06",
    "DIVINEHIRA": "2025-03-24",
    "HPTL": "2025-02-28",
    "KEN": "2025-02-12",
    "REXPRO": "2025-01-29"
}
with open('ipo-reference.csv', encoding='utf-8-sig') as f:
    for ref in csv.DictReader(f, delimiter='|'):
        name = aliases.get((ref['listing'], ref['name']), ref['name'])
        if name == 'HGS India' and ref['listing'] == '06 Nov 26':
            # Final category bids, https://www.stockscans.in/ipo/hgs-india
            ref.update(qib='138.65', total='231.18')
        add_issue(name, day(ref['listing']), *[number(ref[k]) for k in ('issue','qib','total','opening')])


def report(path):
    try:
        page = BeautifulSoup(get('https://www.investorgain.com/report/' + path), 'html.parser')
        rows = page.select('tr')
        print(path, len(rows), 'report rows')
        for tr in rows:
            cells = tr.find_all('td')
            if not cells or not cells[0].find('a'):
                continue
            yield cells[0].a.get_text(' ', strip=True), [t.get_text(' ', strip=True) for t in cells]
    except Exception as error:
        print(path, str(error)[:120])


subscriptions = {}
for title, cells in report('ipo-subscription-live/333/all/'):
    if len(cells) < 12 or 'BSE SME' in cells[0]:
        continue
    subscriptions[norm(title)] = (number(cells[2]), number(cells[1]))
    # Some entries already show their first trade before the annual tracker updates.
    m = re.search(r'@\s*([0-9.,]+)', cells[0])
    if not m:
        continue
    for symbol, (date, company, board) in companies.items():
        if (today-date).days <= 20 and score(title, company) >= .9 and not any(score(x['title'], company) >= .63 for x in issues[date]):
            add_issue(title, date, number(cells[9]), *subscriptions[norm(title)], number(m[1]))

for kind in ['ipo', 'sme']:
    for title, cells in report(f'ipo-performance-tracker/377/{kind}/?year={today.year}'):
        if len(cells) < 9:
            continue
        symbol = cells[1].split(',')[0].strip().upper()
        if symbol not in companies:
            continue
        date, company, board = companies[symbol]
        # The HTML report sometimes omits the optional rating column.
        if day(cells[2]) == date:
            cells.insert(2, '')
        if day(cells[3]) != date or not number(cells[6]):
            continue
        qib, total = subscriptions.get(norm(re.sub(r'\s+SME
        match = next((x for x in issues[date] if score(x['title'], company) >= .63), None)
        if not match:
            add_issue(company, date, number(cells[6]), qib, number(cells[5]) or total, number(cells[7]))
        elif match['qib'] is None and qib is not None:
            match['qib'] = qib

for symbol, (date, name, board) in companies.items():
    ranked = sorted(((score(name, x['title']), x) for x in issues[date]), key=lambda v: -v[0])
    if not ranked or ranked[0][0] < .63 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .09):
        continue
    info = ranked[0][1]
    if sum(score(n, info['title']) >= ranked[0][0] for d, n, _ in companies.values() if d == date) > 1:
        continue
    record = records.setdefault(symbol, {})
    record.update(symbol=symbol, date=date.isoformat(), name=name, board=board,
                  fixed=fixed_issues.get(symbol) == date.isoformat())
    for k in ['issue', 'qib', 'total', 'opening']:
        if info[k] is not None or k not in record:
            record[k] = info[k]

print('SME listings without an offer match:', [(s, str(d), n) for s,(d,n,b) in companies.items() if b=='SME' and s not in records][:20])
print('Confirmed IPOs:', len(records), 'including', sum(x['board']=='SME' for x in records.values()), 'SMEs')
if not records:
    raise RuntimeError('No confirmed IPOs available. Keeping prior publication.')


def bars(frame, date, intraday, hourly=False):
    df = frame[['Open', 'High', 'Low', 'Close', 'Volume']].dropna().sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(IST)
    else:
        df.index = df.index.tz_localize(IST)
    df = df[(df.index >= pd.Timestamp(date, tz=IST)) & (df.Volume > 0) & (df.Low > 0)]
    if intraday:
        df = df[df.index + pd.Timedelta(minutes=15) <= cut].between_time('09:15', '15:15')
        df = df[df.index >= pd.Timestamp(date, tz=IST) + pd.Timedelta(hours=10)]
    else:
        df = df[df.index.normalize() + pd.Timedelta(hours=15, minutes=30) <= cut]
    if hourly:
        df = df.between_time('09:15','15:15')
        df = df.groupby(df.index.normalize()).agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'})
    fmt = '%Y-%m-%d %H:%M' if intraday else '%Y-%m-%d'
    return [[stamp.strftime(fmt), *[round(float(a), 3) for a in values[:4]], int(values[4])]
            for stamp, *values in df.tail(180).itertuples(name=None)]


def refresh(key):
    intraday = key == 'intra'
    hourly = key == 'hourly'
    if hourly:
        key = 'daily'
    targets = sorted(records, key=lambda s: records[s]['date'], reverse=True)
    if not intraday:
        # One fetch per trading day, plus another after the cash close.
        mark = str(today) + ('-close' if cut.hour*60+cut.minute >= 930 else '-am')
        targets = [s for s in targets if not records[s].get(key) or records[s].get('daily_check') != mark]
        if hourly:
            targets = [s for s,r in records.items() if r.get('hour_check') != mark and r['date'] < str(today)
                       and (len(r.get('daily', [])) < min(40, (today-datetime.fromisoformat(r['date']).date()).days//2 + 1)
                            or (r.get('intra') and r.get('daily') and r['daily'][-1][0] < r['intra'][0][0][:10]))]
    def ticker(s):
        if records[s]['board'] == 'SME':
            return s + '-SM.NS'
        return s+'.NS'
    size = 36
    for i in range(0, len(targets), size):
        names = targets[i:i+size]
        try:
            frame = yf.download([ticker(s) for s in names], interval='15m' if intraday else '1h' if hourly else '1d',
                                start=(today-timedelta(days=28 if intraday else 375)).isoformat(),
                                end=(today+timedelta(days=1)).isoformat(), group_by='ticker', auto_adjust=True,
                                ignore_tz=not (intraday or hourly), progress=False, threads=8, timeout=10)
            for s in names:
                try:
                    row = records[s]
                    data = frame[ticker(s)] if isinstance(frame.columns, pd.MultiIndex) else frame
                    series = bars(data, row['date'], intraday, hourly)
                    previous = row.get(key, [])
                    if hourly and series:
                        row['hour_check'] = mark
                    if series and not intraday and previous:
                        # Preserve prior sessions when the vendor returns only a partial daily history.
                        combined = {v[0]:v for v in (series + previous if hourly else previous + series)}
                        series = sorted(combined.values())[-180:]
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
refresh('hourly')
# Retain full days from the short interval feed if a new ticker has no daily history yet.
for r in records.values():
    daily = {v[0]:v for v in r.get('daily', [])}
    by_date = defaultdict(list)
    for v in r.get('intra', []):
        by_date[v[0][:10]].append(v)
    for d, group in by_date.items():
        truncated = d == r['intra'][0][0][:10] and len(r['intra']) >= 180
        if d in daily or truncated or d+' 15:30' > cut.strftime('%Y-%m-%d %H:%M'):
            continue
        daily[d] = [d, group[0][1], max(v[2] for v in group), min(v[3] for v in group), group[-1][4], sum(v[5] for v in group)]
    r['daily'] = sorted(daily.values())[-180:]
for board in ['Mainboard', 'SME']:
    group = [r for r in records.values() if r['board']==board]
    print(board, len(group), 'intraday', sum(bool(r.get('intra')) for r in group), 'daily', sum(bool(r.get('daily')) for r in group))
rows = sorted(records.values(), key=lambda row: (row['date'], row['symbol']), reverse=True)
if not any(r.get('intra') or r.get('daily') for r in rows):
    raise RuntimeError('No candles received')
result = dict(asof=now.isoformat(timespec='seconds'), rows=rows)
output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
Path('ipo-status.json').write_text(json.dumps({'asof':result['asof'], 'count':len(rows)}))
, '', title, flags=re.I)), (None, None))
        match = next((x for x in issues[date] if score(x['title'], company) >= .63), None)
        if not match:
            add_issue(company, date, number(cells[6]), qib, number(cells[5]) or total, number(cells[7]))
        elif match['qib'] is None and qib is not None:
            match['qib'] = qib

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


def bars(frame, date, intraday, hourly=False):
    df = frame[['Open', 'High', 'Low', 'Close', 'Volume']].dropna().sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(IST)
    else:
        df.index = df.index.tz_localize(IST)
    df = df[(df.index >= pd.Timestamp(date, tz=IST)) & (df.Volume > 0) & (df.Low > 0)]
    if intraday:
        df = df[df.index + pd.Timedelta(minutes=15) <= cut].between_time('09:15', '15:15')
        df = df[df.index >= pd.Timestamp(date, tz=IST) + pd.Timedelta(hours=10)]
    else:
        df = df[df.index.normalize() + pd.Timedelta(hours=15, minutes=30) <= cut]
    if hourly:
        df = df.between_time('09:15','15:15')
        df = df.groupby(df.index.normalize()).agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'})
    fmt = '%Y-%m-%d %H:%M' if intraday else '%Y-%m-%d'
    return [[stamp.strftime(fmt), *[round(float(a), 3) for a in values[:4]], int(values[4])]
            for stamp, *values in df.tail(180).itertuples(name=None)]


def refresh(key):
    intraday = key == 'intra'
    hourly = key == 'hourly'
    if hourly:
        key = 'daily'
    targets = sorted(records, key=lambda s: records[s]['date'], reverse=True)
    if not intraday:
        # One fetch per trading day, plus another after the cash close.
        mark = str(today) + ('-close' if cut.hour*60+cut.minute >= 930 else '-am')
        targets = [s for s in targets if not records[s].get(key) or records[s].get('daily_check') != mark]
        if hourly:
            targets = [s for s,r in records.items() if r.get('hour_check') != mark and r['date'] < str(today)
                       and (len(r.get('daily', [])) < min(40, (today-datetime.fromisoformat(r['date']).date()).days//2 + 1)
                            or (r.get('intra') and r.get('daily') and r['daily'][-1][0] < r['intra'][0][0][:10]))]
    def ticker(s):
        if records[s]['board'] == 'SME':
            return s + '-SM.NS'
        return s+'.NS'
    size = 36
    for i in range(0, len(targets), size):
        names = targets[i:i+size]
        try:
            frame = yf.download([ticker(s) for s in names], interval='15m' if intraday else '1h' if hourly else '1d',
                                start=(today-timedelta(days=28 if intraday else 375)).isoformat(),
                                end=(today+timedelta(days=1)).isoformat(), group_by='ticker', auto_adjust=True,
                                ignore_tz=not (intraday or hourly), progress=False, threads=8, timeout=10)
            for s in names:
                try:
                    row = records[s]
                    data = frame[ticker(s)] if isinstance(frame.columns, pd.MultiIndex) else frame
                    series = bars(data, row['date'], intraday, hourly)
                    previous = row.get(key, [])
                    if hourly and series:
                        row['hour_check'] = mark
                    if series and not intraday and previous:
                        # Preserve prior sessions when the vendor returns only a partial daily history.
                        combined = {v[0]:v for v in (series + previous if hourly else previous + series)}
                        series = sorted(combined.values())[-180:]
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
refresh('hourly')
# Retain full days from the short interval feed if a new ticker has no daily history yet.
for r in records.values():
    daily = {v[0]:v for v in r.get('daily', [])}
    by_date = defaultdict(list)
    for v in r.get('intra', []):
        by_date[v[0][:10]].append(v)
    for d, group in by_date.items():
        truncated = d == r['intra'][0][0][:10] and len(r['intra']) >= 180
        if d in daily or truncated or d+' 15:30' > cut.strftime('%Y-%m-%d %H:%M'):
            continue
        daily[d] = [d, group[0][1], max(v[2] for v in group), min(v[3] for v in group), group[-1][4], sum(v[5] for v in group)]
    r['daily'] = sorted(daily.values())[-180:]
for board in ['Mainboard', 'SME']:
    group = [r for r in records.values() if r['board']==board]
    print(board, len(group), 'intraday', sum(bool(r.get('intra')) for r in group), 'daily', sum(bool(r.get('daily')) for r in group))
rows = sorted(records.values(), key=lambda row: (row['date'], row['symbol']), reverse=True)
if not any(r.get('intra') or r.get('daily') for r in rows):
    raise RuntimeError('No candles received')
result = dict(asof=now.isoformat(timespec='seconds'), rows=rows)
output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')))
Path('ipo-status.json').write_text(json.dumps({'asof':result['asof'], 'count':len(rows)}))
