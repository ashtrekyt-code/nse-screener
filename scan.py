"""
NSE 7-in-1 Market Tape Scanner (Compact Edition)
================================================
Scans NSE EQ equities via Yahoo Finance and writes `data.json` for `index.html`:
  1. Volume Footprint (21D HVE / HV52W / HVQ)
  2. VCP (Stage 2 Trend Template + Progressive Contractions + Volume Dry-Up)
  3. High Tight Flag (Graded >=50% pole + shallow <=25% flag + vol contraction)
  4. Pradeep Bonde's Episodic Pivot (Catalyst expansion + >=2.8x vol + holding low)
  5. Breakouts (multi-year horizontal ceilings + descending trendline breaks)
  6. Tight Range (Daily ID/NR7, Weekly 3WT/IW, Monthly 2M/3M Tight)
  7. Top Sectors (Screener.in /market/ industry map + strength, breadth & rank history)
  8. Burst Power (count of 5-10% / 10-19% / 19%+ close-to-close thrusts over a lookback, weighted into one score)
"""

import html
import io
import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
LOOKBACK_WINDOW = 21
QUARTER_DAYS = 63
YEAR_DAYS = 252
MIN_HISTORY_DAYS = 65
MIN_TURNOVER_CR = 1.0

VCP_MIN_RS = 70

HTF_MIN_POLE_GAIN = 50.0
HTF_MAX_FLAG_DEPTH = 25.0
HTF_MIN_FLAG_DAYS = 3
HTF_MAX_FLAG_DAYS = 35

EP_LOOKBACK_DAYS = 21
EP_MIN_GAIN_PCT = 9.0
EP_MIN_GAP_PCT = 4.0
EP_MIN_VOL_MULT = 2.8
EP_MIN_TURNOVER_CR = 3.0

HR_LOOKBACK_DAYS = 1260
HR_BAND_PCT = 0.025
HR_MIN_TOUCHES = 2
HR_MIN_RS = 60

TR_MIN_RS = 60

# Burst Power (port of the TradingView "Burst Power" indicator)
BP_MIN_POWER = 10               # keep stocks whose 3Y Burst Power (no close filter) is at least this
BP_MAX_RESULTS = 300            # cap on rows written to data.json (keeps the file small)
BP_MIN_AVG_TURNOVER_CR = 1.0    # 50D average turnover floor (Rs Cr)
BP_DQ_RATIO_TOL = 0.004         # a jump within 0.4% of a split/bonus ratio looks like a bad adjustment...
BP_DQ_MAX_VOL_MULT = 1.5        # ...unless volume surged past this multiple of the prior 20D average
BP_DQ_GLITCH_MIN_MOVE = 15.0    # one-day spikes this large that give back >=90% next day are bad ticks
BP_EVENT_YEARS = 5              # thrust history stored per stock; the UI lets you pick 3M/6M/1Y/3Y/5Y

SECTORS_CACHE_FILE = "sectors.json"
SECTORS_CACHE_MAX_DAYS = 30
SECTOR_MIN_LIQUID_STOCKS = 3
SECTOR_MIN_TURNOVER_CR = 0.5
SCREENER_MIN_COMPANIES = 4
SCREENER_REQUEST_DELAY = 0.45

# Hand-curated sectors, merged on top of the Screener/sectors.csv map.
# {sector name: {NSE symbol: company name}}. Symbols missing from the NSE equity
# list (e.g. SME-board stocks like TAC / TECHD) are added to the scan universe automatically.
CUSTOM_SECTORS: dict[str, dict[str, str]] = {
    "Cybersecurity": {
        "SASKEN": "Sasken Technologies Limited",
        "EXPLEOSOL": "Expleo Solutions Limited",
        "QUICKHEAL": "Quick Heal Technologies Limited",
        "RSSOFTWARE": "R. S. Software (India) Limited",
        "SECURKLOUD": "SecureKloud Technologies Limited",
        "TAC": "TAC Infosec Limited",
        "TECHD": "TechD Cybersecurity Limited",
        "SAKSOFT": "Saksoft Limited",
    },
}

CHART_DAYS = 180
BATCH_SIZE = 50
SLEEP_BETWEEN_BATCHES = 1.5

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}


# ---------------- SYMBOL & RS HELPERS ----------------
def parse_symbol_df(df: pd.DataFrame) -> dict[str, str]:
    """Parse NSE equity CSV into sorted {SYMBOL: Company Name} mapping."""
    df.columns = df.columns.str.strip().str.upper()
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
    sym_col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[0]
    name_col = next((c for c in ("NAME OF COMPANY", "COMPANY NAME", "NAME") if c in df.columns), None)
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip()
        if sym and sym.lower() != "nan":
            out[sym] = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else ""
    return dict(sorted(out.items()))


def fetch_nse_symbols() -> dict[str, str]:
    """Load symbols from local symbols.csv or fall back to NSE archives."""
    if os.path.exists("symbols.csv"):
        return parse_symbol_df(pd.read_csv("symbols.csv"))
    for url in (
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    ):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200 and len(r.text) > 1000:
                mapping = parse_symbol_df(pd.read_csv(io.StringIO(r.text)))
                if mapping:
                    print(f"Loaded {len(mapping)} symbols from {url}")
                    return mapping
        except Exception as exc:
            print(f"Could not fetch {url}: {exc}")
    raise RuntimeError("Failed to fetch NSE symbols. Upload EQUITY_L.csv as symbols.csv in repo root.")


def compute_rs_raw_arr(closes: np.ndarray) -> float | None:
    """Weighted multi-quarter RS score (40% 3M, 20% 6M, 20% 9M, 20% 12M)."""
    n = len(closes)
    if n < QUARTER_DAYS:
        return None
    latest = float(closes[-1])
    if latest <= 0 or np.isnan(latest):
        return None
    w_sum, w_tot = 0.0, 0.0
    for days, weight in ((63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20)):
        if n > days:
            past = float(closes[-1 - days])
            if past > 0 and not np.isnan(past):
                w_sum += ((latest / past) - 1.0) * weight
                w_tot += weight
    return (w_sum / w_tot) if w_tot > 0 else None


# selectable RS periods (trading days) for the page's RS dropdown
RS_PERIODS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}


def percentile_rank_map(score_map: dict[str, float]) -> dict[str, int]:
    """Convert raw scores into 1..99 percentile ratings."""
    if not score_map:
        return {}
    ordered = sorted(score_map.keys(), key=lambda s: score_map[s])
    total = max(1, len(ordered) - 1)
    return {sym: max(1, min(99, int(round((idx / total) * 98)) + 1)) for idx, sym in enumerate(ordered)}


def build_bars(df: pd.DataFrame, n_bars: int = 0) -> list[list]:
    """Serialize last CHART_DAYS of OHLCV bars compactly."""
    bars = []
    for idx, row in df.tail(max(CHART_DAYS, n_bars)).iterrows():
        o, h, l, c = (round(float(row[k]), 2) for k in ("Open", "High", "Low", "Close"))
        bars.append([idx.strftime("%Y-%m-%d"), o, max(o, h, c), min(o, l, c), c, int(row["Volume"])])
    return bars


def latest_day_change(df: pd.DataFrame) -> float:
    """Return latest daily percentage change."""
    if len(df) < 2:
        return 0.0
    c_now, c_prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    return round(((c_now - c_prev) / c_prev) * 100.0, 2) if c_prev > 0 else 0.0


def tail_sma(series: pd.Series, n_bars: int = 0) -> list[float | None]:
    """Return last CHART_DAYS values of a rolling series as JSON-safe list."""
    return [None if np.isnan(x) else round(float(x), 2) for x in series.tail(max(CHART_DAYS, n_bars))]


# ---------------- 1. VOLUME FOOTPRINT ----------------
def analyze_volume_footprint(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    if len(df) < MIN_HISTORY_DAYS:
        return None
    recent = df.tail(LOOKBACK_WINDOW)
    peak_idx = recent["Volume"].idxmax()
    peak_vol = float(recent.loc[peak_idx, "Volume"])

    if peak_vol >= float(df["Volume"].max()):
        tier = "HVE"
    elif len(df) >= YEAR_DAYS and peak_vol >= float(df.tail(YEAR_DAYS)["Volume"].max()):
        tier = "HV52W"
    elif peak_vol >= float(df.tail(QUARTER_DAYS)["Volume"].max()):
        tier = "HVQ"
    else:
        return None

    pos = int(df.index.get_loc(peak_idx))
    p_open, p_close = float(df["Open"].iloc[pos]), float(df["Close"].iloc[pos])
    prev_c = float(df["Close"].iloc[pos - 1]) if pos > 0 else p_open
    ltp = float(df["Close"].iloc[-1])
    turn_cr = (peak_vol * p_close) / 1e7
    if turn_cr < MIN_TURNOVER_CR:
        return None

    avg50 = float(df["Volume"].tail(50).mean())
    return {
        "symbol": symbol,
        "name": name,
        "tier": tier,
        "event_date": peak_idx.strftime("%Y-%m-%d"),
        "days_ago": int(len(df) - 1 - pos),
        "candle": "GREEN" if p_close >= p_open else "RED",
        "day_chg_pct": round(((p_close - prev_c) / prev_c) * 100, 2) if prev_c > 0 else 0.0,
        "event_close": round(p_close, 2),
        "ltp": round(ltp, 2),
        "dist_pct": round(((ltp - p_close) / p_close) * 100, 2) if p_close > 0 else 0.0,
        "volume": int(peak_vol),
        "vol_mult": round(peak_vol / avg50, 2) if avg50 > 0 else 0.0,
        "turnover_cr": round(turn_cr, 2),
        "history_yrs": round(len(df) / 252.0, 1),
    }


# ---------------- 2. VCP SCANNER ----------------
def extract_contractions(highs: np.ndarray, lows: np.ndarray, rev: float) -> list[tuple[int, int]]:
    """Extract sequential (peak_idx, trough_idx) pullbacks inside a base."""
    n, mode, curr_p, curr_t = len(highs), "DOWN", 0, 0
    min_l, max_h, raw = lows[0], highs[0], []
    for i in range(1, n):
        if mode == "DOWN":
            if lows[i] <= min_l:
                min_l, curr_t = lows[i], i
            elif highs[i] >= min_l * (1.0 + rev):
                if curr_t > curr_p:
                    raw.append([curr_p, curr_t])
                mode, max_h, curr_p = "UP", highs[i], i
        else:
            if highs[i] >= max_h:
                max_h, curr_p = highs[i], i
            elif lows[i] <= max_h * (1.0 - max(0.015, rev * 0.68)):
                mode, min_l, curr_t = "DOWN", lows[i], i

    if mode == "DOWN" and curr_t > curr_p:
        raw.append([curr_p, curr_t])
    elif mode == "UP" and curr_p < n - 1:
        tail_t = curr_p + 1 + int(np.argmin(lows[curr_p + 1 :]))
        if highs[curr_p] > 0 and (highs[curr_p] - lows[tail_t]) / highs[curr_p] >= 0.014:
            raw.append([curr_p, tail_t])

    merged = []
    for p, t in raw:
        if merged:
            pp, pt = merged[-1]
            drop = highs[pp] - lows[pt]
            rec = (highs[p] - lows[pt]) / drop if drop > 0 else 0.0
            if lows[t] <= lows[pt] and rec < 0.42 and highs[p] < highs[pp]:
                merged[-1][1] = t
                continue
        merged.append([p, t])
    return [(p, t) for p, t in merged]


def stage_two(df):
    """Seven price tests. The eighth (weighted RS) needs the whole NSE universe."""
    if len(df) < 253:
        return None
    close = df.Close
    price = float(close.iloc[-1])
    m50, m150, m200 = (close.rolling(days).mean() for days in (50, 150, 200))
    fast, mid, slow = (float(s.iloc[-1]) for s in (m50, m150, m200))
    low, high = float(df.Low.tail(252).min()), float(df.High.tail(252).max())
    if not (low > 0 and price > max(mid, slow) and mid > slow
            and slow > m200.iloc[-22] and fast > max(mid, slow)
            and price >= 1.30 * low and price >= .75 * high and price > fast):
        return None
    months = 1
    while months < 5 and len(df) >= 200 + 21*(months+1):
        if m200.iloc[-1-21*months] <= m200.iloc[-22-21*months]:
            break
        months += 1
    return m50, m150, m200, months, low, high


def vcp_waves(h, l, c, v, start, end, developing=False):
    """Walk forward through rallies and selloffs. Never skip a confirmed leg."""
    peak = start
    waves = []
    while peak < end - 2:
        trigger = (.06 if developing else .10) if not waves else min(.035, max(.018, waves[-1][2] * .28))
        # Track the strongest rally high until a meaningful reversal.
        for i in range(peak+1, end):
            if l[i] <= h[peak]*(1-trigger):
                break
            if h[i] > h[peak]:
                peak = i
        else:
            break
        if not waves and peak != start:
            return []
        trough = i
        for j in range(i+1, end):
            if l[j] < l[trough]:
                trough = j
            elif c[j] >= l[trough] + (.50 if developing else .65)*(h[peak]-l[trough]):
                break
        else:
            # Allow a partially recovered final leg only after a turn.
            if not developing and (trough >= end-1 or c[end-1] < (h[peak]+l[trough])*.5):
                return []
            j = end-1
        depth = float(1-l[trough]/h[peak])
        min_span = (4 if not waves else 2) if developing else (8 if not waves else 3)
        if depth > .35 or j-peak < min_span:
            return []
        if waves:
            _, old_low, old_depth, _ = waves[-1]
            if depth >= old_depth or l[trough] <= l[old_low]:
                return []
        sell_vol = float(np.median(v[peak+1:trough+1]))
        waves.append((peak, trough, depth, sell_vol))
        if len(waves) > 6:
            return []
        peak = j
    return waves


def minervini_base(h, l, c, v, end, developing=False):
    """Completed sessions only. The pivot is the last swing high before the squeeze."""
    if end < 55 or min(l[end-55:end]) <= 0:
        return None
    typical = float(np.mean(v[end-55:end-5]))
    if typical <= 0:
        return None
    dry = float(np.mean(v[end-5:end]))/typical
    range_ratio = float(max(h[end-5:end])/min(l[end-5:end]))
    if dry > 1.50 or range_ratio > 1.10:
        return None
    min_base = 15 if developing else 20
    for start in range(max(30, end-165), end-min_base+1):
        if h[start] < max(h[start-30:start+4]):
            continue
        if max(h[start:end]) > h[start]*1.025 or (not developing and c[end-1] < .90*h[start]):
            continue
        prior = float(h[start]/min(l[max(0,start-126):start])-1)
        if prior < .30:
            continue
        waves = vcp_waves(h, l, c, v, start, end, developing)
        if len(waves) < 2:
            continue
        p, t, depth, volume = waves[-1]
        pivot = float(h[p])
        min_days, max_days, floor = (3, 35, .90) if developing else (4, 20, .95)
        if not (min_days <= end-p <= max_days and depth <= .10 and floor*pivot <= c[end-1] <= pivot):
            continue
        if pivot < .95*max(h[start:end]) or max(c[p+1:end]) > pivot:
            continue
        # No loose second selloff hiding inside the final recovery.
        if min(l[t:end]) < l[t] or (not developing and c[end-1] < (pivot+l[t])/2):
            continue
        # Quality is separate from the current price stage. All dips must shrink.
        grade = 'Developing'
        if (not developing and depth <= .055 and range_ratio <= 1.06 and dry <= .70
                and volume <= .75*waves[0][3] and volume <= waves[-2][3]):
            grade = 'Classic'
            if len(waves) >= 3 and depth <= .04 and dry <= .50:
                grade = 'Textbook'
        return waves, pivot, prior, dry, grade
    return None


def analyze_vcp(symbol, name, df, partial=False):
    trend = stage_two(df)
    if trend is None:
        return None
    m50, m150, m200, months, low, high = trend
    h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Volume"))
    n = len(c)
    end = n-int(partial)
    turnover = float(np.mean(c[end-20:end]*v[end-20:end])/1e7)
    if turnover < MIN_TURNOVER_CR:
        return None
    # Reconstruct the setup before a volume breakout. Never use later bars
    # to confirm its trough, dry-up or pivot.
    breakout = None
    for e in range(n-1, n-6, -1):
        if v[e] < 1.5*np.mean(v[e-50:e]):
            continue
        base = minervini_base(h, l, c, v, e)
        if base and min(c[e:]) > base[1] and c[-1] <= 1.05*base[1]:
            breakout, end = e, e
            break
    else:
        # Preserve the original grades and breakout checks. Only broaden the watchlist.
        for developing in (False, True):
            base = minervini_base(h, l, c, v, end, developing)
            if not base:
                continue
            floor = .90 if developing else .95
            if partial and (l[-1] < l[base[0][-1][1]] or not floor*base[1] <= c[-1] <= base[1]):
                continue
            break
        else:
            return None
    waves, pivot, prior, dry, grade = base
    start = waves[0][0]
    status = "BREAKOUT" if breakout is not None else ("PIVOT_READY" if c[-1] >= pivot*.98 else "FORMING")
    def date(i):
        return df.index[i].strftime("%Y-%m-%d")
    legs = [dict(p_date=date(p), t_date=date(t), p_price=round(float(h[p]),2),
                 t_price=round(float(l[t]),2), depth=round(d*100,2), days=t-p,
                 sell_volume=round(vol)) for p,t,d,vol in waves]
    return dict(symbol=symbol, name=name, status=status, vcp_model="minervini-1",
                vcp_grade=grade, textbook=(grade == 'Textbook'),
                breakout_date=date(breakout) if breakout is not None else None,
                ltp=round(float(c[-1]),2), day_chg_pct=latest_day_change(df),
                pivot=round(pivot,2), line_start=round(pivot,2), pivot_date=legs[-1]["p_date"],
                dist_pivot_pct=round(float(c[-1]/pivot-1)*100,2),
                base_weeks=round((end-start)/5,1), base_days=end-start, base_start=date(start),
                touch_dates=[leg["p_date"] for leg in legs], t_count=len(legs),
                final_depth=legs[-1]["depth"], contractions=legs, vol_dry_ratio=round(dry,2),
                today_vol_ratio=round(float(v[-1]/np.mean(v[-51:-1])),2),
                prior_uptrend_pct=round(prior*100,1), from_52w_high_pct=round(float(c[-1]/high-1)*100,1),
                above_52w_low_pct=round(float(c[-1]/low-1)*100,1), sma200_up_months=months,
                avg_turnover_cr=round(turnover,2), sma50=tail_sma(m50,n-start+40),
                sma150=tail_sma(m150,n-start+40), sma200=tail_sma(m200,n-start+40))




# ---------------- 3. HIGH TIGHT FLAG ----------------
def analyze_htf(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    if len(df) < 70:
        return None
    close, vol = df["Close"], df["Volume"]
    avg_turn = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    c_now, s50 = float(close.iloc[-1]), float(close.rolling(50).mean().iloc[-1])
    if avg_turn < MIN_TURNOVER_CR or np.isnan(s50) or c_now < s50:
        return None

    n = len(df)
    s_start, s_end = max(0, n - HTF_MAX_FLAG_DAYS), n - HTF_MIN_FLAG_DAYS + 1
    if s_end <= s_start:
        return None
    peak_pos = int(df.index.get_loc(df.iloc[s_start:s_end]["High"].idxmax()))
    flag_df = df.iloc[peak_pos:]
    flag_days = len(flag_df)
    if not (HTF_MIN_FLAG_DAYS <= flag_days <= HTF_MAX_FLAG_DAYS):
        return None

    pole_peak = float(df["High"].iloc[peak_pos])
    if len(flag_df) > 1 and float(flag_df["High"].iloc[1:].max()) > pole_peak * 1.10:
        return None
    p_slice = df.iloc[max(0, peak_pos - 48) : max(1, peak_pos - 9)]
    if p_slice.empty:
        return None
    pole_low_pos = int(df.index.get_loc(p_slice["Low"].idxmin()))
    pole_low = float(df["Low"].iloc[pole_low_pos])
    pole_days = peak_pos - pole_low_pos
    if pole_low <= 0 or not (10 <= pole_days <= 48):
        return None
    pole_gain = ((pole_peak / pole_low) - 1.0) * 100.0
    if pole_gain < HTF_MIN_POLE_GAIN:
        return None

    flag_low = float(flag_df["Low"].min())
    flag_depth = ((pole_peak - flag_low) / pole_peak) * 100.0
    if not (2.5 <= flag_depth <= HTF_MAX_FLAG_DEPTH):
        return None

    p_vol = float(df["Volume"].iloc[pole_low_pos : peak_pos + 1].mean())
    f_vol = float(flag_df["Volume"].iloc[1:].mean()) if len(flag_df) > 1 else p_vol
    if p_vol <= 0 or (f_vol / p_vol) > 0.90:
        return None
    vol_cr = f_vol / p_vol
    # Count the peak session as day one. Assign the strongest qualifying grade.
    grade = "Developing"
    if pole_gain >= 75.0 and flag_days >= 5:
        grade = "Classic"
    if pole_gain >= 100.0 and flag_days >= 8 and flag_depth <= 20.0 and vol_cr <= 0.70:
        grade = "Textbook"

    dist_piv = ((c_now - pole_peak) / pole_peak) * 100.0
    if not (-16.0 <= dist_piv <= 8.0):
        return None
    v50 = float(vol.tail(50).mean())
    today_vr = float(vol.iloc[-1]) / v50 if v50 > 0 else 1.0
    is_bo = dist_piv >= -0.4 and today_vr >= 1.25 and c_now >= float(df["Open"].iloc[-1])
    status = "BREAKOUT" if is_bo else ("PIVOT_READY" if dist_piv >= -5.5 else "FORMING")

    return {
        "symbol": symbol, "name": name, "status": status,
        "htf_grade": grade, "textbook": grade == "Textbook",
        "ltp": round(c_now, 2), "day_chg_pct": latest_day_change(df),
        "pivot": round(pole_peak, 2), "dist_pivot_pct": round(dist_piv, 2),
        "pole_gain_pct": round(pole_gain, 1), "pole_days": int(pole_days),
        "pole_start": df.index[pole_low_pos].strftime("%Y-%m-%d"), "pole_low": round(pole_low, 2),
        "flag_start": df.index[peak_pos].strftime("%Y-%m-%d"), "flag_days": int(flag_days),
        "flag_weeks": round(flag_days / 5.0, 1), "flag_depth_pct": round(flag_depth, 1),
        "flag_low": round(flag_low, 2), "vol_contraction_ratio": round(vol_cr, 2),
        "today_vol_ratio": round(today_vr, 2), "avg_turnover_cr": round(avg_turn, 2),
    }


# ---------------- 4. EPISODIC PIVOT (PRADEEP BONDE) ----------------
def analyze_ep(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    if len(df) < 80:
        return None
    vol50 = df["Volume"].rolling(50, min_periods=20).mean()
    n = len(df)
    for i in range(n - 1, max(65, n - EP_LOOKBACK_DAYS) - 1, -1):
        prev_c = float(df["Close"].iloc[i - 1])
        o, h, l, c, v = (float(df[k].iloc[i]) for k in ("Open", "High", "Low", "Close", "Volume"))
        v50 = float(vol50.iloc[i - 1])
        if prev_c <= 0 or v50 <= 0 or c <= o:
            continue
        gain = ((c - prev_c) / prev_c) * 100.0
        gap = ((o - prev_c) / prev_c) * 100.0
        v_mult = v / v50
        turn_cr = (v * c) / 1e7
        if turn_cr < EP_MIN_TURNOVER_CR or v_mult < EP_MIN_VOL_MULT:
            continue
        if not (gain >= EP_MIN_GAIN_PCT or (gap >= EP_MIN_GAP_PCT and gain >= 6.5)):
            continue
        cr_pos = ((c - l) / (h - l)) * 100.0 if (h - l) > 0 else 100.0
        if cr_pos < 50.0:
            continue

        prior_3m_c = float(df["Close"].iloc[i - 63])
        if prior_3m_c <= 0:
            continue
        prior_3m = ((prev_c - prior_3m_c) / prior_3m_c) * 100.0
        if prior_3m > 45.0:
            continue
        if float(df["Low"].iloc[i:].min()) < l * 0.985 or float(df["Close"].iloc[-1]) < l:
            continue

        c_now = float(df["Close"].iloc[-1])
        days_ago = n - 1 - i
        dist_ep = ((c_now - c) / c) * 100.0
        p63_hi = float(df["High"].iloc[i - 63 : i].max())
        ep_type = "NEGLECTED" if -25.0 <= prior_3m <= 20.0 else ("RANGE_BO" if c >= p63_hi * 0.99 else "CATALYST")
        status = "FRESH_EP" if days_ago <= 3 else ("HOLDING_EP" if dist_ep <= 12.0 else "EXTENDED_EP")

        return {
            "symbol": symbol, "name": name, "status": status, "ep_type": ep_type,
            "ltp": round(c_now, 2), "day_chg_pct": latest_day_change(df),
            "ep_date": df.index[i].strftime("%Y-%m-%d"), "days_ago": int(days_ago),
            "ep_gain_pct": round(gain, 1), "ep_gap_pct": round(gap, 1),
            "ep_vol_mult": round(v_mult, 2), "ep_high": round(h, 2),
            "ep_low": round(l, 2), "ep_close": round(c, 2),
            "dist_ep_close_pct": round(dist_ep, 2), "ep_turnover_cr": round(turn_cr, 2),
            "prior_3m_pct": round(prior_3m, 1), "close_range_pos": round(cr_pos, 0),
        }
    return None


# ---------------- BURST POWER ----------------
def _build_corp_action_ratios() -> np.ndarray:
    """Price ratios a split / bonus / consolidation produces: bonus a:b -> (a+b)/b, splits and reverse splits -> n."""
    r = {(a + b) / b for a in range(1, 11) for b in range(1, 11)}
    r |= {float(n) for n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 50, 100)}
    return np.array(sorted(x for x in r if x >= 1.19 and not (1.19 <= x <= 1.215)))   # 1.2 = NSE 20% circuit, a real move


_CORP_RATIOS = _build_corp_action_ratios()


def _suspect_moves(df: pd.DataFrame, move: pd.Series) -> pd.Series:
    """
    Flag close-to-close jumps that are probably data errors rather than real thrusts:
      1. >=19% jump landing on a split/bonus ratio (within BP_DQ_RATIO_TOL) without a volume surge
         (a real 25% / 2x move comes with heavy volume; a bad corporate-action adjustment does not)
      2. >=15% one-day spike that reverses >=90% of itself the next day (bad tick)
    """
    c = df["Close"].astype(float)
    prev = c.shift(1)
    ratio = c / prev
    pos = np.searchsorted(_CORP_RATIOS, ratio.fillna(0.0).to_numpy())
    lo = _CORP_RATIOS[np.clip(pos - 1, 0, len(_CORP_RATIOS) - 1)]
    hi = _CORP_RATIOS[np.clip(pos, 0, len(_CORP_RATIOS) - 1)]
    near = np.minimum(np.abs(ratio.to_numpy() / lo - 1.0), np.abs(ratio.to_numpy() / hi - 1.0)) <= BP_DQ_RATIO_TOL
    vol = df["Volume"].astype(float)
    vol_mult = vol / vol.shift(1).rolling(20, min_periods=5).mean()
    ratio_bad = (move >= 19.0) & pd.Series(near, index=df.index) & ~(vol_mult >= BP_DQ_MAX_VOL_MULT)

    jump = c - prev
    giveback = (c - c.shift(-1)) / jump.where(jump > 0)
    glitch = (move >= BP_DQ_GLITCH_MIN_MOVE) & (giveback >= 0.9)
    return (ratio_bad | glitch.fillna(False)).fillna(False)


def analyze_burst_power(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    """
    Port of the Pine "Burst Power" indicator.
      move = close vs previous close, in %
      bars where high == low are skipped (as in the Pine code)
      count_5  : 5% <= move < 10%     weight 1/5
      count_10 : 10% <= move < 19%    weight 1/2
      count_19 : move >= 19%          weight 1/0.5
      power    = round(c5/5 + c10/2 + c19/0.5)
    Suspect jumps (bad split/bonus adjustment, one-day glitch) are removed first; see _suspect_moves.
    Every >=5% thrust of the last BP_EVENT_YEARS years is stored as [yyyymmdd, move%, close-in-range%],
    so index.html can recompute the score for any lookback / close-position filter without a re-scan.
    The score stored here uses the 3-year lookback with no close filter (the Pine defaults).
    """
    if len(df) < MIN_HISTORY_DAYS:
        return None
    today = pd.Timestamp(datetime.now(timezone(timedelta(hours=5, minutes=30))).date())
    cut_ev = today - pd.DateOffset(years=BP_EVENT_YEARS)
    cut_3y = today - pd.DateOffset(years=3)

    c = df["Close"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    prev = c.shift(1)
    move = (c / prev - 1.0) * 100.0
    valid = (h != l) & (prev > 0) & np.isfinite(move) & (move.abs() < 1e8)
    valid = valid & pd.Series(df.index >= cut_ev, index=df.index)
    if not bool(valid.any()):
        return None
    bad = _suspect_moves(df, move) & valid
    dq_dropped = int(bad.sum())
    valid = valid & ~bad
    if not bool(valid.any()):
        return None

    cp = ((c - l) / (h - l)).clip(0.0, 1.0)
    ev_mask = valid & (move >= 5.0)
    if not bool(ev_mask.any()):
        return None
    mv, cps = move[ev_mask], cp[ev_mask]

    in3 = pd.Series(mv.index >= cut_3y, index=mv.index)
    m3 = mv[in3]
    c5 = int(((m3 >= 5) & (m3 < 10)).sum())
    c10 = int(((m3 >= 10) & (m3 < 19)).sum())
    c19 = int((m3 >= 19).sum())
    power = int(np.floor(c5 / 5.0 + c10 / 2.0 + c19 / 0.5 + 0.5))   # Pine math.round: half rounds up
    if power < BP_MIN_POWER:
        return None

    turn_cr = float((c * df["Volume"].astype(float)).tail(50).mean()) / 1e7
    if turn_cr < BP_MIN_AVG_TURNOVER_CR:
        return None

    v3 = valid & pd.Series(df.index >= cut_3y, index=df.index)
    mm = move[v3]
    mx = float(mm.max())
    mx_date = mm[mm == mx].index[-1]

    return {
        "symbol": symbol,
        "name": name,
        "ltp": round(float(c.iloc[-1]), 2),
        "day_chg_pct": latest_day_change(df),
        "avg_turnover_cr": round(turn_cr, 2),
        "dq": dq_dropped,
        "bp_power": power,
        "c5": c5, "c10": c10, "c19": c19,
        "max_move": round(mx, 2),
        "max_date": mx_date.strftime("%Y-%m-%d"),
        "ev": [[int(d.strftime("%Y%m%d")), round(float(m), 3), int(round(float(p) * 100))]
               for d, m, p in zip(mv.index, mv.to_numpy(), cps.to_numpy())],
    }


# ---------------- 5. HORIZONTAL RESISTANCE ----------------
def analyze_horizontal_resistance(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    """Find multi-year horizontal ceilings and valid descending resistance lines."""
    if len(df) < 120:
        return None
    close, vol = df["Close"], df["Volume"]
    sma50 = close.rolling(50).mean()
    c_now, s50 = float(close.iloc[-1]), float(sma50.iloc[-1])
    avg_turn = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if np.isnan(s50) or c_now < s50 * 0.98 or avg_turn < MIN_TURNOVER_CR:
        return None

    win = df.tail(HR_LOOKBACK_DAYS)
    hs, ls, cs = (win[k].to_numpy(dtype=float) for k in ("High", "Low", "Close"))
    dates = [d.strftime("%Y-%m-%d") for d in win.index]
    m = len(win)
    swings: list[int] = []
    for idx in range(4, m - 4):
        if hs[idx] >= float(np.max(hs[idx - 4 : idx + 5])):
            if not swings or idx - swings[-1] >= 7:
                swings.append(idx)
            elif hs[idx] > hs[swings[-1]]:
                swings[-1] = idx

    # A horizontal multi-year ceiling needs repeated tests spread across time.
    best = None
    for seed in swings:
        lvl = float(hs[seed])
        if lvl <= 0 or not (-9.0 <= ((c_now - lvl) / lvl) * 100.0 <= 6.0):
            continue
        touches = [idx for idx in swings if abs(hs[idx] - lvl) / lvl <= HR_BAND_PCT]
        if len(touches) < HR_MIN_TOUCHES:
            continue
        span, gap = m - 1 - touches[0], touches[-1] - touches[0]
        if span < 120 or gap < 60:
            continue
        p_zone = cs[touches[0] : max(touches[0] + 1, m - 5)]
        if len(p_zone) and float(np.max(p_zone)) > lvl * 1.032:
            continue
        res = float(np.max([hs[t] for t in touches]))
        dist = ((c_now - res) / res) * 100.0
        if not (-9.0 <= dist <= 6.0):
            continue
        sc = (len(touches) * 25) + min(span, 1260) * 0.025 - abs(dist) * 2.0
        if best is None or sc > best[0]:
            best = (sc, res, dist, touches, span)

    # Fit a falling resistance line only when at least three swing highs support it.
    trend = None
    for ai in range(len(swings) - 2):
        a = swings[ai]
        for bi in range(ai + 1, len(swings) - 1):
            b = swings[bi]
            if b - a < 120 or hs[b] >= hs[a]:
                continue
            slope = (hs[b] - hs[a]) / (b - a)
            line_at = lambda x: float(hs[a] + slope * (x - a))
            touches = [k for k in swings[ai:] if line_at(k) > 0 and abs(hs[k] - line_at(k)) / line_at(k) <= 0.025]
            if len(touches) < 3 or touches[-1] - touches[0] < 120:
                continue
            line_now = line_at(m - 1)
            if line_now <= 0:
                continue
            # Reject a line price already cleared well before the current setup.
            prior_end = max(touches[0] + 1, m - 6)
            xs = np.arange(touches[0], prior_end)
            if len(xs) and np.max(cs[touches[0]:prior_end] - np.array([line_at(int(x)) for x in xs])) > line_now * 0.035:
                continue
            dist = (c_now / line_now - 1.0) * 100.0
            if not (-2.5 <= dist <= 6.0):
                continue
            score = len(touches) * 100 + min(touches[-1] - touches[0], 1260) * 0.02 - abs(dist)
            if trend is None or score > trend[0]:
                trend = (score, line_now, dist, touches, slope)

    if best:
        _, res, dist, touches, span = best
        mid = touches[0] + (m - touches[0]) // 2
        higher_lows = float(np.min(ls[mid:])) > float(np.min(ls[touches[0] : max(touches[0] + 1, mid)])) * 1.015
        h_status = "MULTIYEAR_BREAKOUT" if dist >= 0 else ("NEAR_MULTIYEAR" if dist >= -2.5 else "APPROACHING")
    else:
        res, dist, touches, span, higher_lows, h_status = None, None, [], 0, False, None

    if trend:
        _, trend_level, trend_dist, trend_touches, trend_slope = trend
        prev_i = m - 2
        prev_line = trend_level - trend_slope
        cross_i = next((i for i in range(max(1, m - 5), m) if cs[i] >= trend_level + trend_slope * (i - (m - 1)) and cs[i - 1] < trend_level + trend_slope * (i - 1 - (m - 1))), None)
        trend_status = "TRENDLINE_BREAK" if cross_i is not None and c_now >= float(win["Open"].iloc[-1]) else ("NEAR_TRENDLINE" if -2.5 <= trend_dist < 0 else None)
        if trend_status:
            event_date = dates[cross_i] if cross_i is not None else None
        else:
            trend_level = trend_dist = trend_touches = trend_slope = event_date = None
    else:
        trend_level = trend_dist = trend_touches = trend_slope = event_date = None
        trend_status = None

    if not best and not trend_status:
        return None
    status = h_status or trend_status
    if h_status == "APPROACHING" and trend_status:
        status = trend_status
    v50 = float(vol.tail(50).mean())
    today_vr = float(vol.iloc[-1]) / v50 if v50 > 0 else 1.0
    if best is None:
        res, dist, touches, span = trend_level, trend_dist, trend_touches, trend_touches[-1] - trend_touches[0]
    return {
        "symbol": symbol, "name": name, "status": status,
        "horizontal_status": h_status, "trendline_status": trend_status,
        "ltp": round(c_now, 2), "day_chg_pct": latest_day_change(df),
        "resistance": round(float(res), 2), "dist_res_pct": round(float(dist), 2),
        "touches": len(touches), "touch_dates": [dates[t] for t in touches],
        "touch_prices": [round(float(hs[t]), 2) for t in touches],
        "span_days": int(span), "span_weeks": round(span / 5.0, 1),
        "higher_lows": bool(higher_lows), "today_vol_ratio": round(today_vr, 2),
        "avg_turnover_cr": round(avg_turn, 2), "sma50": tail_sma(sma50),
        "horizontal_resistance": round(float(best[1]), 2) if best else None,
        "horizontal_dist_pct": round(float(best[2]), 2) if best else None,
        "horizontal_span_days": int(best[4]) if best else None,
        "trendline_resistance": round(float(trend_level), 2) if trend_status else None,
        "trendline_dist_pct": round(float(trend_dist), 2) if trend_status else None,
        "trendline_touches": len(trend_touches) if trend_status else 0,
        "trendline_event": event_date if trend_status else None,
    }


# ---------------- 6. TIGHT RANGE (DAILY / WEEKLY / MONTHLY) ----------------
def analyze_tight_range(symbol: str, name: str, df: pd.DataFrame) -> dict | None:
    if len(df) < 65:
        return None
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    avg_turn = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    sma50 = close.rolling(50).mean()
    c_now, s50, v50 = float(close.iloc[-1]), float(sma50.iloc[-1]), float(vol.tail(50).mean())
    if avg_turn < MIN_TURNOVER_CR or np.isnan(s50) or c_now < s50 * 0.98 or v50 <= 0:
        return None
    h52 = float(high.tail(YEAR_DAYS).max())
    from_52wh = ((c_now / h52) - 1.0) * 100.0 if h52 > 0 else 0.0
    if from_52wh < -28.0:
        return None

    def box_metrics(sub: pd.DataFrame) -> tuple[float, float, float, float]:
        c_min, c_max = float(sub["Close"].min()), float(sub["Close"].max())
        h_max, l_min = float(sub["High"].max()), float(sub["Low"].min())
        sp = ((c_max - c_min) / c_min) * 100.0 if c_min > 0 else 99.0
        br = ((h_max - l_min) / l_min) * 100.0 if l_min > 0 else 99.0
        return sp, br, h_max, l_min

    # A. Daily Tight
    daily_obj = None
    d_rng = ((high - low) / close.replace(0, np.nan)) * 100.0
    adr20 = float(d_rng.tail(20).mean())
    d_atr_r = (float(d_rng.tail(3).mean()) / adr20) if adr20 > 0 else 1.0
    sp4, br4, bh4, bl4 = box_metrics(df.tail(4))
    sp3, br3, bh3, bl3 = box_metrics(df.tail(3))
    inside_d = float(high.iloc[-1]) <= float(high.iloc[-2]) and float(low.iloc[-1]) >= float(low.iloc[-2])
    raw_range = (high - low).round(2)
    nr7 = float(raw_range.iloc[-1]) <= float(raw_range.tail(7).min())
    d_vr = float(vol.tail(3).median()) / v50

    q4 = sp4 <= 2.6 and br4 <= 6.2 and (d_atr_r <= 0.72 or inside_d or nr7) and d_vr <= 0.95
    q3 = sp3 <= 1.6 and br3 <= 4.5 and d_vr <= 0.95
    if q4 or q3:
        sub = df.tail(4 if q4 else 3)
        sp, br, bh, bl = (sp4, br4, bh4, bl4) if q4 else (sp3, br3, bh3, bl3)
        tags = ([t for t, ok in (("ID", inside_d), ("NR7", nr7)) if ok]) or [f"{4 if q4 else 3}D Tight"]
        daily_obj = {
            "bars": 4 if q4 else 3, "close_spread": round(sp, 2), "box_range": round(br, 2),
            "atr_ratio": round(d_atr_r, 2), "vol_ratio": round(d_vr, 2), "inside": bool(inside_d),
            "nr7": bool(nr7), "tag": "+".join(tags), "start_date": sub.index[0].strftime("%Y-%m-%d"),
            "box_high": round(bh, 2), "box_low": round(bl, 2),
            "dist_high_pct": round(((c_now - bh) / bh) * 100.0, 2) if bh > 0 else 0.0,
        }

    # B. Weekly Tight (3WT / Inside Week / Coil)
    weekly_obj = None
    if len(df) >= 60:
        w_df = pd.DataFrame({
            "High": high.resample("W-FRI").max(), "Low": low.resample("W-FRI").min(),
            "Close": close.resample("W-FRI").last(), "Volume": vol.resample("W-FRI").sum(),
            "Days": close.resample("W-FRI").count(), "StartDate": df.index.to_series().resample("W-FRI").first(),
        }).dropna(subset=["Close"])
        w_ev = w_df.iloc[:-1] if (len(w_df) >= 12 and int(w_df["Days"].iloc[-1]) < 3) else w_df
        if len(w_ev) >= 10:
            w_rng = ((w_ev["High"] - w_ev["Low"]) / w_ev["Close"].replace(0, np.nan)) * 100.0
            w_adr10 = float(w_rng.tail(10).mean())
            w_atr_r = (float(w_rng.tail(2).mean()) / w_adr10) if w_adr10 > 0 else 1.0
            w3 = w_ev.tail(3)
            w_sp, w_br, wh, wl = box_metrics(w3)
            inside_w = float(w_ev["High"].iloc[-1]) <= float(w_ev["High"].iloc[-2]) and float(w_ev["Low"].iloc[-1]) >= float(w_ev["Low"].iloc[-2])
            w_v10 = float(w_ev["Volume"].tail(10).mean())
            w_vr = float(w3["Volume"].median()) / w_v10 if w_v10 > 0 else 1.0
            intact = wl <= c_now <= wh
            q_3wt = w_sp <= 2.4 and w_br <= 11.0 and intact
            q_sq = w_br <= 8.0 and (w_atr_r <= 0.72 or inside_w) and intact
            if q_3wt or q_sq:
                tag = "3WT+IW" if (q_3wt and inside_w) else ("3WT" if q_3wt else ("Inside Wk" if inside_w else "3W Coil"))
                weekly_obj = {
                    "bars": 3, "close_spread": round(w_sp, 2), "box_range": round(w_br, 2),
                    "atr_ratio": round(w_atr_r, 2), "vol_ratio": round(w_vr, 2), "inside": bool(inside_w),
                    "tag": tag, "start_date": w3["StartDate"].iloc[0].strftime("%Y-%m-%d"),
                    "box_high": round(wh, 2), "box_low": round(wl, 2),
                    "dist_high_pct": round(((c_now - wh) / wh) * 100.0, 2) if wh > 0 else 0.0,
                }

    # C. Monthly Tight (2M / 3M Tight / Inside Month)
    monthly_obj = None
    if len(df) >= 150:
        tmp = df[["High", "Low", "Close", "Volume"]].copy()
        tmp["_ym"], tmp["_dt"] = df.index.to_period("M"), df.index
        m_df = tmp.groupby("_ym", sort=True).agg(
            High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
            Volume=("Volume", "sum"), Days=("Close", "count"), StartDate=("_dt", "first"),
        )
        m_ev = m_df.iloc[:-1] if (len(m_df) >= 7 and int(m_df["Days"].iloc[-1]) < 10) else m_df
        if len(m_ev) >= 6:
            m_rng = ((m_ev["High"] - m_ev["Low"]) / m_ev["Close"].replace(0, np.nan)) * 100.0
            m_adr6 = float(m_rng.tail(6).mean())
            m_atr_r = (float(m_rng.tail(2).mean()) / m_adr6) if m_adr6 > 0 else 1.0
            m3, m2 = m_ev.tail(3), m_ev.tail(2)
            m3_sp, m3_br, m3h, m3l = box_metrics(m3)
            m2_sp, m2_br, m2h, m2l = box_metrics(m2)
            inside_m = float(m_ev["High"].iloc[-1]) <= float(m_ev["High"].iloc[-2]) and float(m_ev["Low"].iloc[-1]) >= float(m_ev["Low"].iloc[-2])
            m_v6 = float(m_ev["Volume"].tail(6).mean())
            m_vr = float(m2["Volume"].median()) / m_v6 if m_v6 > 0 else 1.0
            qm3 = m3_sp <= 4.2 and m3_br <= 16.5 and (m3l <= c_now <= m3h)
            qm2 = m2_sp <= 2.5 and m2_br <= 11.5 and (m_atr_r <= 0.72 or inside_m) and (m2l <= c_now <= m2h)
            if qm3 or qm2:
                sub = m3 if qm3 else m2
                sp, br, mh, ml = (m3_sp, m3_br, m3h, m3l) if qm3 else (m2_sp, m2_br, m2h, m2l)
                tag = "3MT+IM" if (qm3 and inside_m) else ("3M Tight" if qm3 else ("Inside Mo" if inside_m else "2M Tight"))
                monthly_obj = {
                    "bars": 3 if qm3 else 2, "close_spread": round(sp, 2), "box_range": round(br, 2),
                    "atr_ratio": round(m_atr_r, 2), "vol_ratio": round(m_vr, 2), "inside": bool(inside_m),
                    "tag": tag, "start_date": sub["StartDate"].iloc[0].strftime("%Y-%m-%d"),
                    "box_high": round(mh, 2), "box_low": round(ml, 2),
                    "dist_high_pct": round(((c_now - mh) / mh) * 100.0, 2) if mh > 0 else 0.0,
                }

    tfs = [k for k, v in (("DAILY", daily_obj), ("WEEKLY", weekly_obj), ("MONTHLY", monthly_obj)) if v]
    if not tfs:
        return None
    valid = [(key, obj) for key, obj in zip(('DAILY','WEEKLY','MONTHLY'), (daily_obj, weekly_obj, monthly_obj)) if obj]
    primary, p_obj = min(valid, key=lambda pair: pair[1]['box_range'])
    return {
        "symbol": symbol, "name": name, "tfs": tfs, "tf_count": len(tfs), "primary_tf": primary,
        "ltp": round(c_now, 2), "day_chg_pct": latest_day_change(df), "from_52w_high_pct": round(from_52wh, 1),
        "avg_turnover_cr": round(avg_turn, 2),
        "min_close_spread": round(min(x["close_spread"] for x in (daily_obj, weekly_obj, monthly_obj) if x), 2),
        "min_box_range": round(min(x["box_range"] for x in (daily_obj, weekly_obj, monthly_obj) if x), 2),
        "primary_box_high": p_obj["box_high"], "primary_box_low": p_obj["box_low"],
        "daily": daily_obj, "weekly": weekly_obj, "monthly": monthly_obj, "sma50": tail_sma(sma50),
    }


# ---------------- 7. SCREENER.IN SECTOR MAP & LEADERBOARD ----------------
def load_or_fetch_sectors(valid_symbols: set[str]) -> dict[str, dict]:
    """Load sectors from sectors.csv, cached sectors.json, or Screener.in /market/."""
    if os.path.exists("sectors.csv"):
        try:
            df = pd.read_csv("sectors.csv")
            df.columns = df.columns.str.strip().str.upper()
            sc = next((c for c in ("SYMBOL", "NSE CODE", "TICKER") if c in df.columns), df.columns[0])
            ic = next((c for c in ("INDUSTRY", "SECTOR", "SUB-SECTOR", "GROUP") if c in df.columns), df.columns[1])
            sectors: dict[str, dict] = {}
            for _, row in df.iterrows():
                s, ind = str(row[sc]).strip().upper(), str(row[ic]).strip()
                if s in valid_symbols and ind and ind.lower() != "nan":
                    entry = sectors.setdefault(ind, {"url": "", "symbols": []})
                    if s not in entry["symbols"]:
                        entry["symbols"].append(s)
            if sectors:
                print(f"Loaded {len(sectors)} sectors from sectors.csv")
                return sectors
        except Exception as exc:
            print(f"Could not parse sectors.csv: {exc}")

    cache = {"updated_ts": 0, "industries": {}, "fetched_urls": []}
    if os.path.exists(SECTORS_CACHE_FILE):
        try:
            with open(SECTORS_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
            age_d = (time.time() - float(cache.get("updated_ts", 0))) / 86400.0
            if len(cache.get("industries", {})) >= 25 and age_d < SECTORS_CACHE_MAX_DAYS:
                print(f"Loaded {len(cache['industries'])} Screener industries from cache ({age_d:.1f}d old)")
                return cache["industries"]
        except Exception as exc:
            print(f"Cache read error ({SECTORS_CACHE_FILE}): {exc}")

    print("Fetching industry directory from https://www.screener.in/market/ ...")
    sess = requests.Session()
    sess.headers.update({"User-Agent": HEADERS["User-Agent"], "Accept": "text/html,*/*;q=0.8"})
    industries: dict[str, dict] = dict(cache.get("industries", {}))
    fetched_urls: set[str] = set(cache.get("fetched_urls", []))

    try:
        resp = sess.get("https://www.screener.in/market/", timeout=25)
        if resp.status_code != 200:
            print(f"Screener /market/ HTTP {resp.status_code}; using cached ({len(industries)}).")
            return industries
        market_html = resp.text
    except Exception as exc:
        print(f"Screener /market/ error: {exc}; using cached ({len(industries)}).")
        return industries

    row_re = re.compile(r'<tr[^>]*>.*?<a\s+href="(/market/IN[^"]+)"[^>]*>(.*?)</a>.*?<td[^>]*>\s*([\d,]+)\s*</td>', re.S | re.I)
    entries, seen = [], set()
    for path, raw_name, raw_cnt in row_re.findall(market_html):
        if path in seen:
            continue
        seen.add(path)
        name = html.unescape(re.sub(r"<[^>]+>", "", raw_name)).strip()
        cnt = int(raw_cnt.replace(",", "")) if raw_cnt else 0
        if name and cnt >= SCREENER_MIN_COMPANIES:
            entries.append((path, name, cnt))
    if not entries:
        for path, raw_name in re.findall(r'<a\s+href="(/market/IN[^"]+)"[^>]*>(.*?)</a>', market_html, re.I):
            if path not in seen:
                seen.add(path)
                name = html.unescape(re.sub(r"<[^>]+>", "", raw_name)).strip()
                if name:
                    entries.append((path, name, 10))

    comp_re = re.compile(r'href="/company/([^/"?]+)(?:/consolidated)?/"', re.I)
    rate_limited = False
    for path, ind_name, est_cnt in entries:
        if path in fetched_urls and industries.get(ind_name, {}).get("symbols"):
            continue
        full_url = f"https://www.screener.in{path}"
        syms, seen_s = [], set()
        for page in range(1, min(5, max(1, (est_cnt // 50) + 1)) + 1):
            page_html, got_429 = "", False
            for att in range(2):
                try:
                    r = sess.get(f"{full_url}?limit=50&page={page}", timeout=20)
                    if r.status_code == 200:
                        page_html, got_429 = r.text, False
                        break
                    if r.status_code == 429:
                        got_429 = True
                        time.sleep(4.0 * (att + 1))
                    else:
                        break
                except Exception:
                    time.sleep(1.5)
            if not page_html:
                rate_limited = rate_limited or got_429
                break
            for raw_code in comp_re.findall(page_html):
                sym = unquote(raw_code).strip().upper()
                if sym in valid_symbols and sym not in seen_s:
                    seen_s.add(sym)
                    syms.append(sym)
            if f"page={page + 1}" not in page_html:
                break
            time.sleep(SCREENER_REQUEST_DELAY)

        if syms:
            industries[ind_name] = {"url": full_url, "symbols": syms}
            fetched_urls.add(path)
        if rate_limited:
            print("Screener rate limit hit; saving partial sectors.json.")
            break
        time.sleep(SCREENER_REQUEST_DELAY)

    if industries:
        try:
            with open(SECTORS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "updated_ts": 0 if rate_limited else int(time.time()),
                        "industries": industries,
                        "fetched_urls": sorted(fetched_urls),
                    },
                    f,
                    separators=(",", ":"),
                )
        except Exception as exc:
            print(f"Could not save {SECTORS_CACHE_FILE}: {exc}")
    return industries


def extract_stock_snapshot(df: pd.DataFrame, intraday: bool = False) -> tuple[dict | None, dict[int, float]]:
    """Compute current + 1W/2W/3W historical snapshots for sector breadth & rank tracking."""
    if len(df) < 65:
        return None, {}
    cs, hs, vs = (df[k].to_numpy(dtype=float) for k in ("Close", "High", "Volume"))
    n = len(cs)
    avg_t20 = float(np.mean(cs[-20:] * vs[-20:])) / 1e7
    if avg_t20 < SECTOR_MIN_TURNOVER_CR:
        return None, {}

    def snap(end_i: int) -> tuple[dict | None, float | None]:
        if end_i < 55 or cs[end_i] <= 0:
            return None, None
        ce = cs[end_i]
        c1d, c1w, c1m = cs[end_i - 1], cs[max(0, end_i - 5)], cs[max(0, end_i - 21)]
        s50 = float(np.mean(cs[end_i - 49 : end_i + 1]))
        h52 = float(np.max(hs[max(0, end_i - YEAR_DAYS + 1) : end_i + 1]))
        f52 = ((ce / h52) - 1.0) * 100.0 if h52 > 0 else -99.0
        info = {
            "ltp": round(float(ce), 2),
            "ret_1d": round(((ce / c1d) - 1.0) * 100.0, 2) if c1d > 0 else 0.0,
            "ret_1w": round(((ce / c1w) - 1.0) * 100.0, 2) if c1w > 0 else 0.0,
            "ret_1m": round(((ce / c1m) - 1.0) * 100.0, 2) if c1m > 0 else 0.0,
            "above_50": bool(ce > s50),
            "near_52wh": bool(f52 >= -15.0),
            "from_52wh": round(f52, 1),
        }
        return info, compute_rs_raw_arr(cs[: end_i + 1])

    curr, _ = snap(n - 1)
    if curr is None:
        return None, {}
    completed = df.iloc[:-1] if intraday else df
    ranges = (completed['High'].tail(40) / completed['Low'].tail(40).where(lambda low: low > 0) - 1) * 100
    if len(ranges) == 40 and ranges.notna().all():
        curr['adr20'] = float(ranges.iloc[-20:].mean())
        curr['adr_previous20'] = float(ranges.iloc[:20].mean())
    recent = completed.tail(20)
    curr['turnover20_cr'] = float((recent['Close'] * recent['Volume']).mean()) / 1e7
    curr['hist'] = {}
    hist_rs: dict[int, float] = {}
    for w in (1, 2, 3):
        hi, hr = snap(n - 1 - w * 5)
        if hi is not None:
            curr["hist"][w] = hi
            if hr is not None:
                hist_rs[w] = hr
    return curr, hist_rs


def compute_sector_rankings(
    sector_map: dict[str, dict],
    stock_stats: dict[str, dict],
    rs_ratings: dict[str, int],
    rs_hist_raw: dict[int, dict[str, float]],
    symbol_setups: dict[str, list[str]],
    symbol_map: dict[str, str],
) -> list[dict]:
    if not sector_map:
        return []
    hist_rs = {w: percentile_rank_map(rs_hist_raw[w]) for w in (1, 2, 3)}

    def score_group(members: list[str], wk: int):
        snaps = []
        for sym in members:
            st = stock_stats.get(sym)
            if not st:
                continue
            if wk == 0:
                snaps.append((sym, st, rs_ratings.get(sym, 50)))
            elif wk in st["hist"]:
                snaps.append((sym, st["hist"][wk], hist_rs[wk].get(sym, 50)))
        cnt = len(snaps)
        if cnt < SECTOR_MIN_LIQUID_STOCKS:
            return None
        leaders = sum(1 for x in snaps if x[2] >= 80)
        near_hi = sum(1 for x in snaps if x[1]["near_52wh"])
        in_up = sum(1 for x in snaps if x[1]["above_50"])
        med_1d = float(np.median([x[1]["ret_1d"] for x in snaps]))
        med_1w = float(np.median([x[1]["ret_1w"] for x in snaps]))
        med_1m = float(np.median([x[1]["ret_1m"] for x in snaps]))
        avg_rs = float(np.mean([x[2] for x in snaps]))
        ret_comp = max(0.0, min(100.0, ((med_1m + 15.0) / 40.0) * 100.0))
        raw = (leaders / cnt) * 34.0 + (near_hi / cnt) * 24.0 + (in_up / cnt) * 22.0 + ret_comp * 0.12 + avg_rs * 0.08
        sc = raw * min(1.0, 0.84 + 0.16 * (cnt / 8.0))
        return sc, {
            "score": int(round(max(1.0, min(99.0, sc)))), "count": cnt, "leaders_count": leaders,
            "near_52wh_count": near_hi, "uptrend_count": in_up, "uptrend_pct": int(round((in_up / cnt) * 100.0)),
            "ret_1d": round(med_1d, 2), "ret_1w": round(med_1w, 2), "ret_1m": round(med_1m, 2),
            "avg_rs": int(round(avg_rs)), "snaps": snaps,
            "up_today_pct": int(round(sum(1 for x in snaps if x[1]["ret_1d"] > 0) / cnt * 100.0)),
        }

    comparable_market = [st for st in stock_stats.values() if 1 in st['hist']]
    market_return = float(np.median([st['ret_1m'] for st in comparable_market])) if comparable_market else None
    market_previous = float(np.median([st['hist'][1]['ret_1m'] for st in comparable_market])) if comparable_market else None

    def describe_group(snaps):
        stats = [st for _, st, _ in snaps]
        result = {}
        ranges = [st for st in stats if 'adr20' in st]
        if ranges:
            adr = float(np.median([st['adr20'] for st in ranges]))
            previous = float(np.median([st['adr_previous20'] for st in ranges]))
            level = 'High' if adr >= 3 else 'Low'
            trend = 'Improving' if adr > previous * 1.10 else 'Weakening' if adr < previous * 0.90 else 'Stable'
            result.update(adr_pct=round(adr, 2), adr_previous_pct=round(previous, 2), adr_level=level, adr_trend=trend)
        turnover = float(np.median([st['turnover20_cr'] for st in stats]))
        result.update(liquidity_cr=round(turnover, 2), liquidity_level='High' if turnover >= 5 else 'Low')
        comparable = [st for st in stats if 1 in st['hist']]
        if market_return is not None and len(comparable) >= SECTOR_MIN_LIQUID_STOCKS:
            excess = float(np.median([st['ret_1m'] for st in comparable])) - market_return
            previous_excess = float(np.median([st['hist'][1]['ret_1m'] for st in comparable])) - market_previous
            momentum = excess - previous_excess
            if excess >= 0:
                phase = 'Leading' if momentum >= 0 else 'Weakening'
            else:
                phase = 'Improving' if momentum >= 0 else 'Lagging'
            result.update(strength_phase=phase, relative_return_pp=round(excess, 2), relative_momentum_pp=round(momentum, 2))
        return result

    week_ranks, curr_data = {}, {}
    for w in (0, 1, 2, 3):
        scored = [(ind, *res) for ind, info in sector_map.items() if (res := score_group(info.get("symbols", []), w))]
        scored.sort(key=lambda x: (-x[1], -x[2]["ret_1m"], -x[2]["leaders_count"]))
        week_ranks[w] = {item[0]: i + 1 for i, item in enumerate(scored)}
        if w == 0:
            curr_data = {item[0]: item[2] for item in scored}

    out = []
    for ind, m in sorted(curr_data.items(), key=lambda kv: week_ranks[0][kv[0]]):
        r0, r1, r2, r3 = (week_ranks[w].get(ind) for w in (0, 1, 2, 3))
        delta = (r1 - r0) if r1 is not None else 0
        wks = 0
        if r0 <= 7:
            wks = 1 + int(r1 is not None and r1 <= 7)
            if wks == 2 and r2 is not None and r2 <= 7:
                wks = 3 + int(r3 is not None and r3 <= 7)
        tenure = (
            "3+ weeks in Top 7" if wks >= 3 else
            ("2 weeks in Top 7" if wks == 2 else
             ("New in Top 7 this week" if wks == 1 else
              (f"Surging (+{delta} spots)" if delta >= 5 else f"Rank #{r0} of {len(curr_data)}")))
        )
        up_pct = m["uptrend_pct"]
        sup_lvl, sup_txt = (
            ("STRONG", "Strong — broad group uptrend") if up_pct >= 65 else
            (("MODERATE", "Moderate — selective uptrend") if up_pct >= 42 else ("WEAK", "Narrow — few leaders carrying group"))
        )

        snaps_s = sorted(m["snaps"], key=lambda x: (-x[2], -x[1]["ret_1m"]))
        setups_list, leaders_list, all_syms = [], [], []
        for sym, st, rs in snaps_s:
            all_syms.append(sym)
            tags = symbol_setups.get(sym, [])
            entry = {
                "symbol": sym, "name": symbol_map.get(sym, ""), "rs": rs, "ltp": st["ltp"],
                "ret_1d": st["ret_1d"], "ret_1m": st["ret_1m"], "from_52wh": st["from_52wh"], "setups": tags,
            }
            if tags and len(setups_list) < 12:
                setups_list.append(entry)
            if len(leaders_list) < 10:
                leaders_list.append(entry)

        out.append({
            "rank": r0, "prev_rank": r1, "rank_delta": delta, "wks_top7": wks, "tenure": tenure,
            "sector": ind, "screener_url": sector_map[ind].get("url", ""),
            "score": m["score"], "count": m["count"], "leaders_count": m["leaders_count"],
            "near_52wh_count": m["near_52wh_count"], "uptrend_count": m["uptrend_count"],
            "uptrend_pct": up_pct, "support_level": sup_lvl, "support_text": sup_txt,
            "ret_1d": m["ret_1d"], "ret_1w": m["ret_1w"], "ret_1m": m["ret_1m"], "avg_rs": m["avg_rs"],
            "up_today_pct": m["up_today_pct"],
            "group_readings": describe_group(m["snaps"]),
            "setup_count": len(setups_list), "setup_stocks": setups_list, "leaders": leaders_list, "all_symbols": all_syms,
        })
    return out


# ---------------- MAIN PIPELINE ----------------
def scan_upper_circuits(blast_rows, download_limit):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal, InvalidOperation
    import csv
    import zipfile

    # Only download NSE reports for dates that can form a near-20% closing streak.
    candidates = {}
    for row in blast_rows:
        for streak in row['streaks']:
            for first, second in zip(streak, streak[1:]):
                if all(18 <= gain <= 22 for _, gain in (first, second)):
                    for date, _ in (first, second):
                        candidates.setdefault(date, set()).add(row['symbol'])

    try:
        with open('data.json', encoding='utf-8') as source:
            cached = json.load(source).get('double_blast', {}).get('circuit_days', {})
    except (OSError, ValueError):
        cached = {}
    # Bootstrap from NSE reports verified outside the scan runner when its archive requests fail.
    try:
        with open('circuit-history.json', encoding='utf-8') as source:
            cached = {**json.load(source), **cached}
    except FileNotFoundError:
        pass
    reports = {date: cached[date] for date in candidates if date in cached}

    def read_report(date):
        day = datetime.strptime(date, '%Y-%m-%d').strftime('%d%m%y')
        url = f'https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/PR{day}.zip'
        try:
            response = requests.get(url, timeout=(4, 8))
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as report:
                def rows(prefix):
                    name = next(name for name in report.namelist() if name.lower().startswith(prefix) and name.lower().endswith('.csv'))
                    return list(csv.DictReader(io.StringIO(report.read(name).decode('latin-1'))))
                upper = {(r['SYMBOL'].strip(), r['SERIES'].strip()) for r in rows('bh') if r['HIGH/LOW'].strip() == 'H'}
                hits = {}
                for row in rows('pd'):
                    key = (row['SYMBOL'].strip(), row['SERIES'].strip())
                    if key not in upper or row['MKT'].strip() != 'N':
                        continue
                    try:
                        previous = Decimal(row['PREV_CL_PR'].strip())
                        close = Decimal(row['CLOSE_PRICE'].strip())
                        high = Decimal(row['HIGH_PRICE'].strip())
                    except InvalidOperation:
                        continue
                    if previous <= 0 or close != high:
                        continue
                    gain = 100 * (close / previous - 1)
                    # Historical tick rounding can put the recorded limit below 20%.
                    if 18 <= gain <= 22 and abs(close - previous * Decimal('1.20')) <= Decimal('0.05'):
                        hits[key[0]] = round(float(gain), 4)
                return date, hits
        except (requests.RequestException, OSError, zipfile.BadZipFile, StopIteration, KeyError):
            return date, None

    missing = sorted(set(candidates) - reports.keys(), reverse=True)
    to_fetch = missing[:download_limit]
    if to_fetch:
        print(f'Checking {len(to_fetch)} NSE reports ({len(missing)} pending)', flush=True)
        with ThreadPoolExecutor(max_workers=10) as pool:
            for date, hits in pool.map(read_report, to_fetch):
                if hits is not None:
                    reports[date] = hits
        print(f'NSE reports verified: {len(reports)} / {len(candidates)}', flush=True)

    circuit_rows = []
    for row in blast_rows:
        symbol = row['symbol']
        streaks = []
        for blast in row['streaks']:
            streak = []
            for date, gain in blast:
                confirmed = reports.get(date, {}).get(symbol) if 18 <= gain <= 22 else None
                if confirmed is not None:
                    streak.append([date, confirmed])
                else:
                    if len(streak) >= 2:
                        streaks.append(streak)
                    streak = []
            if len(streak) >= 2:
                streaks.append(streak)
        if streaks:
            circuit_rows.append(dict(symbol=symbol, name=row['name'], streaks=streaks))
    return circuit_rows, reports, len(candidates) - len(reports)


def main():
    import sys
    from collections import Counter
    ist = timezone(timedelta(hours=5, minutes=30))
    now = datetime.now(ist)
    live = '--intraday' in sys.argv
    cutoff = pd.Timestamp(now - timedelta(minutes=15)).floor('5min')
    today = cutoff.tz_localize(None).normalize()
    ends = Counter()
    shakes = []
    breakouts = []
    breadth_frames = {}
    blast_sessions = set()
    blast_candidates = {}
    blast_covered = {}
    blast_start = pd.Timestamp('2020-01-01')
    last_complete_day = now.date()
    if now.hour * 60 + now.minute < 930:
        last_complete_day -= timedelta(days=1)
    blast_end = pd.Timestamp(last_complete_day)
    if live and (now.weekday() >= 5 or not 575 <= now.hour * 60 + now.minute <= 950):
        print('Outside delayed session, skipping late trigger')
        return
    symbol_map = fetch_nse_symbols()
    for _members in CUSTOM_SECTORS.values():
        for _sym, _nm in _members.items():
            symbol_map.setdefault(_sym, _nm)
    symbols = list(symbol_map.keys())

    vf_res, vcp_cand, htf_res, ep_res, hr_cand, tr_cand, bp_cand = [], [], [], [], [], [], []
    rs_scores: dict[str, float] = {}
    period_ret: dict[str, dict[str, float]] = {k: {} for k in RS_PERIODS}
    rs_hist_raw: dict[int, dict[str, float]] = {1: {}, 2: {}, 3: {}}
    stock_stats: dict[str, dict] = {}
    bars_map: dict[str, list] = {}

    total_b = (len(symbols) - 1) // BATCH_SIZE + 1
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        yfts = [f"{s}.NS" for s in batch]
        print(f"Batch {i // BATCH_SIZE + 1}/{total_b} ({len(batch)} stocks)...")
        try:
            data = yf.download(yfts, start="1980-01-01", end=(now.date()+timedelta(days=1)).isoformat(), interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
        except Exception as exc:
            print(f"Batch failed: {exc}")
            time.sleep(SLEEP_BETWEEN_BATCHES * 2)
            continue
        if data.empty:
            continue

        if live:
            ticks = yf.download(yfts, period='1d', interval='5m', group_by='ticker',
                                auto_adjust=True, ignore_tz=False, threads=True, progress=False)
            if ticks.empty:
                continue
            ticks.index = ticks.index.tz_convert('Asia/Kolkata')
            ticks = ticks[(ticks.index >= cutoff.normalize() + pd.Timedelta(hours=9, minutes=15)) &
                          (ticks.index + pd.Timedelta(minutes=5) <= cutoff)].between_time('09:15','15:25')
        multi = isinstance(data.columns, pd.MultiIndex)
        lvl0 = set(data.columns.get_level_values(0)) if multi else set()
        for sym, yft in zip(batch, yfts):
            try:
                if multi and yft not in lvl0:
                    continue
                df_sym = (data[yft] if multi else data).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                df_sym = df_sym[df_sym["Volume"] > 0]
                df_sym = df_sym[~df_sym.index.duplicated(keep="last")].sort_index()
                if df_sym.empty:
                    continue
                if getattr(df_sym.index, "tz", None) is not None:
                    df_sym.index = df_sym.index.tz_localize(None)

                # Use completed adjusted daily closes before intraday and other scan filters.
                history = df_sym.loc['2019-12-01':blast_end, 'Close']
                if len(history) >= 3:
                    blast_sessions.update(history.index)
                    returns = history.pct_change(fill_method=None)
                    eligible = (returns.index >= blast_start) & (returns.to_numpy() >= 0.12 - 1e-10)
                    if (returns.index[2:] >= blast_start).any():
                        blast_covered[sym] = history.index[-1]
                    if eligible.any():
                        blast_candidates[sym] = [(history.index[j-1], history.index[j], float(returns.iloc[j]))
                                                for j in np.flatnonzero(eligible)]

                if live:
                    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                    if isinstance(ticks.columns, pd.MultiIndex) and yft not in ticks.columns.get_level_values(0):
                        continue
                    bars = (ticks[yft] if isinstance(ticks.columns, pd.MultiIndex) else ticks)[cols].dropna().sort_index()
                    if bars.empty or bars.Volume.sum() <= 0:
                        continue
                    end = bars.index[-1] + pd.Timedelta(minutes=5)
                    if end != min(cutoff, cutoff.normalize() + pd.Timedelta(hours=15, minutes=30)):
                        continue
                    df_sym = df_sym.loc[df_sym.index < today].copy()
                    df_sym.loc[today, cols] = [bars.Open.iloc[0], bars.High.max(), bars.Low.min(), bars.Close.iloc[-1], bars.Volume.sum()]
                else:
                    end = df_sym.index[-1].normalize().tz_localize('Asia/Kolkata') + pd.Timedelta(hours=15, minutes=30)
                ends[end] += 1
                breadth_frames[sym] = (float((df_sym.Close.tail(20)*df_sym.Volume.tail(20)).mean()), df_sym[['High','Low','Close']].tail(1520).copy())
                rs_raw = compute_rs_raw_arr(df_sym["Close"].to_numpy(dtype=float))
                if rs_raw is not None:
                    rs_scores[sym] = rs_raw
                closes = df_sym["Close"].to_numpy(dtype=float)
                for key, days in RS_PERIODS.items():
                    if len(closes) > days and closes[-1 - days] > 0:
                        period_ret[key][sym] = float(closes[-1] / closes[-1 - days] - 1.0)

                snap, h_rs = extract_stock_snapshot(df_sym, intraday=live)
                if snap is not None:
                    stock_stats[sym] = snap
                    for wk, val in h_rs.items():
                        rs_hist_raw[wk][sym] = val

                cname = symbol_map.get(sym, "")
                hit, n_bars = False, 0
                highs = df_sym.High.to_numpy(dtype=float)
                px = float(closes[-1])
                setups = {}
                def record_break(key, start, stop, event):
                    j = start + int(np.argmax(highs[start:stop]))
                    pivot = float(highs[j])
                    if pivot > 0:
                        setups[key] = dict(level=pivot, distance=100*(px/pivot-1), origin=df_sym.index[j].date().isoformat(), event=event)
                n = len(highs)-1
                day = end.date().isoformat()
                if n >= 1 and px > highs[:n].max():
                    record_break('sky',0,n,day)
                # Keep breakouts from the latest five completed sessions if price still holds above the level.
                for event_idx in range(n, max(0, n-5), -1):
                    if event_idx < 1 or px <= closes[event_idx-1]:
                        continue
                    prior_closes = closes[:event_idx]
                    peak_idx = int(np.argmax(prior_closes))
                    level = float(prior_closes[peak_idx])
                    if closes[event_idx] <= level or level <= 0:
                        continue
                    origin = pd.Timestamp(df_sym.index[peak_idx].date())
                    event_date = pd.Timestamp(df_sym.index[event_idx].date())
                    months = (event_date.year-origin.year)*12 + event_date.month-origin.month
                    if origin + pd.DateOffset(months=months) > event_date:
                        months -= 1
                    if months >= 18:
                        setups['multi'] = dict(level=level, distance=100*(px/level-1),
                                               origin=origin.date().isoformat(),
                                               event=event_date.date().isoformat(), ageMonths=int(months))
                        break
                if n >= 60:
                    resistance = highs[n-60:n].max()
                    if resistance*.98 <= px <= resistance:
                        record_break('near',n-60,n,None)
                    for j in range(n-1,max(59,n-21),-1):
                        pivot = highs[j-60:j].max()
                        if closes[j] > pivot and closes[j:n].min() >= pivot and px > pivot and pivot*.99 <= float(df_sym.Low.iloc[-1]) <= pivot*1.01 and closes[n-1] > float(df_sym.Low.iloc[-1]):
                            record_break('test',j-60,j,df_sym.index[j].date().isoformat())
                            break
                if setups:
                    hit = True
                    avg = float(df_sym.Volume.iloc[max(0,n-20):n].mean())
                    breakouts.append(dict(symbol=sym,name=cname,ltp=px,day=day,setups=setups,volx=float(df_sym.Volume.iloc[-1])/avg if avg>0 else None))
                series = df_sym['Close']
                low = float(df_sym.Low.iloc[-1])
                levels = {}
                for span in (10, 21, 50, 150):
                    if len(series) <= span:
                        continue
                    ma = series.rolling(span).mean() if span == 150 else series.ewm(span=span, adjust=False, min_periods=span).mean()
                    level = float(ma.iloc[-1])
                    if closes[-2] > ma.iloc[-2] and low < level < closes[-1]:
                        levels[str(span)] = dict(level=level, dip=100*(1-low/level), reclaim=100*(closes[-1]/level-1),
                            line=[round(float(x),4) if pd.notna(x) else None for x in ma.tail(CHART_DAYS)])
                if levels:
                    hit = True
                    shakes.append(dict(symbol=sym, name=cname, ltp=float(closes[-1]), low=low, levels=levels, day=end.isoformat()[:10]))
                for fn, bucket in (
                    (analyze_volume_footprint, vf_res),
                    (analyze_vcp, vcp_cand),
                    (analyze_htf, htf_res),
                    (analyze_ep, ep_res),
                    (analyze_horizontal_resistance, hr_cand),
                    (analyze_tight_range, tr_cand),
                    (analyze_burst_power, bp_cand),
                ):
                    m = fn(sym, cname, df_sym, partial=live) if fn is analyze_vcp else fn(sym, cname, df_sym)
                    if m:
                        bucket.append(m)
                        hit = True
                        if fn is analyze_vcp:
                            n_bars = m["base_days"] + 40
                if hit:
                    bars_map[sym] = build_bars(df_sym, n_bars)
            except Exception:
                continue
        time.sleep(SLEEP_BETWEEN_BATCHES)

    rs_ratings = percentile_rank_map(rs_scores)
    period_rs = {k: percentile_rank_map(v) for k, v in period_ret.items()}
    sector_map = load_or_fetch_sectors(set(symbols))
    sym_to_sec = {s: ind for ind, info in sector_map.items() for s in info.get("symbols", [])}
    for cust_name, members in CUSTOM_SECTORS.items():
        syms = [m for m in members if m in symbol_map]
        sector_map[cust_name] = {"url": "", "symbols": syms}
        for m in syms:
            sym_to_sec.setdefault(m, cust_name)  # keep a stock's Screener industry label if it has one
        print(f"Custom sector '{cust_name}': {len(syms)} symbols")

    def enrich(rows: list[dict], min_rs: int = 0) -> list[dict]:
        kept = []
        for r in rows:
            rs = rs_ratings.get(r["symbol"], 50 if min_rs == 0 else 0)
            # keep it if ANY RS period passes; the page then filters by the period you pick
            best_rs = max([rs] + [v.get(r["symbol"]) or 0 for v in period_rs.values()])
            if best_rs >= min_rs:
                r["rs_rating"] = rs
                r["rs_p"] = {k: v.get(r["symbol"]) for k, v in period_rs.items()}
                r["sector"] = sym_to_sec.get(r["symbol"], "")
                kept.append(r)
        return kept

    vf_res = enrich(vf_res)
    vf_res.sort(key=lambda r: (-r["rs_rating"], r["days_ago"], -r["turnover_cr"]))

    st_rank = {"BREAKOUT": 0, "PIVOT_READY": 1, "FORMING": 2}
    vcp_res = [r for r in enrich(vcp_cand) if rs_ratings.get(r["symbol"], 0) >= VCP_MIN_RS]
    grade_rank = {'Textbook': 0, 'Classic': 1, 'Developing': 2}
    vcp_res.sort(key=lambda r: (st_rank[r["status"]], grade_rank[r['vcp_grade']], -r["rs_rating"], r["final_depth"]))

    htf_res = enrich(htf_res)
    htf_res.sort(key=lambda r: (st_rank[r["status"]], 0 if r.get("textbook") else 1, -r["pole_gain_pct"]))

    ep_rank = {"FRESH_EP": 0, "HOLDING_EP": 1, "EXTENDED_EP": 2}
    ep_res = enrich(ep_res)
    ep_res.sort(key=lambda r: (ep_rank[r["status"]], r["days_ago"], -r["ep_vol_mult"]))

    hr_rank = {"MULTIYEAR_BREAKOUT": 0, "TRENDLINE_BREAK": 1, "NEAR_MULTIYEAR": 2, "NEAR_TRENDLINE": 3, "BREAKOUT": 4, "AT_RESISTANCE": 5, "APPROACHING": 6}
    hr_res = enrich(hr_cand, HR_MIN_RS)
    hr_res.sort(key=lambda r: (hr_rank[r["status"]], -r["touches"], -r["rs_rating"]))

    tr_res = enrich(tr_cand, TR_MIN_RS)
    tr_res.sort(key=lambda r: (-r["tf_count"], -r["rs_rating"], r["min_close_spread"]))

    bp_res = enrich(bp_cand)
    bp_res.sort(key=lambda r: (-r["bp_power"], -r["c19"], -r["rs_rating"]))
    bp_res = bp_res[:BP_MAX_RESULTS]

    sym_setups: dict[str, list[str]] = {}
    for lbl, grp in (("VCP", vcp_res), ("HTF", htf_res), ("EP", ep_res), ("HR", hr_res), ("TR", tr_res)):
        floor = {"VCP": VCP_MIN_RS, "HR": HR_MIN_RS, "TR": TR_MIN_RS}.get(lbl, 0)
        for r in grp:
            if r["rs_rating"] < floor:
                continue
            sym_setups.setdefault(r["symbol"], []).append(lbl)

    sec_res = compute_sector_rankings(sector_map, stock_stats, rs_ratings, rs_hist_raw, sym_setups, symbol_map)
    qualifying = [d for d,n in ends.items() if n >= len(symbols)*0.6]
    if not qualifying:
        raise RuntimeError('No session has sufficient coverage')
    latest = max(qualifying)
    print('Session coverage:',ends.most_common(4))
    shakes = enrich([r for r in shakes if r["symbol"] in bars_map and r["day"] == latest.date().isoformat()])
    breakouts = enrich([r for r in breakouts if r['symbol'] in bars_map and r['day']==latest.date().isoformat()])
    print('Breakout matches', {k:sum(k in r['setups'] for r in breakouts) for k in ('sky','multi','test','near')})
    active = {r["symbol"] for grp in (breakouts, shakes, vf_res, vcp_res, htf_res, ep_res, hr_res, tr_res, bp_res) for r in grp}
    bars_map = {k: v for k, v in bars_map.items() if k in active}

    ist = timezone(timedelta(hours=5, minutes=30))
    if not ends or sum(ends.values()) < len(symbols) * 0.6 or len(rs_scores) < len(symbols) * 0.5:
        raise RuntimeError('Insufficient market coverage, keeping last published scan')

    if '--strict' in sys.argv and (latest.date() < now.date() or ends[latest] < len(symbols)*0.6):
        sys.exit(3)
    from pathlib import Path
    caps = {}
    for sym in active:
        try:
            record = json.loads((Path('fund') / (sym + '.json')).read_text(encoding='utf-8'))
            caps[sym] = next((v for k,v in record.get('ratios_top', []) if 'market cap' in k.lower()), None)
        except (OSError, ValueError, TypeError):
            continue
    def breadth_snapshot():
        date = latest.date().isoformat()
        members = sorted((sym for sym, (turn, frame) in breadth_frames.items() if frame.index[-1].date().isoformat() == date and len(frame)>=2), key=lambda sym: -breadth_frames[sym][0])
        if len(members)<len(symbols)*0.6:
            raise RuntimeError('Insufficient breadth coverage')
        groups = [[], []]
        stocks = []
        for i, sym in enumerate(members):
            turn, f = breadth_frames[sym]
            c,h,l = f.Close,f.High,f.Low
            columns = [c.notna()]
            for n in (20,60,120,252):
                columns += [h > h.shift().rolling(n).max(), l < l.shift().rolling(n).min()]
            change = c.pct_change(20)
            columns += [change >= .25, change <= -.25, c > c.rolling(50).mean(), c.rolling(50).mean().notna()]
            daily = c.pct_change().round(8)
            for threshold in (.04, .045):
                columns += [daily >= threshold, daily <= -threshold]
            for exponential in (False, True):
                for window in (10,20,50,200):
                    avg = c.ewm(span=window,adjust=False,min_periods=window).mean() if exponential else c.rolling(window).mean()
                    columns += [c > avg, c < avg, avg.notna()]
            a = pd.concat(columns,axis=1,ignore_index=True).tail(1250).astype('int8')
            groups[int(i>=1000)].append(a)
            stocks.append([sym, sym_to_sec.get(sym) or 'Other', rs_ratings.get(sym), int(sum(int(x)<<j for j,x in enumerate(a.iloc[-1,1:9]))), round(100*(1-float(c.iloc[-1])/float(h.tail(252).max())),2) if len(f)>=252 else None, [round(float(x),4) for x in c.tail(253)]])
        def totals(parts):
            if not parts: return pd.DataFrame()
            return pd.concat(parts).groupby(level=0).sum()
        first = totals(groups[0]); rest = totals(groups[1])
        def history(frame):
            rows = frame[frame[0]>=max(1,len(members[:1000])//30)].tail(1250)
            return [[d.date().isoformat(), *map(int,vals)] for d,vals in zip(rows.index,rows.to_numpy())]
        tickers = []
        nifty_changes = {}
        for name, ticker in [('Nifty 50','^NSEI'),('Midcap','NIFTY_MIDCAP_100.NS'),('Smallcap','NIFTY_SMLCAP_100.NS'),('India VIX','^INDIAVIX')]:
            try:
                prices = yf.Ticker(ticker).history(period='10y' if ticker=='^NSEI' else '1y',timeout=8).Close.dropna()
                if ticker=='^NSEI':
                    nifty_changes = {d.date().isoformat():round(float(v)*100,2) for d,v in prices.pct_change().dropna().tail(1260).items() if d.date().isoformat()<=date and not (live and d.date().isoformat()==date)}
                if prices.index[-1].date().isoformat()==date and len(prices)>1:
                    tickers.append([name,round(float(prices.iloc[-1]),2),round(float(prices.pct_change().iloc[-1])*100,2)])
            except Exception:
                pass
        return dict(nifty_changes=nifty_changes, stocks=stocks, liquid=history(first), full=history(first.add(rest,fill_value=0) if len(rest) else first), indices=tickers)
    try:
        breadth = breadth_snapshot()
    except Exception as exc:
        print('Breadth failed:', repr(exc))
        raise
    completed_through = min(latest.tz_localize(None).normalize(), blast_end)
    session_numbers = {date: i for i, date in enumerate(sorted(blast_sessions))}
    double_blast = []
    for symbol, candidates in sorted(blast_candidates.items()):
        streaks = []
        streak = []
        for previous, date, daily_gain in candidates:
            if date > completed_through:
                break
            session = session_numbers[date]
            if session_numbers[previous] != session - 1 or (streak and streak[-1][0] != session - 1):
                if len(streak) >= 2:
                    streaks.append([row[1:] for row in streak])
                streak = []
            if session_numbers[previous] == session - 1:
                streak.append((session, date.date().isoformat(), round(daily_gain * 100, 4)))
        if len(streak) >= 2:
            streaks.append([row[1:] for row in streak])
        if streaks:
            double_blast.append(dict(symbol=symbol, name=symbol_map[symbol], streaks=streaks))

    circuit_rows, circuit_days, missing_circuit_days = scan_upper_circuits(double_blast, download_limit=0 if live else 20)
    payload = {
        'double_blast': dict(rows=double_blast, upper_circuit_rows=circuit_rows,
                             circuit_days=circuit_days, missing_circuit_days=missing_circuit_days, covered=sum(end >= blast_start for end in blast_covered.values()),
                             as_of=completed_through.date().isoformat()),
        'breadth': breadth,
        'market_caps': caps, 'shake_results': shakes, 'breakout_results': breakouts,
        'revision': datetime.now(ist).isoformat(),
        'bar_end': latest.isoformat(), 'coverage': ends[latest], 'intraday': live,
        "updated_at": datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST"),
        "scanned_count": sum(ends.values()), "universe_count": len(symbols),
        "rs_universe_count": len(rs_scores),
        "match_count": len(vf_res),
        "vcp_model": "minervini-1", "vcp_grades": True, "vcp_count": len(vcp_res),
        "htf_grades": True, "htf_count": len(htf_res),
        "ep_count": len(ep_res),
        "hr_count": len(hr_res),
        "tr_count": len(tr_res),
        "bp_count": len(bp_res),
        "bp_asof": datetime.now(ist).strftime("%Y-%m-%d"),
        "sector_count": len(sec_res),
        "rs_min": {"VCP": VCP_MIN_RS, "HR": HR_MIN_RS, "TR": TR_MIN_RS},
        "bars_map": bars_map,
        "results": vf_res,
        "vcp_results": vcp_res,
        "htf_results": htf_res,
        "ep_results": ep_res,
        "hr_results": hr_res,
        "tr_results": tr_res,
        "bp_results": bp_res,
        "sector_results": sec_res,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    with open('scan-status.json', 'w', encoding='utf-8') as status:
        json.dump({k: payload[k] for k in ('revision', 'bar_end', 'coverage', 'intraday')}, status)
    print(f"Done. VF:{len(vf_res)} VCP:{len(vcp_res)} HTF:{len(htf_res)} EP:{len(ep_res)} HR:{len(hr_res)} TR:{len(tr_res)} BP:{len(bp_res)} SEC:{len(sec_res)}")


def backfill_upper_circuits():
    from pathlib import Path

    path = Path('data.json')
    payload = json.loads(path.read_text(encoding='utf-8'))
    blast = payload['double_blast']
    rows, reports, missing = scan_upper_circuits(blast['rows'], download_limit=24 if Path('circuit-history.json').is_file() else None)
    if not reports and missing:
        raise RuntimeError('NSE archives did not return any candidate reports')
    blast.update(upper_circuit_rows=rows, circuit_days=reports, missing_circuit_days=missing)
    ist = timezone(timedelta(hours=5, minutes=30))
    payload['revision'] = datetime.now(ist).isoformat()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    temporary.replace(path)
    with open('scan-status.json', 'w', encoding='utf-8') as status:
        json.dump({key: payload[key] for key in ('revision', 'bar_end', 'coverage', 'intraday')}, status)
    print(f'Upper circuit: {len(rows)} matching stocks, {missing} candidate reports pending')


if __name__ == "__main__":
    import sys

    if '--circuit-backfill' in sys.argv:
        backfill_upper_circuits()
    else:
        main()
