"""
NSE 7-in-1 Market Tape Scanner
==============================
Scans NSE EQ equities via Yahoo Finance and generates `data.json` for `index.html`.
Includes:
  1. Volume Footprint (HVE / HV52W / HVQ within last 21 trading days)
  2. VCP (Stage 2 Trend Template + Progressive Price/Volume Contractions)
  3. High Tight Flag (Explosive >=75% pole + tight <=25% flag + volume dry-up)
  4. Pradeep Bonde's Episodic Pivot (Catalyst expansion + huge vol + holding low)
  5. Horizontal Resistance (Multi-touch flat-top ceiling + ascending pressure)
  6. Tight Range (Daily ID/NR7, Weekly 3WT/Coil, Monthly 2M/3M Tight)
  7. Top Sectors (Screener.in industry map + composite strength, breadth, setups & weekly rank history)

Also computes a true universe-wide 1-99 Relative Strength (RS) Rating across all
scanned NSE equities and deduplicates OHLCV chart bars into a shared `bars_map`.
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
# 1. Volume Footprint settings
LOOKBACK_WINDOW = 21       # Trading days to look for a volume footprint
QUARTER_DAYS = 63          # ~1 quarter of trading days
YEAR_DAYS = 252            # ~52 weeks of trading days
MIN_HISTORY_DAYS = 65      # Minimum history for Volume Footprint
MIN_TURNOVER_CR = 1.0      # Minimum turnover (₹ Crores)

# 2. VCP settings
VCP_MIN_RS = 70
VCP_MIN_BASE_DAYS = 13     # ~2.5-3 weeks minimum base
VCP_MAX_BASE_DAYS = 90     # Up to ~18 weeks macro base
VCP_MIN_PRIOR_GAIN = 25.0
VCP_MIN_TURNOVER_CR = 1.0

# 3. High Tight Flag (HTF) settings
HTF_MIN_POLE_GAIN = 75.0   # >= 75% surge in 10-48d (100%+ flagged as TEXTBOOK)
HTF_MAX_FLAG_DEPTH = 25.0  # Shallow flag pullback <= 25%
HTF_MIN_FLAG_DAYS = 8      # ~1.5-2 weeks min consolidation
HTF_MAX_FLAG_DAYS = 35     # ~7 weeks max consolidation
HTF_MIN_TURNOVER_CR = 1.0

# 4. Pradeep Bonde Episodic Pivot (EP) settings
EP_LOOKBACK_DAYS = 21      # Recent EP catalyst within last 21 trading days
EP_MIN_GAIN_PCT = 9.0      # >= 9% single-day expansion (or >= 4% gap + >= 6.5% close gain)
EP_MIN_GAP_PCT = 4.0
EP_MIN_VOL_MULT = 2.8      # >= 2.8x 50-day avg volume
EP_MIN_TURNOVER_CR = 3.0   # Institutional liquidity on EP day

# 5. Horizontal Resistance settings
HR_LOOKBACK_DAYS = 140     # ~6.5 months ceiling detection window
HR_BAND_PCT = 0.022        # ±2.2% horizontal ceiling zone
HR_MIN_TOUCHES = 2         # Minimum 2 distinct swing highs on the wall
HR_MIN_RS = 60
HR_MIN_TURNOVER_CR = 1.0

# 6. Tight Range (Daily / Weekly / Monthly) settings
TR_MIN_RS = 60             # Focus on constructive stocks (filter higher in UI)
TR_MIN_TURNOVER_CR = 1.0

# 7. Top Sectors (Screener.in /market/) settings
SECTORS_CACHE_FILE = "sectors.json"
SECTORS_CACHE_MAX_DAYS = 30
SECTOR_MIN_LIQUID_STOCKS = 3   # Minimum liquid NSE stocks to rank an industry
SECTOR_MIN_TURNOVER_CR = 0.5   # Filter out illiquid micro-caps from sector averages
SCREENER_MIN_COMPANIES = 4     # Skip 1-3 company micro-buckets when scraping /market/
SCREENER_REQUEST_DELAY = 0.45  # Polite delay between Screener.in pages

# General settings
CHART_DAYS = 180           # ~8.5 months of daily bars (covers 3M tight + prior trend)
BATCH_SIZE = 50
SLEEP_BETWEEN_BATCHES = 1.5
# -----------------------------------------------

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}


def parse_symbol_df(df: pd.DataFrame) -> dict[str, str]:
    """Parse NSE equity CSV into a sorted {SYMBOL: Company Name} dictionary."""
    df.columns = df.columns.str.strip().str.upper()
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
    sym_col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[0]
    name_col = None
    for candidate in ("NAME OF COMPANY", "COMPANY NAME", "NAME"):
        if candidate in df.columns:
            name_col = candidate
            break

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip()
        if not sym or sym.lower() == "nan":
            continue
        name = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else ""
        mapping[sym] = name
    return dict(sorted(mapping.items()))


def fetch_nse_symbols() -> dict[str, str]:
    """Return {SYMBOL: Company Name} from local symbols.csv, NSE EQUITY_L.csv, or Nifty 500."""
    if os.path.exists("symbols.csv"):
        df = pd.read_csv("symbols.csv")
        return parse_symbol_df(df)

    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    ]
    for url in urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200 and len(resp.text) > 1000:
                df = pd.read_csv(io.StringIO(resp.text))
                mapping = parse_symbol_df(df)
                if mapping:
                    print(f"Loaded {len(mapping)} symbols from {url}")
                    return mapping
        except Exception as exc:
            print(f"Could not fetch {url}: {exc}")

    raise RuntimeError(
        "Failed to fetch NSE symbol list. Upload EQUITY_L.csv as symbols.csv in the repo root."
    )


def compute_rs_raw(df: pd.DataFrame) -> float | None:
    """Weighted multi-quarter performance score (40% 3M, 20% 6M, 20% 9M, 20% 12M)."""
    closes = df["Close"].dropna()
    n = len(closes)
    if n < QUARTER_DAYS:
        return None
    latest = float(closes.iloc[-1])
    if latest <= 0:
        return None

    lookbacks = [(63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20)]
    weighted_sum = 0.0
    weight_total = 0.0
    for days, weight in lookbacks:
        if n > days:
            past = float(closes.iloc[-1 - days])
            if past > 0:
                weighted_sum += ((latest / past) - 1.0) * weight
                weight_total += weight

    if weight_total == 0:
        return None
    return weighted_sum / weight_total


def build_bars(df: pd.DataFrame) -> list[list]:
    """Serialize the last CHART_DAYS of OHLCV bars as compact arrays for JSON storage."""
    chart_df = df.tail(CHART_DAYS)
    bars = []
    for idx, row in chart_df.iterrows():
        o = round(float(row["Open"]), 2)
        h = round(float(row["High"]), 2)
        l = round(float(row["Low"]), 2)
        c = round(float(row["Close"]), 2)
        h = max(o, h, c)
        l = min(o, l, c)
        bars.append([idx.strftime("%Y-%m-%d"), o, h, l, c, int(row["Volume"])])
    return bars


def latest_day_change(df: pd.DataFrame) -> float:
    """Return latest daily percentage change."""
    if len(df) < 2:
        return 0.0
    c_now = float(df["Close"].iloc[-1])
    c_prev = float(df["Close"].iloc[-2])
    return round(((c_now - c_prev) / c_prev) * 100.0, 2) if c_prev > 0 else 0.0


# =========================================================
# 1. VOLUME FOOTPRINT SCANNER
# =========================================================
def analyze_volume_footprint(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """Flag stocks whose peak volume in the last 21 days is HVE, HV52W, or HVQ."""
    if len(df) < MIN_HISTORY_DAYS:
        return None

    recent = df.tail(LOOKBACK_WINDOW)
    peak_idx = recent["Volume"].idxmax()
    peak_vol = float(recent.loc[peak_idx, "Volume"])

    max_ever = float(df["Volume"].max())
    max_52w = float(df.tail(YEAR_DAYS)["Volume"].max())
    max_qtr = float(df.tail(QUARTER_DAYS)["Volume"].max())

    is_hve = peak_vol >= max_ever
    is_hv52w = len(df) >= YEAR_DAYS and peak_vol >= max_52w
    is_hvq = peak_vol >= max_qtr

    if is_hve:
        tier = "HVE"
    elif is_hv52w:
        tier = "HV52W"
    elif is_hvq:
        tier = "HVQ"
    else:
        return None

    peak_pos = int(df.index.get_loc(peak_idx))
    peak_open = float(df["Open"].iloc[peak_pos])
    peak_close = float(df["Close"].iloc[peak_pos])
    prev_close = float(df["Close"].iloc[peak_pos - 1]) if peak_pos > 0 else peak_open
    latest_close = float(df["Close"].iloc[-1])

    turnover_cr = (peak_vol * peak_close) / 1e7
    if turnover_cr < MIN_TURNOVER_CR:
        return None

    avg_vol_50 = float(df["Volume"].tail(50).mean())
    vol_multiple = round(peak_vol / avg_vol_50, 2) if avg_vol_50 > 0 else 0.0
    day_chg_pct = round(((peak_close - prev_close) / prev_close) * 100, 2) if prev_close > 0 else 0.0
    dist_from_event_pct = round(((latest_close - peak_close) / peak_close) * 100, 2) if peak_close > 0 else 0.0
    days_ago = int(len(df) - 1 - peak_pos)
    history_yrs = round(len(df) / 252.0, 1)

    return {
        "symbol": symbol,
        "name": company_name,
        "tier": tier,
        "event_date": peak_idx.strftime("%Y-%m-%d"),
        "days_ago": days_ago,
        "candle": "GREEN" if peak_close >= peak_open else "RED",
        "day_chg_pct": day_chg_pct,
        "event_close": round(peak_close, 2),
        "ltp": round(latest_close, 2),
        "dist_pct": dist_from_event_pct,
        "volume": int(peak_vol),
        "vol_mult": vol_multiple,
        "turnover_cr": round(turnover_cr, 2),
        "history_yrs": history_yrs,
    }


# =========================================================
# 2. VCP SCANNER
# =========================================================
def extract_contractions(highs: np.ndarray, lows: np.ndarray, rev: float) -> list[tuple[int, int]]:
    """Extract sequential (peak_idx, trough_idx) pullbacks inside a consolidation base."""
    n = len(highs)
    mode = "DOWN"
    curr_p = 0
    curr_t = 0
    min_l = lows[0]
    max_h = highs[0]
    raw: list[list[int]] = []

    for i in range(1, n):
        if mode == "DOWN":
            if lows[i] <= min_l:
                min_l = lows[i]
                curr_t = i
            elif highs[i] >= min_l * (1.0 + rev):
                if curr_t > curr_p:
                    raw.append([curr_p, curr_t])
                mode = "UP"
                max_h = highs[i]
                curr_p = i
        else:
            if highs[i] >= max_h:
                max_h = highs[i]
                curr_p = i
            elif lows[i] <= max_h * (1.0 - max(0.015, rev * 0.68)):
                mode = "DOWN"
                min_l = lows[i]
                curr_t = i

    if mode == "DOWN" and curr_t > curr_p:
        raw.append([curr_p, curr_t])
    elif mode == "UP" and curr_p < n - 1:
        tail_rel = int(np.argmin(lows[curr_p + 1 :]))
        tail_t = curr_p + 1 + tail_rel
        if highs[curr_p] > 0 and (highs[curr_p] - lows[tail_t]) / highs[curr_p] >= 0.014:
            raw.append([curr_p, tail_t])

    # Merge minor noise bounces (< 42% recovery) inside a single downward leg
    merged: list[list[int]] = []
    for p, t in raw:
        if merged:
            prev_p, prev_t = merged[-1]
            drop = highs[prev_p] - lows[prev_t]
            rec = (highs[p] - lows[prev_t]) / drop if drop > 0 else 0.0
            if lows[t] <= lows[prev_t] and rec < 0.42 and highs[p] < highs[prev_p]:
                merged[-1][1] = t
                continue
        merged.append([p, t])

    return [(p, t) for p, t in merged]


def analyze_vcp(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """Detect Stage 2 VCP setups with progressive contractions & right-side volume dry-up."""
    if len(df) < 225:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    sma50 = close.rolling(50).mean()
    sma150 = close.rolling(150).mean()
    sma200 = close.rolling(200).mean()
    vol50 = vol.rolling(50, min_periods=20).mean()

    c_now = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1])
    s150 = float(sma150.iloc[-1])
    s200 = float(sma200.iloc[-1])
    s200_1m = float(sma200.iloc[-22])
    v50_now = float(vol50.iloc[-1])

    if any(np.isnan(x) or x <= 0 for x in (c_now, s50, s150, s200, s200_1m, v50_now)):
        return None

    avg_turn_20 = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if avg_turn_20 < VCP_MIN_TURNOVER_CR:
        return None

    # Stage 2 Trend Template
    if not (c_now >= s50 * 0.97 and c_now > s150 and c_now > s200):
        return None
    if not (s50 > s150 and s150 > s200):
        return None
    if s200 <= s200_1m * 0.998:
        return None

    sma200_up_months = 1 if s200 > s200_1m else 0
    for m in range(2, 6):
        idx_back = 1 + m * 21
        if len(sma200) > idx_back and not np.isnan(sma200.iloc[-idx_back]):
            if float(sma200.iloc[-1 - (m - 1) * 21]) > float(sma200.iloc[-idx_back]):
                sma200_up_months = m
            else:
                break
        else:
            break

    low_52w = float(low.tail(YEAR_DAYS).min())
    high_52w = float(high.tail(YEAR_DAYS).max())
    if low_52w <= 0 or high_52w <= 0:
        return None
    above_52w_low_pct = ((c_now / low_52w) - 1.0) * 100.0
    from_52w_high_pct = ((c_now / high_52w) - 1.0) * 100.0
    if above_52w_low_pct < 25.0 or from_52w_high_pct < -25.0:
        return None

    best_setup = None
    tested_starts: set[int] = set()

    for lb in (90, 70, 52, 36, 24):
        if len(df) < lb + 30:
            continue
        search_slice = df.iloc[-lb : -8]
        if search_slice.empty:
            continue
        peak_idx = search_slice["High"].idxmax()
        start_pos = int(df.index.get_loc(peak_idx))
        if start_pos in tested_starts:
            continue
        tested_starts.add(start_pos)

        base_df = df.iloc[start_pos:]
        L = len(base_df)
        if not (VCP_MIN_BASE_DAYS <= L <= VCP_MAX_BASE_DAYS):
            continue

        prior_slice = df.iloc[max(0, start_pos - 252) : start_pos]
        if len(prior_slice) < 20:
            continue
        prior_low = float(prior_slice["Low"].min())
        base_left_high = float(base_df["High"].iloc[0])
        if prior_low <= 0:
            continue
        prior_uptrend_pct = ((base_left_high / prior_low) - 1.0) * 100.0
        if prior_uptrend_pct < VCP_MIN_PRIOR_GAIN:
            continue

        highs = base_df["High"].to_numpy(dtype=float)
        lows = base_df["Low"].to_numpy(dtype=float)
        closes = base_df["Close"].to_numpy(dtype=float)
        vols = base_df["Volume"].to_numpy(dtype=float)
        v50s = vol50.iloc[start_pos:].to_numpy(dtype=float)
        dates = [d.strftime("%Y-%m-%d") for d in base_df.index]

        for rev in (0.035, 0.05, 0.07, 0.022):
            pairs = extract_contractions(highs, lows, rev)
            if len(pairs) < 2:
                continue
            if len(pairs) > 4:
                pairs = [pairs[0]] + pairs[-3:]

            depths, durs, t_lows, avg_vols = [], [], [], []
            valid_pairs = True
            for p, t in pairs:
                if highs[p] <= 0 or t <= p:
                    valid_pairs = False
                    break
                depths.append(((highs[p] - lows[t]) / highs[p]) * 100.0)
                durs.append(t - p)
                t_lows.append(lows[t])
                avg_vols.append(float(np.median(vols[p : t + 1])))

            if not valid_pairs:
                continue
            if not (5.5 <= depths[0] <= 42.0) or not (1.2 <= depths[-1] <= 13.0):
                continue

            price_ok = True
            strict_no_undercut = True
            for k in range(1, len(pairs)):
                if depths[k] > depths[k - 1] * 0.92 or t_lows[k] < t_lows[k - 1] * 0.985:
                    price_ok = False
                    break
                if t_lows[k] <= t_lows[k - 1]:
                    strict_no_undercut = False
            if not price_ok:
                continue

            last_t_idx = pairs[-1][1]
            if float(np.min(lows[last_t_idx:])) < t_lows[-1] * 0.985:
                continue

            last_p_high = float(highs[pairs[-1][0]])
            pivot = last_p_high if last_p_high >= base_left_high * 0.91 else base_left_high
            dist_pivot_pct = ((closes[-1] - pivot) / pivot) * 100.0
            if not (-12.0 <= dist_pivot_pct <= 7.5):
                continue

            latest_vol_ratio = vols[-1] / v50s[-1] if v50s[-1] > 0 else 1.0
            is_breakout = dist_pivot_pct >= -0.4 and latest_vol_ratio >= 1.30 and closes[-1] > float(base_df["Open"].iloc[-1])

            dry_end = L - 1 if (is_breakout and L >= 6) else L
            dry_start = max(pairs[-1][0], dry_end - 7)
            if dry_end <= dry_start:
                dry_start = max(0, dry_end - 4)
            dry_vol = float(np.median(vols[dry_start:dry_end]))
            dry_v50 = float(np.mean(v50s[dry_start:dry_end]))
            if dry_v50 <= 0:
                continue
            vol_dry_ratio = dry_vol / dry_v50

            if vol_dry_ratio > 0.95 or avg_vols[-1] > avg_vols[0] * 1.08:
                continue

            if is_breakout:
                status = "BREAKOUT"
            elif dist_pivot_pct >= -4.5:
                status = "PIVOT_READY"
            else:
                status = "FORMING"

            is_textbook = (
                c_now > s50
                and above_52w_low_pct >= 30.0
                and prior_uptrend_pct >= 30.0
                and strict_no_undercut
                and depths[-1] <= 8.5
                and vol_dry_ratio <= 0.78
                and durs[-1] <= durs[0]
            )

            contractions_out = [
                {
                    "p_date": dates[p],
                    "t_date": dates[t],
                    "p_price": round(float(highs[p]), 2),
                    "t_price": round(float(lows[t]), 2),
                    "depth": round(depths[idx_c], 1),
                    "days": int(durs[idx_c]),
                }
                for idx_c, (p, t) in enumerate(pairs)
            ]

            quality = (
                (len(pairs) * 14)
                + (6 if durs[-1] < durs[0] else 0)
                + (10 if is_textbook else 0)
                - depths[-1]
                - (vol_dry_ratio * 18)
            )
            if best_setup is None or quality > best_setup["_quality"]:
                best_setup = {
                    "_quality": quality,
                    "symbol": symbol,
                    "name": company_name,
                    "status": status,
                    "textbook": bool(is_textbook),
                    "ltp": round(c_now, 2),
                    "day_chg_pct": latest_day_change(df),
                    "pivot": round(pivot, 2),
                    "dist_pivot_pct": round(dist_pivot_pct, 2),
                    "base_weeks": round(L / 5.0, 1),
                    "base_days": int(L),
                    "base_start": dates[0],
                    "t_count": len(pairs),
                    "final_depth": round(depths[-1], 1),
                    "contractions": contractions_out,
                    "vol_dry_ratio": round(vol_dry_ratio, 2),
                    "today_vol_ratio": round(latest_vol_ratio, 2),
                    "prior_uptrend_pct": round(prior_uptrend_pct, 1),
                    "from_52w_high_pct": round(from_52w_high_pct, 1),
                    "above_52w_low_pct": round(above_52w_low_pct, 1),
                    "sma200_up_months": int(sma200_up_months),
                    "avg_turnover_cr": round(avg_turn_20, 2),
                    "sma50": [None if np.isnan(x) else round(float(x), 2) for x in sma50.tail(CHART_DAYS)],
                    "sma150": [None if np.isnan(x) else round(float(x), 2) for x in sma150.tail(CHART_DAYS)],
                    "sma200": [None if np.isnan(x) else round(float(x), 2) for x in sma200.tail(CHART_DAYS)],
                }
            break

    if best_setup:
        best_setup.pop("_quality", None)
    return best_setup


# =========================================================
# 3. HIGH TIGHT FLAG (HTF) SCANNER
# =========================================================
def analyze_htf(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """
    High Tight Flag:
    - Explosive flagpole surge >= 75% (100%+ flagged TEXTBOOK) within 10-48 trading days
    - Tight flag consolidation lasting 8-35 trading days with max drawdown <= 25%
    - Volume contraction inside flag vs flagpole
    """
    if len(df) < 70:
        return None

    close = df["Close"]
    vol = df["Volume"]

    avg_turn_20 = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if avg_turn_20 < HTF_MIN_TURNOVER_CR:
        return None

    c_now = float(close.iloc[-1])
    s50 = float(close.rolling(50).mean().iloc[-1])
    if np.isnan(s50) or c_now < s50:
        return None

    n = len(df)
    search_start = max(0, n - HTF_MAX_FLAG_DAYS - 1)
    search_end = n - HTF_MIN_FLAG_DAYS + 1
    if search_end <= search_start:
        return None

    peak_window = df.iloc[search_start:search_end]
    peak_idx = peak_window["High"].idxmax()
    peak_pos = int(df.index.get_loc(peak_idx))
    flag_df = df.iloc[peak_pos:]
    flag_days = len(flag_df)
    if not (HTF_MIN_FLAG_DAYS <= flag_days <= HTF_MAX_FLAG_DAYS):
        return None

    pole_peak = float(df["High"].iloc[peak_pos])
    max_after_peak = float(flag_df["High"].iloc[1:].max()) if len(flag_df) > 1 else pole_peak
    if max_after_peak > pole_peak * 1.10:
        return None

    pole_search_start = max(0, peak_pos - 48)
    pole_search_end = max(pole_search_start + 1, peak_pos - 6)
    pole_slice = df.iloc[pole_search_start:pole_search_end]
    if pole_slice.empty:
        return None

    pole_low_idx = pole_slice["Low"].idxmin()
    pole_low_pos = int(df.index.get_loc(pole_low_idx))
    pole_low = float(df["Low"].iloc[pole_low_pos])
    pole_days = peak_pos - pole_low_pos
    if pole_low <= 0 or not (10 <= pole_days <= 48):
        return None

    pole_gain_pct = ((pole_peak / pole_low) - 1.0) * 100.0
    if pole_gain_pct < HTF_MIN_POLE_GAIN:
        return None

    flag_low = float(flag_df["Low"].min())
    flag_depth_pct = ((pole_peak - flag_low) / pole_peak) * 100.0
    if not (2.5 <= flag_depth_pct <= HTF_MAX_FLAG_DEPTH):
        return None

    pole_avg_vol = float(df["Volume"].iloc[pole_low_pos : peak_pos + 1].mean())
    flag_avg_vol = float(flag_df["Volume"].iloc[1:].mean()) if len(flag_df) > 1 else pole_avg_vol
    if pole_avg_vol <= 0:
        return None
    vol_contraction_ratio = flag_avg_vol / pole_avg_vol
    if vol_contraction_ratio > 0.90:
        return None

    pivot = pole_peak
    dist_pivot_pct = ((c_now - pivot) / pivot) * 100.0
    if not (-16.0 <= dist_pivot_pct <= 8.0):
        return None

    vol50_now = float(vol.tail(50).mean())
    today_vol_ratio = float(vol.iloc[-1]) / vol50_now if vol50_now > 0 else 1.0
    is_green_today = c_now >= float(df["Open"].iloc[-1])
    is_breakout = dist_pivot_pct >= -0.4 and today_vol_ratio >= 1.25 and is_green_today

    if is_breakout:
        status = "BREAKOUT"
    elif dist_pivot_pct >= -5.5:
        status = "PIVOT_READY"
    else:
        status = "FORMING"

    is_textbook = pole_gain_pct >= 100.0 and flag_depth_pct <= 20.0 and vol_contraction_ratio <= 0.70

    return {
        "symbol": symbol,
        "name": company_name,
        "status": status,
        "textbook": bool(is_textbook),
        "ltp": round(c_now, 2),
        "day_chg_pct": latest_day_change(df),
        "pivot": round(pivot, 2),
        "dist_pivot_pct": round(dist_pivot_pct, 2),
        "pole_gain_pct": round(pole_gain_pct, 1),
        "pole_days": int(pole_days),
        "pole_start": df.index[pole_low_pos].strftime("%Y-%m-%d"),
        "pole_low": round(pole_low, 2),
        "flag_start": df.index[peak_pos].strftime("%Y-%m-%d"),
        "flag_days": int(flag_days),
        "flag_weeks": round(flag_days / 5.0, 1),
        "flag_depth_pct": round(flag_depth_pct, 1),
        "flag_low": round(flag_low, 2),
        "vol_contraction_ratio": round(vol_contraction_ratio, 2),
        "today_vol_ratio": round(today_vol_ratio, 2),
        "avg_turnover_cr": round(avg_turn_20, 2),
    }


# =========================================================
# 4. PRADEEP BONDE'S EPISODIC PIVOT (EP) SCANNER
# =========================================================
def analyze_ep(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """
    Pradeep Bonde (Stockbee) Episodic Pivot:
    - Catalyst expansion day in last 21 trading days:
      (>= 9% close-to-close gain OR >= 4% gap-up with >= 6.5% gain)
    - Closes in upper 50% of daily range
    - Massive volume surge >= 2.8x 50D avg volume + >= ₹3 Cr turnover
    - Not parabolically extended before EP (prior 3M <= 45%)
    - Holding above EP day low since the catalyst
    """
    if len(df) < 80:
        return None

    vol50 = df["Volume"].rolling(50, min_periods=20).mean()
    n = len(df)
    start_i = max(65, n - EP_LOOKBACK_DAYS)

    best_ep = None
    for i in range(n - 1, start_i - 1, -1):
        prev_c = float(df["Close"].iloc[i - 1])
        o = float(df["Open"].iloc[i])
        h = float(df["High"].iloc[i])
        l = float(df["Low"].iloc[i])
        c = float(df["Close"].iloc[i])
        v = float(df["Volume"].iloc[i])
        v50_prev = float(vol50.iloc[i - 1])

        if prev_c <= 0 or v50_prev <= 0 or c <= o:
            continue

        ep_gain_pct = ((c - prev_c) / prev_c) * 100.0
        ep_gap_pct = ((o - prev_c) / prev_c) * 100.0
        ep_vol_mult = v / v50_prev
        ep_turn_cr = (v * c) / 1e7

        if ep_turn_cr < EP_MIN_TURNOVER_CR or ep_vol_mult < EP_MIN_VOL_MULT:
            continue

        meets_price = (ep_gain_pct >= EP_MIN_GAIN_PCT) or (ep_gap_pct >= EP_MIN_GAP_PCT and ep_gain_pct >= 6.5)
        if not meets_price:
            continue

        day_rng = h - l
        close_range_pos = ((c - l) / day_rng) * 100.0 if day_rng > 0 else 100.0
        if close_range_pos < 50.0:
            continue

        prior_3m_c = float(df["Close"].iloc[i - 63])
        if prior_3m_c <= 0:
            continue
        prior_3m_pct = ((prev_c - prior_3m_c) / prior_3m_c) * 100.0
        if prior_3m_pct > 45.0:
            continue

        after_df = df.iloc[i:]
        min_after_low = float(after_df["Low"].min())
        if min_after_low < l * 0.985:
            continue

        c_now = float(df["Close"].iloc[-1])
        if c_now < l:
            continue

        days_ago = n - 1 - i
        dist_ep_close_pct = ((c_now - c) / c) * 100.0

        prior_63_high = float(df["High"].iloc[i - 63 : i].max())
        if -25.0 <= prior_3m_pct <= 20.0:
            ep_type = "NEGLECTED"
        elif c >= prior_63_high * 0.99:
            ep_type = "RANGE_BO"
        else:
            ep_type = "CATALYST"

        if days_ago <= 3:
            status = "FRESH_EP"
        elif dist_ep_close_pct <= 12.0:
            status = "HOLDING_EP"
        else:
            status = "EXTENDED_EP"

        best_ep = {
            "symbol": symbol,
            "name": company_name,
            "status": status,
            "ep_type": ep_type,
            "ltp": round(c_now, 2),
            "day_chg_pct": latest_day_change(df),
            "ep_date": df.index[i].strftime("%Y-%m-%d"),
            "days_ago": int(days_ago),
            "ep_gain_pct": round(ep_gain_pct, 1),
            "ep_gap_pct": round(ep_gap_pct, 1),
            "ep_vol_mult": round(ep_vol_mult, 2),
            "ep_high": round(h, 2),
            "ep_low": round(l, 2),
            "ep_close": round(c, 2),
            "dist_ep_close_pct": round(dist_ep_close_pct, 2),
            "ep_turnover_cr": round(ep_turn_cr, 2),
            "prior_3m_pct": round(prior_3m_pct, 1),
            "close_range_pos": round(close_range_pos, 0),
        }
        break

    return best_ep


# =========================================================
# 5. HORIZONTAL RESISTANCE SCANNER
# =========================================================
def analyze_horizontal_resistance(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """
    Horizontal Resistance (Flat-Top / Multi-Touch Ceiling):
    - Detects >= 2 distinct swing highs within ±2.2% over the last 40-140 trading days
      without prior sustained breakouts above the wall.
    - Stock must be in an uptrend (Close >= 50 SMA * 0.98) and near or breaking the wall.
    """
    if len(df) < 120:
        return None

    close = df["Close"]
    vol = df["Volume"]
    sma50 = close.rolling(50).mean()

    c_now = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1])
    if np.isnan(s50) or c_now < s50 * 0.98:
        return None

    avg_turn_20 = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if avg_turn_20 < HR_MIN_TURNOVER_CR:
        return None

    win = df.tail(HR_LOOKBACK_DAYS)
    highs = win["High"].to_numpy(dtype=float)
    lows = win["Low"].to_numpy(dtype=float)
    closes = win["Close"].to_numpy(dtype=float)
    dates = [d.strftime("%Y-%m-%d") for d in win.index]
    m = len(win)

    swing_highs: list[int] = []
    for idx in range(4, m - 2):
        window_max = float(np.max(highs[idx - 4 : idx + 5]))
        if highs[idx] >= window_max:
            if not swing_highs or idx - swing_highs[-1] >= 7:
                swing_highs.append(idx)
            elif highs[idx] > highs[swing_highs[-1]]:
                swing_highs[-1] = idx

    if len(swing_highs) < HR_MIN_TOUCHES:
        return None

    best_wall = None
    for seed_idx in swing_highs:
        level = float(highs[seed_idx])
        if level <= 0:
            continue

        dist_pct = ((c_now - level) / level) * 100.0
        if not (-9.0 <= dist_pct <= 6.0):
            continue

        touches = [idx for idx in swing_highs if abs(highs[idx] - level) / level <= HR_BAND_PCT]
        if len(touches) < HR_MIN_TOUCHES:
            continue

        first_t = touches[0]
        last_t = touches[-1]
        span_days = m - 1 - first_t
        touch_gap = last_t - first_t
        if span_days < 20 or touch_gap < 10:
            continue

        prior_zone = closes[first_t : max(first_t + 1, m - 5)]
        if len(prior_zone) > 0 and float(np.max(prior_zone)) > level * 1.032:
            continue

        res_level = float(np.max([highs[t] for t in touches]))
        dist_res_pct = ((c_now - res_level) / res_level) * 100.0
        if not (-9.0 <= dist_res_pct <= 6.0):
            continue

        score = (len(touches) * 25) + min(span_days, 120) * 0.25 - abs(dist_res_pct) * 2.0
        if best_wall is None or score > best_wall["score"]:
            best_wall = {
                "score": score,
                "res_level": res_level,
                "dist_res_pct": dist_res_pct,
                "touches": touches,
                "span_days": span_days,
            }

    if not best_wall:
        return None

    res_level = best_wall["res_level"]
    dist_res_pct = best_wall["dist_res_pct"]
    touches = best_wall["touches"]
    span_days = best_wall["span_days"]

    first_t = touches[0]
    mid_pt = first_t + (m - first_t) // 2
    first_half_low = float(np.min(lows[first_t : max(first_t + 1, mid_pt)]))
    second_half_low = float(np.min(lows[mid_pt:]))
    higher_lows = second_half_low > first_half_low * 1.015

    vol50_now = float(vol.tail(50).mean())
    today_vol_ratio = float(vol.iloc[-1]) / vol50_now if vol50_now > 0 else 1.0
    is_green = c_now >= float(df["Open"].iloc[-1])

    if dist_res_pct >= 0.0 and is_green:
        status = "BREAKOUT"
    elif dist_res_pct >= -4.5:
        status = "AT_RESISTANCE"
    else:
        status = "APPROACHING"

    return {
        "symbol": symbol,
        "name": company_name,
        "status": status,
        "ltp": round(c_now, 2),
        "day_chg_pct": latest_day_change(df),
        "resistance": round(res_level, 2),
        "dist_res_pct": round(dist_res_pct, 2),
        "touches": int(len(touches)),
        "touch_dates": [dates[t] for t in touches],
        "touch_prices": [round(float(highs[t]), 2) for t in touches],
        "span_days": int(span_days),
        "span_weeks": round(span_days / 5.0, 1),
        "higher_lows": bool(higher_lows),
        "today_vol_ratio": round(today_vol_ratio, 2),
        "avg_turnover_cr": round(avg_turn_20, 2),
        "sma50": [None if np.isnan(x) else round(float(x), 2) for x in sma50.tail(CHART_DAYS)],
    }


# =========================================================
# 6. TIGHT RANGE SCANNER (DAILY, WEEKLY & MONTHLY)
# =========================================================
def analyze_tight_range(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """
    Multi-timeframe Tight Range & Volatility Compression detector:
    - DAILY:   3-4 tight daily closes (<= 2.6%), narrow H-L box (<= 6.2%), contracting
               daily range vs 20D ADR (or Inside Day / NR7) with quiet volume.
    - WEEKLY:  O'Neil 3-Weeks Tight (3WT: 3 weekly closes within <= 2.4%) OR
               tight 3-week range squeeze (<= 8.0%) with contracting weekly range / Inside Week.
    - MONTHLY: 2-3 Months Tight closes (<= 4.2% for 3M or <= 2.5% for 2M) OR
               compressed monthly range / Inside Month while holding near highs.
    """
    if len(df) < 65:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    avg_turn_20 = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if avg_turn_20 < TR_MIN_TURNOVER_CR:
        return None

    sma50 = close.rolling(50).mean()
    c_now = float(close.iloc[-1])
    s50 = float(sma50.iloc[-1])
    if np.isnan(s50) or c_now < s50 * 0.98:
        return None

    high_52w = float(high.tail(YEAR_DAYS).max())
    from_52w_high_pct = ((c_now / high_52w) - 1.0) * 100.0 if high_52w > 0 else 0.0
    if from_52w_high_pct < -28.0:
        return None

    vol50_now = float(vol.tail(50).mean())
    if vol50_now <= 0:
        return None

    # ---- A. DAILY TIGHT ----
    daily_obj = None
    d_rng_pct = ((high - low) / close.replace(0, np.nan)) * 100.0
    adr20 = float(d_rng_pct.tail(20).mean())
    adr3 = float(d_rng_pct.tail(3).mean())
    d_atr_ratio = (adr3 / adr20) if adr20 > 0 else 1.0

    last4 = df.tail(4)
    c4_min, c4_max = float(last4["Close"].min()), float(last4["Close"].max())
    h4_max, l4_min = float(last4["High"].max()), float(last4["Low"].min())
    d4_close_spread = ((c4_max - c4_min) / c4_min) * 100.0 if c4_min > 0 else 99.0
    d4_box_range = ((h4_max - l4_min) / l4_min) * 100.0 if l4_min > 0 else 99.0

    last3 = df.tail(3)
    c3_min, c3_max = float(last3["Close"].min()), float(last3["Close"].max())
    h3_max, l3_min = float(last3["High"].max()), float(last3["Low"].min())
    d3_close_spread = ((c3_max - c3_min) / c3_min) * 100.0 if c3_min > 0 else 99.0
    d3_box_range = ((h3_max - l3_min) / l3_min) * 100.0 if l3_min > 0 else 99.0

    inside_day = (
        float(high.iloc[-1]) <= float(high.iloc[-2]) * 1.002
        and float(low.iloc[-1]) >= float(low.iloc[-2]) * 0.998
    )
    nr7 = float(d_rng_pct.iloc[-1]) <= float(d_rng_pct.tail(7).min()) + 1e-9
    d_vol_ratio = float(vol.tail(3).median()) / vol50_now

    qual_d4 = d4_close_spread <= 2.6 and d4_box_range <= 6.2 and (d_atr_ratio <= 0.72 or inside_day or nr7) and d_vol_ratio <= 0.95
    qual_d3 = d3_close_spread <= 1.6 and d3_box_range <= 4.5 and d_vol_ratio <= 0.95

    if qual_d4 or qual_d3:
        use4 = qual_d4
        sub = last4 if use4 else last3
        bh = float(sub["High"].max())
        bl = float(sub["Low"].min())
        tags = []
        if inside_day:
            tags.append("ID")
        if nr7:
            tags.append("NR7")
        daily_obj = {
            "bars": 4 if use4 else 3,
            "close_spread": round(d4_close_spread if use4 else d3_close_spread, 2),
            "box_range": round(d4_box_range if use4 else d3_box_range, 2),
            "atr_ratio": round(d_atr_ratio, 2),
            "vol_ratio": round(d_vol_ratio, 2),
            "inside": bool(inside_day),
            "nr7": bool(nr7),
            "tag": "+".join(tags) if tags else f"{4 if use4 else 3}D Tight",
            "start_date": sub.index[0].strftime("%Y-%m-%d"),
            "box_high": round(bh, 2),
            "box_low": round(bl, 2),
            "dist_high_pct": round(((c_now - bh) / bh) * 100.0, 2) if bh > 0 else 0.0,
        }

    # ---- B. WEEKLY TIGHT (3WT / Weekly Squeeze) ----
    weekly_obj = None
    if len(df) >= 60:
        w_df = pd.DataFrame({
            "Open": df["Open"].resample("W-FRI").first(),
            "High": df["High"].resample("W-FRI").max(),
            "Low": df["Low"].resample("W-FRI").min(),
            "Close": df["Close"].resample("W-FRI").last(),
            "Volume": df["Volume"].resample("W-FRI").sum(),
            "Days": df["Close"].resample("W-FRI").count(),
            "StartDate": df.index.to_series().resample("W-FRI").first(),
        }).dropna(subset=["Close"])

        w_eval = w_df.iloc[:-1] if (len(w_df) >= 12 and int(w_df["Days"].iloc[-1]) < 3) else w_df
        if len(w_eval) >= 10:
            w_rng_pct = ((w_eval["High"] - w_eval["Low"]) / w_eval["Close"].replace(0, np.nan)) * 100.0
            w_adr10 = float(w_rng_pct.tail(10).mean())
            w_adr2 = float(w_rng_pct.tail(2).mean())
            w_atr_ratio = (w_adr2 / w_adr10) if w_adr10 > 0 else 1.0

            w3 = w_eval.tail(3)
            wc_min, wc_max = float(w3["Close"].min()), float(w3["Close"].max())
            wh_max, wl_min = float(w3["High"].max()), float(w3["Low"].min())
            w3_close_spread = ((wc_max - wc_min) / wc_min) * 100.0 if wc_min > 0 else 99.0
            w3_box_range = ((wh_max - wl_min) / wl_min) * 100.0 if wl_min > 0 else 99.0

            inside_week = (
                float(w_eval["High"].iloc[-1]) <= float(w_eval["High"].iloc[-2]) * 1.003
                and float(w_eval["Low"].iloc[-1]) >= float(w_eval["Low"].iloc[-2]) * 0.997
            )
            w_vol10 = float(w_eval["Volume"].tail(10).mean())
            w_vol_ratio = float(w3["Volume"].median()) / w_vol10 if w_vol10 > 0 else 1.0

            price_intact = (c_now >= wl_min * 0.985) and (c_now <= wh_max * 1.055)
            qual_3wt = w3_close_spread <= 2.4 and w3_box_range <= 11.0 and price_intact
            qual_wsq = w3_box_range <= 8.0 and (w_atr_ratio <= 0.72 or inside_week) and price_intact

            if qual_3wt or qual_wsq:
                start_dt = w3["StartDate"].iloc[0]
                tag = "3WT" if qual_3wt else ("Inside Wk" if inside_week else "3W Coil")
                if qual_3wt and inside_week:
                    tag = "3WT+IW"
                weekly_obj = {
                    "bars": 3,
                    "close_spread": round(w3_close_spread, 2),
                    "box_range": round(w3_box_range, 2),
                    "atr_ratio": round(w_atr_ratio, 2),
                    "vol_ratio": round(w_vol_ratio, 2),
                    "inside": bool(inside_week),
                    "tag": tag,
                    "start_date": start_dt.strftime("%Y-%m-%d"),
                    "box_high": round(wh_max, 2),
                    "box_low": round(wl_min, 2),
                    "dist_high_pct": round(((c_now - wh_max) / wh_max) * 100.0, 2) if wh_max > 0 else 0.0,
                }

    # ---- C. MONTHLY TIGHT (2M / 3M Tight / Inside Month) ----
    monthly_obj = None
    if len(df) >= 150:
        tmp = df.copy()
        tmp["_ym"] = tmp.index.to_period("M")
        tmp["_dt"] = tmp.index
        m_df = tmp.groupby("_ym", sort=True).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
            Days=("Close", "count"),
            StartDate=("_dt", "first"),
        )

        m_eval = m_df.iloc[:-1] if (len(m_df) >= 7 and int(m_df["Days"].iloc[-1]) < 10) else m_df
        if len(m_eval) >= 6:
            m_rng_pct = ((m_eval["High"] - m_eval["Low"]) / m_eval["Close"].replace(0, np.nan)) * 100.0
            m_adr6 = float(m_rng_pct.tail(6).mean())
            m_adr2 = float(m_rng_pct.tail(2).mean())
            m_atr_ratio = (m_adr2 / m_adr6) if m_adr6 > 0 else 1.0

            m3 = m_eval.tail(3)
            m3c_min, m3c_max = float(m3["Close"].min()), float(m3["Close"].max())
            m3h_max, m3l_min = float(m3["High"].max()), float(m3["Low"].min())
            m3_close_spread = ((m3c_max - m3c_min) / m3c_min) * 100.0 if m3c_min > 0 else 99.0
            m3_box_range = ((m3h_max - m3l_min) / m3l_min) * 100.0 if m3l_min > 0 else 99.0

            m2 = m_eval.tail(2)
            m2c_min, m2c_max = float(m2["Close"].min()), float(m2["Close"].max())
            m2h_max, m2l_min = float(m2["High"].max()), float(m2["Low"].min())
            m2_close_spread = ((m2c_max - m2c_min) / m2c_min) * 100.0 if m2c_min > 0 else 99.0
            m2_box_range = ((m2h_max - m2l_min) / m2l_min) * 100.0 if m2l_min > 0 else 99.0

            inside_month = (
                float(m_eval["High"].iloc[-1]) <= float(m_eval["High"].iloc[-2]) * 1.005
                and float(m_eval["Low"].iloc[-1]) >= float(m_eval["Low"].iloc[-2]) * 0.995
            )
            m_vol6 = float(m_eval["Volume"].tail(6).mean())
            m_vol_ratio = float(m2["Volume"].median()) / m_vol6 if m_vol6 > 0 else 1.0

            m3_intact = (c_now >= m3l_min * 0.97) and (c_now <= m3h_max * 1.06)
            m2_intact = (c_now >= m2l_min * 0.97) and (c_now <= m2h_max * 1.06)

            qual_m3 = m3_close_spread <= 4.2 and m3_box_range <= 16.5 and m3_intact
            qual_m2 = m2_close_spread <= 2.5 and m2_box_range <= 11.5 and (m_atr_ratio <= 0.72 or inside_month) and m2_intact

            if qual_m3 or qual_m2:
                use3 = qual_m3
                sub = m3 if use3 else m2
                bh = m3h_max if use3 else m2h_max
                bl = m3l_min if use3 else m2l_min
                tag = "3M Tight" if use3 else ("Inside Mo" if inside_month else "2M Tight")
                if use3 and inside_month:
                    tag = "3MT+IM"
                monthly_obj = {
                    "bars": 3 if use3 else 2,
                    "close_spread": round(m3_close_spread if use3 else m2_close_spread, 2),
                    "box_range": round(m3_box_range if use3 else m2_box_range, 2),
                    "atr_ratio": round(m_atr_ratio, 2),
                    "vol_ratio": round(m_vol_ratio, 2),
                    "inside": bool(inside_month),
                    "tag": tag,
                    "start_date": sub["StartDate"].iloc[0].strftime("%Y-%m-%d"),
                    "box_high": round(bh, 2),
                    "box_low": round(bl, 2),
                    "dist_high_pct": round(((c_now - bh) / bh) * 100.0, 2) if bh > 0 else 0.0,
                }

    tfs = []
    if daily_obj:
        tfs.append("DAILY")
    if weekly_obj:
        tfs.append("WEEKLY")
    if monthly_obj:
        tfs.append("MONTHLY")

    if not tfs:
        return None

    primary_tf = "MONTHLY" if monthly_obj else ("WEEKLY" if weekly_obj else "DAILY")
    p_obj = monthly_obj if primary_tf == "MONTHLY" else (weekly_obj if primary_tf == "WEEKLY" else daily_obj)

    return {
        "symbol": symbol,
        "name": company_name,
        "tfs": tfs,
        "tf_count": len(tfs),
        "primary_tf": primary_tf,
        "ltp": round(c_now, 2),
        "day_chg_pct": latest_day_change(df),
        "from_52w_high_pct": round(from_52w_high_pct, 1),
        "avg_turnover_cr": round(avg_turn_20, 2),
        "min_close_spread": round(min(x["close_spread"] for x in (daily_obj, weekly_obj, monthly_obj) if x), 2),
        "min_box_range": round(min(x["box_range"] for x in (daily_obj, weekly_obj, monthly_obj) if x), 2),
        "primary_box_high": p_obj["box_high"],
        "primary_box_low": p_obj["box_low"],
        "daily": daily_obj,
        "weekly": weekly_obj,
        "monthly": monthly_obj,
        "sma50": [None if np.isnan(x) else round(float(x), 2) for x in sma50.tail(CHART_DAYS)],
    }


# =========================================================
# 7. SCREENER.IN SECTOR MAP & TOP SECTORS ENGINE
# =========================================================
def load_or_fetch_sectors(valid_symbols: set[str]) -> dict[str, dict]:
    """
    Returns {Industry Name: {"url": str, "symbols": [NSE_SYM, ...]}}.
    Priority:
      1. Local `sectors.csv` override (columns: Symbol, Industry)
      2. Fresh `sectors.json` cache (< 30 days old)
      3. Scrape public https://www.screener.in/market/ & save to `sectors.json`
    """
    # 1. Optional user-provided CSV override
    if os.path.exists("sectors.csv"):
        try:
            df = pd.read_csv("sectors.csv")
            df.columns = df.columns.str.strip().str.upper()
            sym_col = next((c for c in ("SYMBOL", "NSE CODE", "TICKER") if c in df.columns), df.columns[0])
            ind_col = next((c for c in ("INDUSTRY", "SECTOR", "SUB-SECTOR", "GROUP") if c in df.columns), df.columns[1])
            sectors: dict[str, dict] = {}
            for _, row in df.iterrows():
                s = str(row[sym_col]).strip().upper()
                ind = str(row[ind_col]).strip()
                if s in valid_symbols and ind and ind.lower() != "nan":
                    sectors.setdefault(ind, {"url": "", "symbols": []})
                    if s not in sectors[ind]["symbols"]:
                        sectors[ind]["symbols"].append(s)
            if sectors:
                print(f"Loaded {len(sectors)} sectors from local sectors.csv")
                return sectors
        except Exception as exc:
            print(f"Could not parse sectors.csv: {exc}")

    # 2. Load cached sectors.json if still fresh
    cache_data: dict = {"updated_ts": 0, "industries": {}, "fetched_urls": []}
    if os.path.exists(SECTORS_CACHE_FILE):
        try:
            with open(SECTORS_CACHE_FILE, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            age_days = (time.time() - float(cache_data.get("updated_ts", 0))) / 86400.0
            cached_inds = cache_data.get("industries", {})
            if len(cached_inds) >= 25 and age_days < SECTORS_CACHE_MAX_DAYS:
                print(f"Loaded {len(cached_inds)} Screener industries from cache ({age_days:.1f}d old)")
                return cached_inds
        except Exception as exc:
            print(f"Warning: could not read {SECTORS_CACHE_FILE}: {exc}")

    # 3. Scrape https://www.screener.in/market/ politely
    print("Fetching industry directory from https://www.screener.in/market/ ...")
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })

    industries: dict[str, dict] = dict(cache_data.get("industries", {}))
    fetched_urls: set[str] = set(cache_data.get("fetched_urls", []))

    try:
        resp = session.get("https://www.screener.in/market/", timeout=25)
        if resp.status_code != 200:
            print(f"Screener /market/ returned HTTP {resp.status_code}; using cached sectors ({len(industries)}).")
            return industries
        market_html = resp.text
    except Exception as exc:
        print(f"Could not reach Screener /market/: {exc}; using cached sectors ({len(industries)}).")
        return industries

    # Parse every row in the Industries Overview table: link + company count
    row_pattern = re.compile(
        r'<tr[^>]*>.*?<a\s+href="(/market/IN[^"]+)"[^>]*>(.*?)</a>.*?<td[^>]*>\s*([\d,]+)\s*</td>',
        re.DOTALL | re.IGNORECASE,
    )
    entries: list[tuple[str, str, int]] = []
    seen_paths: set[str] = set()
    for path, raw_name, raw_cnt in row_pattern.findall(market_html):
        if path in seen_paths:
            continue
        seen_paths.add(path)
        name = html.unescape(re.sub(r"<[^>]+>", "", raw_name)).strip()
        cnt = int(raw_cnt.replace(",", "")) if raw_cnt else 0
        if name and cnt >= SCREENER_MIN_COMPANIES:
            entries.append((path, name, cnt))

    # Fallback link parser if table layout ever shifts
    if not entries:
        for path, raw_name in re.findall(r'<a\s+href="(/market/IN[^"]+)"[^>]*>(.*?)</a>', market_html, re.IGNORECASE):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            name = html.unescape(re.sub(r"<[^>]+>", "", raw_name)).strip()
            if name:
                entries.append((path, name, 10))

    print(f"Found {len(entries)} Screener industries with >= {SCREENER_MIN_COMPANIES} companies.")
    company_re = re.compile(r'href="/company/([^/"?]+)(?:/consolidated)?/"', re.IGNORECASE)

    rate_limited = False
    newly_fetched = 0

    for path, ind_name, est_cnt in entries:
        full_url = f"https://www.screener.in{path}"
        if path in fetched_urls and ind_name in industries and industries[ind_name].get("symbols"):
            continue

        matched_syms: list[str] = []
        seen_sym: set[str] = set()
        max_pages = min(5, max(1, (est_cnt // 50) + 1))

        for page in range(1, max_pages + 1):
            page_url = f"{full_url}?limit=50&page={page}"
            page_html = ""
            got_429 = False
            for attempt in range(2):
                try:
                    r = session.get(page_url, timeout=20)
                    if r.status_code == 200:
                        page_html = r.text
                        got_429 = False
                        break
                    if r.status_code == 429:
                        got_429 = True
                        wait_s = 4.0 * (attempt + 1)
                        print(f"Screener rate limit (429) on {ind_name}, waiting {wait_s:.0f}s...")
                        time.sleep(wait_s)
                    else:
                        break
                except Exception:
                    time.sleep(1.5)

            if not page_html:
                if got_429:
                    rate_limited = True
                break

            for raw_code in company_re.findall(page_html):
                sym = unquote(raw_code).strip().upper()
                if sym in valid_symbols and sym not in seen_sym:
                    seen_sym.add(sym)
                    matched_syms.append(sym)

            # Stop early if no next page link exists
            if f"page={page + 1}" not in page_html:
                break
            time.sleep(SCREENER_REQUEST_DELAY)

        if matched_syms:
            industries[ind_name] = {"url": full_url, "symbols": matched_syms}
            fetched_urls.add(path)
            newly_fetched += 1

        if rate_limited:
            print("Stopping Screener scrape early due to rate limit; saving progress to sectors.json.")
            break

        time.sleep(SCREENER_REQUEST_DELAY)

    # Persist cache (even partial progress is preserved for next run)
    if industries:
        is_complete = not rate_limited
        try:
            with open(SECTORS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "updated_ts": int(time.time()) if is_complete else 0,
                        "updated_at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST"),
                        "industries": industries,
                        "fetched_urls": sorted(fetched_urls),
                    },
                    f,
                    separators=(",", ":"),
                )
            print(f"Saved {len(industries)} industries ({newly_fetched} newly fetched) to {SECTORS_CACHE_FILE}")
        except Exception as exc:
            print(f"Could not write {SECTORS_CACHE_FILE}: {exc}")

    return industries


def compute_rs_raw_slice(closes: np.ndarray) -> float | None:
    """Weighted multi-quarter performance score on a raw numpy close array."""
    n = len(closes)
    if n < QUARTER_DAYS:
        return None
    latest = float(closes[-1])
    if latest <= 0 or np.isnan(latest):
        return None

    lookbacks = [(63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20)]
    w_sum = 0.0
    w_tot = 0.0
    for days, weight in lookbacks:
        if n > days:
            past = float(closes[-1 - days])
            if past > 0 and not np.isnan(past):
                w_sum += ((latest / past) - 1.0) * weight
                w_tot += weight
    return (w_sum / w_tot) if w_tot > 0 else None


def extract_stock_snapshot(df: pd.DataFrame) -> tuple[dict | None, dict[int, float]]:
    """Compute current + 1W/2W/3W historical metrics for sector breadth & rank tracking."""
    if len(df) < 65:
        return None, {}

    closes = df["Close"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    vols = df["Volume"].to_numpy(dtype=float)
    n = len(closes)

    avg_turn_20 = float(np.mean(closes[-20:] * vols[-20:])) / 1e7
    if avg_turn_20 < SECTOR_MIN_TURNOVER_CR:
        return None, {}

    def snap_at(end_idx: int) -> tuple[dict | None, float | None]:
        if end_idx < 55:
            return None, None
        c_end = closes[end_idx]
        if c_end <= 0:
            return None, None
        c_1d = closes[end_idx - 1]
        c_1w = closes[end_idx - 5] if end_idx >= 5 else c_end
        c_1m = closes[end_idx - 21] if end_idx >= 21 else closes[0]
        sma50_val = float(np.mean(closes[end_idx - 49 : end_idx + 1]))
        h52_start = max(0, end_idx - YEAR_DAYS + 1)
        h52 = float(np.max(highs[h52_start : end_idx + 1]))
        from_52wh = ((c_end / h52) - 1.0) * 100.0 if h52 > 0 else -99.0

        info = {
            "ltp": round(float(c_end), 2),
            "ret_1d": round(((c_end / c_1d) - 1.0) * 100.0, 2) if c_1d > 0 else 0.0,
            "ret_1w": round(((c_end / c_1w) - 1.0) * 100.0, 2) if c_1w > 0 else 0.0,
            "ret_1m": round(((c_end / c_1m) - 1.0) * 100.0, 2) if c_1m > 0 else 0.0,
            "above_50": bool(c_end > sma50_val),
            "near_52wh": bool(from_52wh >= -15.0),
            "from_52wh": round(from_52wh, 1),
        }
        rs_val = compute_rs_raw_slice(closes[: end_idx + 1])
        return info, rs_val

    curr_info, _ = snap_at(n - 1)
    if curr_info is None:
        return None, {}

    curr_info["avg_turn_20"] = round(avg_turn_20, 2)
    hist_snaps: dict[int, dict] = {}
    hist_rs_raw: dict[int, float] = {}
    for w in (1, 2, 3):
        end_i = n - 1 - (w * 5)
        h_info, h_rs = snap_at(end_i)
        if h_info is not None:
            hist_snaps[w] = h_info
            if h_rs is not None:
                hist_rs_raw[w] = h_rs

    curr_info["hist"] = hist_snaps
    return curr_info, hist_rs_raw


def percentile_rank_map(score_map: dict[str, float]) -> dict[str, int]:
    """Convert raw scores into 1..99 percentile ratings."""
    if not score_map:
        return {}
    ordered = sorted(score_map.keys(), key=lambda s: score_map[s])
    total = len(ordered)
    out: dict[str, int] = {}
    for rank, sym in enumerate(ordered):
        pct = int(round((rank / max(1, total - 1)) * 98)) + 1
        out[sym] = max(1, min(99, pct))
    return out


def compute_sector_rankings(
    sector_map: dict[str, dict],
    stock_stats: dict[str, dict],
    rs_ratings: dict[str, int],
    rs_hist_raw: dict[int, dict[str, float]],
    symbol_setups: dict[str, list[str]],
    symbol_map: dict[str, str],
) -> list[dict]:
    """Score & rank all Screener.in industries now and at 1W / 2W / 3W ago."""
    if not sector_map:
        return []

    hist_rs_ratings = {w: percentile_rank_map(rs_hist_raw[w]) for w in (1, 2, 3)}

    def score_group(members: list[str], week_back: int) -> tuple[float, dict] | None:
        snaps = []
        for sym in members:
            st = stock_stats.get(sym)
            if not st:
                continue
            if week_back == 0:
                snaps.append((sym, st, rs_ratings.get(sym, 50)))
            else:
                h_st = st["hist"].get(week_back)
                if h_st is not None:
                    snaps.append((sym, h_st, hist_rs_ratings[week_back].get(sym, 50)))

        cnt = len(snaps)
        if cnt < SECTOR_MIN_LIQUID_STOCKS:
            return None

        leaders = [x for x in snaps if x[2] >= 80]
        near_hi = [x for x in snaps if x[1]["near_52wh"]]
        in_up = [x for x in snaps if x[1]["above_50"]]

        leader_ratio = len(leaders) / cnt
        near_ratio = len(near_hi) / cnt
        up_ratio = len(in_up) / cnt

        med_1d = float(np.median([x[1]["ret_1d"] for x in snaps]))
        med_1w = float(np.median([x[1]["ret_1w"] for x in snaps]))
        med_1m = float(np.median([x[1]["ret_1m"] for x in snaps]))
        avg_rs = float(np.mean([x[2] for x in snaps]))

        # Normalize 1M median return (-15% -> 0, +25% -> 100)
        ret_component = max(0.0, min(100.0, ((med_1m + 15.0) / 40.0) * 100.0))

        # Composite 0-99 score blending leadership, 52W proximity, trend breadth & momentum
        raw_score = (
            (leader_ratio * 100.0) * 0.34
            + (near_ratio * 100.0) * 0.24
            + (up_ratio * 100.0) * 0.22
            + ret_component * 0.12
            + avg_rs * 0.08
        )
        # Small-group confidence damping so a 3-stock bucket doesn't trivially beat 25-stock leaders
        conf = min(1.0, 0.84 + 0.16 * (cnt / 8.0))
        final_score = int(round(max(1.0, min(99.0, raw_score * conf))))

        return raw_score * conf, {
            "score": final_score,
            "count": cnt,
            "leaders_count": len(leaders),
            "near_52wh_count": len(near_hi),
            "uptrend_count": len(in_up),
            "uptrend_pct": int(round(up_ratio * 100.0)),
            "ret_1d": round(med_1d, 2),
            "ret_1w": round(med_1w, 2),
            "ret_1m": round(med_1m, 2),
            "avg_rs": int(round(avg_rs)),
            "snaps": snaps,
        }

    # Compute rankings for Now (0), 1W ago (1), 2W ago (2), 3W ago (3)
    week_ranks: dict[int, dict[str, int]] = {}
    current_data: dict[str, tuple[float, dict]] = {}

    for w in (0, 1, 2, 3):
        scored_list = []
        for ind_name, info in sector_map.items():
            res = score_group(info.get("symbols", []), w)
            if res is not None:
                scored_list.append((ind_name, res[0], res[1]))
        scored_list.sort(key=lambda x: (-x[1], -x[2]["ret_1m"], -x[2]["leaders_count"]))
        week_ranks[w] = {item[0]: idx + 1 for idx, item in enumerate(scored_list)}
        if w == 0:
            for item in scored_list:
                current_data[item[0]] = (item[1], item[2])

    sector_results = []
    for ind_name, (_, metrics) in sorted(current_data.items(), key=lambda kv: week_ranks[0][kv[0]]):
        rank_now = week_ranks[0][ind_name]
        rank_1w = week_ranks[1].get(ind_name)
        rank_2w = week_ranks[2].get(ind_name)
        rank_3w = week_ranks[3].get(ind_name)

        rank_delta = (rank_1w - rank_now) if rank_1w is not None else 0

        # Consecutive weeks in Top 7 (or Top 10)
        wks_top7 = 0
        if rank_now <= 7:
            wks_top7 = 1
            if rank_1w is not None and rank_1w <= 7:
                wks_top7 = 2
                if rank_2w is not None and rank_2w <= 7:
                    wks_top7 = 3
                    if rank_3w is not None and rank_3w <= 7:
                        wks_top7 = 4

        if wks_top7 >= 3:
            tenure = "3+ weeks in Top 7"
        elif wks_top7 == 2:
            tenure = "2 weeks in Top 7"
        elif wks_top7 == 1:
            tenure = "New in Top 7 this week"
        elif rank_now <= 15 and (rank_1w is None or rank_1w > 15):
            tenure = "Entered Top 15 this week"
        elif rank_delta >= 5:
            tenure = f"Surging (+{rank_delta} spots)"
        else:
            tenure = f"Rank #{rank_now} of {len(current_data)}"

        up_pct = metrics["uptrend_pct"]
        if up_pct >= 65:
            support_level = "STRONG"
            support_text = "Strong — broad group uptrend"
        elif up_pct >= 42:
            support_level = "MODERATE"
            support_text = "Moderate — selective uptrend"
        else:
            support_level = "WEAK"
            support_text = "Narrow — few leaders carrying group"

        # Sort members by RS Rating descending
        snaps_sorted = sorted(metrics["snaps"], key=lambda x: (-x[2], -x[1]["ret_1m"]))

        setup_stocks = []
        leader_stocks = []
        all_symbols = []
        for sym, st, rs in snaps_sorted:
            all_symbols.append(sym)
            tags = symbol_setups.get(sym, [])
            stock_entry = {
                "symbol": sym,
                "name": symbol_map.get(sym, ""),
                "rs": rs,
                "ltp": st["ltp"],
                "ret_1d": st["ret_1d"],
                "ret_1m": st["ret_1m"],
                "from_52wh": st["from_52wh"],
                "above_50": st["above_50"],
                "setups": tags,
            }
            if tags:
                setup_stocks.append(stock_entry)
            if len(leader_stocks) < 10:
                leader_stocks.append(stock_entry)

        sector_results.append({
            "rank": rank_now,
            "prev_rank": rank_1w,
            "rank_delta": rank_delta,
            "wks_top7": wks_top7,
            "tenure": tenure,
            "sector": ind_name,
            "screener_url": sector_map[ind_name].get("url", ""),
            "score": metrics["score"],
            "count": metrics["count"],
            "leaders_count": metrics["leaders_count"],
            "near_52wh_count": metrics["near_52wh_count"],
            "uptrend_count": metrics["uptrend_count"],
            "uptrend_pct": up_pct,
            "support_level": support_level,
            "support_text": support_text,
            "ret_1d": metrics["ret_1d"],
            "ret_1w": metrics["ret_1w"],
            "ret_1m": metrics["ret_1m"],
            "avg_rs": metrics["avg_rs"],
            "setup_count": len(setup_stocks),
            "setup_stocks": setup_stocks[:12],
            "leaders": leader_stocks,
            "all_symbols": all_symbols,
        })

    return sector_results


def main():
    symbol_map = fetch_nse_symbols()
    symbols = list(symbol_map.keys())

    vf_results = []
    vcp_candidates = []
    htf_results = []
    ep_results = []
    hr_candidates = []
    tr_candidates = []

    rs_scores: dict[str, float] = {}
    rs_hist_raw: dict[int, dict[str, float]] = {1: {}, 2: {}, 3: {}}
    stock_stats: dict[str, dict] = {}
    bars_map: dict[str, list] = {}

    total_batches = (len(symbols) - 1) // BATCH_SIZE + 1
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        yf_tickers = [f"{s}.NS" for s in batch]
        print(f"Scanning batch {i // BATCH_SIZE + 1}/{total_batches} ({len(batch)} stocks)...")

        try:
            data = yf.download(
                yf_tickers,
                period="max",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            print(f"Batch failed: {exc}")
            time.sleep(SLEEP_BETWEEN_BATCHES * 2)
            continue

        if data.empty:
            continue

        multi = isinstance(data.columns, pd.MultiIndex)
        for sym, yft in zip(batch, yf_tickers):
            try:
                if multi:
                    if yft not in data.columns.get_level_values(0):
                        continue
                    df_sym = data[yft]
                else:
                    df_sym = data

                df_sym = df_sym.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                df_sym = df_sym[df_sym["Volume"] > 0]
                df_sym = df_sym[~df_sym.index.duplicated(keep="last")].sort_index()
                if df_sym.empty:
                    continue

                # Ensure timezone-naive DatetimeIndex for clean weekly/monthly resampling
                if getattr(df_sym.index, "tz", None) is not None:
                    df_sym.index = df_sym.index.tz_localize(None)

                rs_raw = compute_rs_raw(df_sym)
                if rs_raw is not None:
                    rs_scores[sym] = rs_raw

                snap, h_rs = extract_stock_snapshot(df_sym)
                if snap is not None:
                    stock_stats[sym] = snap
                    for wk, val in h_rs.items():
                        rs_hist_raw[wk][sym] = val

                comp_name = symbol_map.get(sym, "")
                matched_any = False

                vf_m = analyze_volume_footprint(sym, comp_name, df_sym)
                if vf_m:
                    vf_results.append(vf_m)
                    matched_any = True

                vcp_m = analyze_vcp(sym, comp_name, df_sym)
                if vcp_m:
                    vcp_candidates.append(vcp_m)
                    matched_any = True

                htf_m = analyze_htf(sym, comp_name, df_sym)
                if htf_m:
                    htf_results.append(htf_m)
                    matched_any = True

                ep_m = analyze_ep(sym, comp_name, df_sym)
                if ep_m:
                    ep_results.append(ep_m)
                    matched_any = True

                hr_m = analyze_horizontal_resistance(sym, comp_name, df_sym)
                if hr_m:
                    hr_candidates.append(hr_m)
                    matched_any = True

                tr_m = analyze_tight_range(sym, comp_name, df_sym)
                if tr_m:
                    tr_candidates.append(tr_m)
                    matched_any = True

                if matched_any:
                    bars_map[sym] = build_bars(df_sym)
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    # Compute Universe-Wide 1-99 RS Rating percentile
    rs_ratings = percentile_rank_map(rs_scores)

    # Fetch or load cached Screener.in industry map
    sector_map = load_or_fetch_sectors(set(symbols))
    sym_to_sector: dict[str, str] = {}
    for ind_name, info in sector_map.items():
        for s in info.get("symbols", []):
            sym_to_sector.setdefault(s, ind_name)

    # Attach RS & Sector & Sort all 6 technical scanners
    for r in vf_results:
        r["rs_rating"] = rs_ratings.get(r["symbol"], 50)
        r["sector"] = sym_to_sector.get(r["symbol"], "")
    vf_results.sort(key=lambda r: (-r["rs_rating"], r["days_ago"], -r["turnover_cr"]))

    vcp_results = []
    for r in vcp_candidates:
        rs = rs_ratings.get(r["symbol"], 0)
        if rs >= VCP_MIN_RS:
            r["rs_rating"] = rs
            r["sector"] = sym_to_sector.get(r["symbol"], "")
            vcp_results.append(r)
    vcp_rank = {"BREAKOUT": 0, "PIVOT_READY": 1, "FORMING": 2}
    vcp_results.sort(key=lambda r: (vcp_rank[r["status"]], 0 if r.get("textbook") else 1, -r["rs_rating"], r["final_depth"]))

    for r in htf_results:
        r["rs_rating"] = rs_ratings.get(r["symbol"], 50)
        r["sector"] = sym_to_sector.get(r["symbol"], "")
    htf_results.sort(key=lambda r: (vcp_rank[r["status"]], 0 if r.get("textbook") else 1, -r["pole_gain_pct"]))

    for r in ep_results:
        r["rs_rating"] = rs_ratings.get(r["symbol"], 50)
        r["sector"] = sym_to_sector.get(r["symbol"], "")
    ep_rank = {"FRESH_EP": 0, "HOLDING_EP": 1, "EXTENDED_EP": 2}
    ep_results.sort(key=lambda r: (ep_rank[r["status"]], r["days_ago"], -r["ep_vol_mult"]))

    hr_results = []
    for r in hr_candidates:
        rs = rs_ratings.get(r["symbol"], 0)
        if rs >= HR_MIN_RS:
            r["rs_rating"] = rs
            r["sector"] = sym_to_sector.get(r["symbol"], "")
            hr_results.append(r)
    hr_rank = {"BREAKOUT": 0, "AT_RESISTANCE": 1, "APPROACHING": 2}
    hr_results.sort(key=lambda r: (hr_rank[r["status"]], -r["touches"], -r["rs_rating"]))

    tr_results = []
    for r in tr_candidates:
        rs = rs_ratings.get(r["symbol"], 0)
        if rs >= TR_MIN_RS:
            r["rs_rating"] = rs
            r["sector"] = sym_to_sector.get(r["symbol"], "")
            tr_results.append(r)
    tr_results.sort(key=lambda r: (-r["tf_count"], -r["rs_rating"], r["min_close_spread"]))

    # Map every active setup ticker -> scanner tags for Top Sectors cross-linking
    symbol_setups: dict[str, list[str]] = {}
    for label, grp in (
        ("VCP", vcp_results),
        ("HTF", htf_results),
        ("EP", ep_results),
        ("HR", hr_results),
        ("TR", tr_results),
    ):
        for r in grp:
            symbol_setups.setdefault(r["symbol"], []).append(label)

    # Compute Top Sectors Leaderboard (now + 1W/2W/3W rank delta)
    sector_results = compute_sector_rankings(
        sector_map=sector_map,
        stock_stats=stock_stats,
        rs_ratings=rs_ratings,
        rs_hist_raw=rs_hist_raw,
        symbol_setups=symbol_setups,
        symbol_map=symbol_map,
    )

    # Keep only bars for symbols present in final filtered outputs
    active_syms = set()
    for grp in (vf_results, vcp_results, htf_results, ep_results, hr_results, tr_results):
        for r in grp:
            active_syms.add(r["symbol"])
    bars_map = {k: v for k, v in bars_map.items() if k in active_syms}

    ist = timezone(timedelta(hours=5, minutes=30))
    payload = {
        "updated_at": datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST"),
        "scanned_count": len(symbols),
        "rs_universe_count": len(rs_scores),
        "match_count": len(vf_results),
        "vcp_count": len(vcp_results),
        "htf_count": len(htf_results),
        "ep_count": len(ep_results),
        "hr_count": len(hr_results),
        "tr_count": len(tr_results),
        "sector_count": len(sector_results),
        "bars_map": bars_map,
        "results": vf_results,
        "vcp_results": vcp_results,
        "htf_results": htf_results,
        "ep_results": ep_results,
        "hr_results": hr_results,
        "tr_results": tr_results,
        "sector_results": sector_results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(
        f"Done. VF: {len(vf_results)} | VCP: {len(vcp_results)} | HTF: {len(htf_results)} | "
        f"EP: {len(ep_results)} | HR: {len(hr_results)} | TR: {len(tr_results)} | "
        f"Sectors: {len(sector_results)} | Shared bars: {len(bars_map)}"
    )


if __name__ == "__main__":
    main()
