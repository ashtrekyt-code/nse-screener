import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
# Volume Footprint settings
LOOKBACK_WINDOW = 21       # Trading days to look for a volume footprint
QUARTER_DAYS = 63          # ~1 quarter of trading days
YEAR_DAYS = 252            # ~52 weeks of trading days
MIN_HISTORY_DAYS = 65      # Minimum history for Volume Footprint
MIN_TURNOVER_CR = 1.0      # Minimum turnover (₹ Crores)

# VCP settings (strictly matching Stage 2 + 3 Base Structural rules)
VCP_MIN_RS = 70            # Stage 2 Rule 7: RS Rating >= 70
VCP_MIN_BASE_DAYS = 15     # ~3 weeks
VCP_MAX_BASE_DAYS = 65     # ~12-13 weeks
VCP_MIN_PRIOR_GAIN = 30.0  # Stage 2 Rule 8: >= 30% advance prior to base
VCP_MIN_TURNOVER_CR = 1.0  # Avoid illiquid micro-caps

# General settings
CHART_DAYS = 160           # Daily candles attached to each match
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
    """Return {SYMBOL: Company Name} from symbols.csv, NSE EQUITY_L.csv, or Nifty 500."""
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


def analyze_volume_footprint(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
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
        "bars": build_bars(df),
    }


def extract_contractions(highs: np.ndarray, lows: np.ndarray, rev: float) -> list[tuple[int, int]]:
    """Extract sequential (peak_idx, trough_idx) pullbacks inside a base starting at index 0."""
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
            elif lows[i] <= max_h * (1.0 - max(0.016, rev * 0.72)):
                mode = "DOWN"
                min_l = lows[i]
                curr_t = i

    if mode == "DOWN" and curr_t > curr_p:
        raw.append([curr_p, curr_t])
    elif mode == "UP" and curr_p < n - 1:
        tail_rel = int(np.argmin(lows[curr_p + 1 :]))
        tail_t = curr_p + 1 + tail_rel
        if highs[curr_p] > 0 and (highs[curr_p] - lows[tail_t]) / highs[curr_p] >= 0.015:
            raw.append([curr_p, tail_t])

    # Merge minor noise bounces (< 40% recovery) inside a single downward leg
    merged: list[list[int]] = []
    for p, t in raw:
        if merged:
            prev_p, prev_t = merged[-1]
            drop = highs[prev_p] - lows[prev_t]
            rec = (highs[p] - lows[prev_t]) / drop if drop > 0 else 0.0
            if lows[t] <= lows[prev_t] and rec < 0.40 and highs[p] < highs[prev_p]:
                merged[-1][1] = t
                continue
        merged.append([p, t])

    return [(p, t) for p, t in merged]


def analyze_vcp(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
    """Detect Stage 2 VCP setups satisfying all 8 Trend Template + 3 Base Structural rules."""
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

    # Liquidity filter
    avg_turn_20 = float((close.tail(20) * vol.tail(20)).mean()) / 1e7
    if avg_turn_20 < VCP_MIN_TURNOVER_CR:
        return None

    # -------- 1. STAGE 2 TREND TEMPLATE (Rules 1-6; Rule 7 RS checked post-scan) --------
    # Rule 1: Price > 50, 150, 200 SMAs
    if not (c_now > s50 and c_now > s150 and c_now > s200):
        return None
    # Rule 2 & 3: 50 > 150 > 200 SMA
    if not (s50 > s150 and s150 > s200):
        return None
    # Rule 4: 200 SMA trending upward for at least 1 month (track up to 5 months)
    if s200 <= s200_1m:
        return None
    sma200_up_months = 1
    for m in range(2, 6):
        idx_back = 1 + m * 21
        if len(sma200) > idx_back and not np.isnan(sma200.iloc[-idx_back]):
            if float(sma200.iloc[-1 - (m - 1) * 21]) > float(sma200.iloc[-idx_back]):
                sma200_up_months = m
            else:
                break
        else:
            break

    # Rule 5 & 6: >= 30% above 52W low, within 25% of 52W high
    low_52w = float(low.tail(YEAR_DAYS).min())
    high_52w = float(high.tail(YEAR_DAYS).max())
    if low_52w <= 0 or high_52w <= 0:
        return None
    above_52w_low_pct = ((c_now / low_52w) - 1.0) * 100.0
    from_52w_high_pct = ((c_now / high_52w) - 1.0) * 100.0
    if above_52w_low_pct < 30.0 or from_52w_high_pct < -25.0:
        return None

    # -------- 2. STRUCTURAL BASE DETECTION (3 to 12 weeks) --------
    best_setup = None
    tested_starts: set[int] = set()

    for lb in (65, 50, 36, 25):
        if len(df) < lb + 30:
            continue
        search_slice = df.iloc[-lb : -12]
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

        # Rule 8: Clear >= 30% prior uptrend before the base
        prior_slice = df.iloc[max(0, start_pos - 160) : start_pos]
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

        for rev in (0.03, 0.045, 0.022):
            pairs = extract_contractions(highs, lows, rev)
            if not (2 <= len(pairs) <= 4):
                continue
            if pairs[0][0] != 0:
                continue

            depths: list[float] = []
            durs: list[int] = []
            t_lows: list[float] = []
            avg_vols: list[float] = []

            valid_pairs = True
            for p, t in pairs:
                if highs[p] <= 0 or t <= p:
                    valid_pairs = False
                    break
                d = ((highs[p] - lows[t]) / highs[p]) * 100.0
                depths.append(d)
                durs.append(t - p)
                t_lows.append(lows[t])
                avg_vols.append(float(np.mean(vols[p : t + 1])))

            if not valid_pairs:
                continue

            # Contraction 1 depth: meaningful base (7% to 38%), final contraction tight (<= 10.5%)
            if not (7.0 <= depths[0] <= 38.0):
                continue
            if not (1.5 <= depths[-1] <= 10.5):
                continue

            # Base Rule 1: Progressive Price Contractions (T1 > T2 > T3) + Zero Undercuts
            price_ok = True
            for k in range(1, len(pairs)):
                if depths[k] > depths[k - 1] * 0.88:
                    price_ok = False
                    break
                if t_lows[k] <= t_lows[k - 1]:
                    price_ok = False
                    break
            if not price_ok:
                continue

            # Ensure price hasn't undercut the final contraction low afterward
            last_t_idx = pairs[-1][1]
            if float(np.min(lows[last_t_idx:])) < t_lows[-1] * 0.995:
                continue

            # Base Rule 2: Time Contraction (each pullback generally takes less time)
            time_ok = durs[-1] < durs[0]
            if time_ok:
                for k in range(1, len(pairs)):
                    if durs[k] > durs[k - 1] + 1:
                        time_ok = False
                        break
            if not time_ok:
                continue

            # Actionable Pivot Price (right-side peak if near left high, else left high)
            last_p_high = float(highs[pairs[-1][0]])
            pivot = last_p_high if last_p_high >= base_left_high * 0.93 else base_left_high
            dist_pivot_pct = ((closes[-1] - pivot) / pivot) * 100.0
            if not (-10.0 <= dist_pivot_pct <= 6.0):
                continue

            # Base Rule 3: Volume Dry-Up (left-to-right decline + final tightness well below 50D avg)
            if avg_vols[-1] >= avg_vols[0] * 0.90:
                continue

            # If latest 1-2 bars are a breakout surge, evaluate dry-up on the 5 bars right before breakout
            latest_vol_ratio = vols[-1] / v50s[-1] if v50s[-1] > 0 else 1.0
            is_breakout = dist_pivot_pct >= -0.3 and latest_vol_ratio >= 1.35 and closes[-1] > float(base_df["Open"].iloc[-1])

            dry_end = L - 1 if (is_breakout and L >= 6) else L
            dry_start = max(pairs[-1][0], dry_end - 5)
            if dry_end <= dry_start:
                dry_start = max(0, dry_end - 3)
            dry_vol = float(np.mean(vols[dry_start:dry_end]))
            dry_v50 = float(np.mean(v50s[dry_start:dry_end]))
            if dry_v50 <= 0:
                continue
            vol_dry_ratio = dry_vol / dry_v50

            # Final contraction volume must drop well below 50D average
            if vol_dry_ratio > 0.80:
                continue

            if is_breakout:
                status = "BREAKOUT"
            elif dist_pivot_pct >= -4.0:
                status = "PIVOT_READY"
            else:
                status = "FORMING"

            contractions_out = []
            for idx_c, (p, t) in enumerate(pairs):
                contractions_out.append({
                    "p_date": dates[p],
                    "t_date": dates[t],
                    "p_price": round(float(highs[p]), 2),
                    "t_price": round(float(lows[t]), 2),
                    "depth": round(depths[idx_c], 1),
                    "days": int(durs[idx_c]),
                })

            # Score candidate quality: more contractions + tighter right side + drier volume
            quality = (len(pairs) * 15) - depths[-1] - (vol_dry_ratio * 20)
            if best_setup is None or quality > best_setup["_quality"]:
                # Include aligned SMAs for chart rendering
                s50_arr = [None if np.isnan(x) else round(float(x), 2) for x in sma50.tail(CHART_DAYS)]
                s150_arr = [None if np.isnan(x) else round(float(x), 2) for x in sma150.tail(CHART_DAYS)]
                s200_arr = [None if np.isnan(x) else round(float(x), 2) for x in sma200.tail(CHART_DAYS)]

                prev_c = float(close.iloc[-2]) if len(close) > 1 else c_now
                day_chg_pct = round(((c_now - prev_c) / prev_c) * 100.0, 2) if prev_c > 0 else 0.0

                best_setup = {
                    "_quality": quality,
                    "symbol": symbol,
                    "name": company_name,
                    "status": status,
                    "ltp": round(c_now, 2),
                    "day_chg_pct": day_chg_pct,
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
                    "bars": build_bars(df),
                    "sma50": s50_arr,
                    "sma150": s150_arr,
                    "sma200": s200_arr,
                }
            break  # Found cleanest rev threshold for this base window

    if best_setup:
        best_setup.pop("_quality", None)
    return best_setup


def main():
    symbol_map = fetch_nse_symbols()
    symbols = list(symbol_map.keys())
    vf_results = []
    vcp_candidates = []
    rs_scores: dict[str, float] = {}

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        yf_tickers = [f"{s}.NS" for s in batch]
        print(f"Scanning batch {i // BATCH_SIZE + 1}/{(len(symbols) - 1) // BATCH_SIZE + 1} ({len(batch)} stocks)...")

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

                rs_raw = compute_rs_raw(df_sym)
                if rs_raw is not None:
                    rs_scores[sym] = rs_raw

                comp_name = symbol_map.get(sym, "")

                vf_match = analyze_volume_footprint(sym, comp_name, df_sym)
                if vf_match:
                    vf_results.append(vf_match)

                vcp_match = analyze_vcp(sym, comp_name, df_sym)
                if vcp_match:
                    vcp_candidates.append(vcp_match)
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    # Universe-wide 1-99 RS Rating percentile
    rs_ratings: dict[str, int] = {}
    if rs_scores:
        ordered = sorted(rs_scores.keys(), key=lambda s: rs_scores[s])
        total = len(ordered)
        for rank, sym in enumerate(ordered):
            pct = int(round((rank / max(1, total - 1)) * 98)) + 1
            rs_ratings[sym] = max(1, min(99, pct))

    for r in vf_results:
        r["rs_rating"] = rs_ratings.get(r["symbol"], 50)
    vf_results.sort(key=lambda r: (-r["rs_rating"], r["days_ago"], -r["turnover_cr"]))

    # Enforce Stage 2 Rule 7: RS Rating >= 70 for VCP
    vcp_results = []
    for r in vcp_candidates:
        rs = rs_ratings.get(r["symbol"], 0)
        if rs >= VCP_MIN_RS:
            r["rs_rating"] = rs
            vcp_results.append(r)

    status_rank = {"BREAKOUT": 0, "PIVOT_READY": 1, "FORMING": 2}
    vcp_results.sort(key=lambda r: (status_rank[r["status"]], -r["rs_rating"], r["final_depth"]))

    ist = timezone(timedelta(hours=5, minutes=30))
    payload = {
        "updated_at": datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST"),
        "scanned_count": len(symbols),
        "rs_universe_count": len(rs_scores),
        "match_count": len(vf_results),
        "vcp_count": len(vcp_results),
        "results": vf_results,
        "vcp_results": vcp_results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(
        f"Done. Footprints: {len(vf_results)} | VCPs (RS>={VCP_MIN_RS}): {len(vcp_results)} | RS Universe: {len(rs_scores)}"
    )


if __name__ == "__main__":
    main()
