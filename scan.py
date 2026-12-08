import io
import json
import os
import time
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIGURATION ----------------
LOOKBACK_WINDOW = 21       # Trading days to look for a volume footprint
QUARTER_DAYS = 63          # ~1 quarter of trading days
YEAR_DAYS = 252            # ~52 weeks of trading days
MIN_HISTORY_DAYS = 65      # Skip brand-new listings without 1 full quarter
MIN_TURNOVER_CR = 1.0      # Minimum turnover (₹ Crores) on the footprint day
CHART_DAYS = 160           # ~7.5 months of daily candles attached to each match
BATCH_SIZE = 50            # Tickers per yfinance batch request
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


def analyze_stock(symbol: str, company_name: str, df: pd.DataFrame) -> dict | None:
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

    peak_pos = df.index.get_loc(peak_idx)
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

    # Compact OHLCV bars for embedded chart: [date, open, high, low, close, volume]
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
        "bars": bars,
    }


def main():
    symbol_map = fetch_nse_symbols()
    symbols = list(symbol_map.keys())
    results = []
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

                # Score every valid NSE stock to compute true 1-99 RS Rating percentile
                rs_raw = compute_rs_raw(df_sym)
                if rs_raw is not None:
                    rs_scores[sym] = rs_raw

                match = analyze_stock(sym, symbol_map.get(sym, ""), df_sym)
                if match:
                    results.append(match)
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    # Convert raw RS scores across entire scanned NSE universe into 1..99 percentile ratings
    rs_ratings: dict[str, int] = {}
    if rs_scores:
        ordered = sorted(rs_scores.keys(), key=lambda s: rs_scores[s])
        total = len(ordered)
        for rank, sym in enumerate(ordered):
            pct = int(round((rank / max(1, total - 1)) * 98)) + 1
            rs_ratings[sym] = max(1, min(99, pct))

    for r in results:
        r["rs_rating"] = rs_ratings.get(r["symbol"], 50)

    results.sort(key=lambda r: (-r["rs_rating"], r["days_ago"], -r["turnover_cr"]))

    ist = timezone(timedelta(hours=5, minutes=30))
    payload = {
        "updated_at": datetime.now(ist).strftime("%d %b %Y, %I:%M %p IST"),
        "scanned_count": len(symbols),
        "rs_universe_count": len(rs_scores),
        "match_count": len(results),
        "results": results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(f"Done. Found {len(results)} footprints | Ranked RS across {len(rs_scores)} NSE stocks.")


if __name__ == "__main__":
    main()
