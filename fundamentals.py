#!/usr/bin/env python3
"""
Fundamentals fetcher for the NSE Market Tape "Fundamentals" tab.

Pulls each company's page from Screener.in and stores it as compact JSON:
    fund/<SYMBOL>.json   one file per company (loaded on demand by index.html)
    fund/index.json      searchable list of every company that has data

It is incremental: a company is only re-fetched when its file is older than
STALE_DAYS, and at most MAX_PER_RUN companies are fetched per run, so a daily
GitHub Action stays short. The first full build takes several runs / one long run.

Usage:
    python fundamentals.py                  # refresh stale/missing companies
    python fundamentals.py TAC SASKEN       # only these symbols (always re-fetched)
    python fundamentals.py --force          # ignore freshness, refetch up to MAX_PER_RUN
    python fundamentals.py --index-only     # just rebuild fund/index.json

Env overrides: FUND_MAX_PER_RUN (default 700), FUND_DELAY seconds (default 0.7)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

OUT_DIR = "fund"
STALE_DAYS = 7              # fundamentals only change quarterly; weekly refresh is plenty
MISSING_RETRY_DAYS = 30     # symbols Screener doesn't know are retried monthly
MAX_PER_RUN = int(os.getenv("FUND_MAX_PER_RUN", "700"))
DELAY = float(os.getenv("FUND_DELAY", "0.7"))
BASE = "https://www.screener.in/company/{}/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Screener section id -> key stored in JSON
SECTIONS = {
    "quarters": "quarters",
    "profit-loss": "pnl",
    "balance-sheet": "bs",
    "cash-flow": "cf",
    "ratios": "ratios",
}


# ---------------------------------------------------------------- parsing
def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def clean_row_name(text: str | None) -> str:
    t = clean(text)
    return re.sub(r"\s*\+$", "", t).strip()  # Screener marks expandable rows with a trailing "+"


def parse_table(tbl) -> dict | None:
    if tbl is None:
        return None
    heads = [clean(th.get_text()) for th in tbl.select("thead th")]
    cols = heads[1:] if heads else []
    rows = []
    for tr in tbl.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        name = clean_row_name(tds[0].get_text())
        if not name:
            continue
        rows.append([name] + [clean(td.get_text()) for td in tds[1:]])
    if not cols or not rows:
        return None
    return {"cols": cols, "rows": rows}


def parse_growth(section) -> list[dict]:
    """Compounded Sales/Profit growth, Stock price CAGR, Return on equity mini-tables."""
    out = []
    for tbl in section.select("table.ranges-table"):
        title = clean(tbl.select_one("th").get_text() if tbl.select_one("th") else "")
        items = []
        for tr in tbl.select("tr"):
            tds = tr.find_all("td")
            if len(tds) == 2:
                items.append([clean(tds[0].get_text()).rstrip(":"), clean(tds[1].get_text())])
        if title and items:
            out.append({"title": title, "items": items})
    return out


def parse_company(html_text: str, symbol: str) -> dict | None:
    soup = BeautifulSoup(html_text, "html.parser")
    top = soup.select("#top-ratios li")
    if not top:
        return None

    h1 = soup.find("h1")
    data: dict = {
        "symbol": symbol,
        "name": clean(h1.get_text()) if h1 else symbol,
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "url": BASE.format(quote(symbol)),
    }

    ratios = []
    for li in top:
        nm = li.select_one(".name")
        val = li.select_one(".value")
        name = clean(nm.get_text()) if nm else ""
        value = clean(val.get_text()) if val else clean(li.get_text()).replace(name, "", 1).strip()
        if name:
            ratios.append([name, value])
    data["ratios_top"] = ratios

    data["pros"] = [clean(li.get_text()) for li in soup.select("#analysis .pros li")]
    data["cons"] = [clean(li.get_text()) for li in soup.select("#analysis .cons li")]

    about = soup.select_one(".company-profile .about") or soup.select_one(".about")
    data["about"] = clean(about.get_text()) if about else ""

    tags: list[str] = []
    for a in soup.select('#peers a[href^="/market/"]'):
        t = clean(a.get_text())
        if t and t not in tags:
            tags.append(t)
    data["tags"] = tags[:4]

    for sec_id, key in SECTIONS.items():
        sec = soup.select_one(f"section#{sec_id}")
        if sec is None:
            continue
        tbl = parse_table(sec.select_one("table.data-table"))
        if tbl:
            sub = sec.select_one("p.sub")
            if sub and key in ("quarters", "pnl") and "basis" not in data:
                data["basis"] = clean(sub.get_text())
            data[key] = tbl
        if key == "pnl":
            g = parse_growth(sec)
            if g:
                data["growth"] = g

    sh = soup.select_one("section#shareholding")
    if sh is not None:
        q = parse_table((sh.select_one("#quarterly-shareholding") or sh).select_one("table.data-table"))
        y = parse_table((sh.select_one("#yearly-shareholding") or sh).select_one("table.data-table")) \
            if sh.select_one("#yearly-shareholding") else None
        if q:
            data["sh_q"] = q
        if y:
            data["sh_y"] = y
    return data


# ---------------------------------------------------------------- IO helpers
def path_for(sym: str) -> str:
    return os.path.join(OUT_DIR, f"{sym}.json")


def age_days(path: str) -> float:
    return (time.time() - os.path.getmtime(path)) / 86400.0 if os.path.exists(path) else 1e9


def is_fresh(sym: str) -> bool:
    p = path_for(sym)
    if not os.path.exists(p):
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return False
    limit = MISSING_RETRY_DAYS if d.get("missing") else STALE_DAYS
    return age_days(p) < limit


def save(sym: str, data: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path_for(sym), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def build_index() -> int:
    items = []
    for fn in sorted(os.listdir(OUT_DIR)) if os.path.isdir(OUT_DIR) else []:
        if not fn.endswith(".json") or fn == "index.json":
            continue
        try:
            with open(os.path.join(OUT_DIR, fn), "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if d.get("missing"):
            continue
        items.append([d.get("symbol") or fn[:-5], d.get("name", ""), (d.get("tags") or [""])[-1]])
    with open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "items": items},
            f, ensure_ascii=False, separators=(",", ":"),
        )
    return len(items)


def load_universe() -> list[str]:
    syms: list[str] = []
    try:
        import scan  # reuse the scanner's symbol list + custom sectors
        syms = list(scan.fetch_nse_symbols().keys())
        for members in getattr(scan, "CUSTOM_SECTORS", {}).values():
            syms += list(members.keys())
    except Exception as exc:
        print(f"Could not load symbols via scan.py ({exc}); falling back to data.json")
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                d = json.load(f)
            syms = list((d.get("bars_map") or {}).keys())
            for s in d.get("sector_results", []):
                syms += s.get("all_symbols", [])
        except Exception as exc2:
            print(f"data.json fallback failed: {exc2}")
    seen, out = set(), []
    for s in syms:
        s = str(s).strip().upper()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------- main
def fetch_one(sess: requests.Session, sym: str) -> tuple[str, dict | None]:
    """Returns (status, data). status: ok | missing | ratelimited | error"""
    url = BASE.format(quote(sym))
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=25)
        except Exception as exc:
            print(f"  {sym}: request error {exc}")
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            d = parse_company(r.text, sym)
            return ("ok", d) if d else ("missing", None)
        if r.status_code == 404:
            return "missing", None
        if r.status_code == 429:
            time.sleep(8 * (attempt + 1))
            continue
        print(f"  {sym}: HTTP {r.status_code}")
        return "error", None
    return "ratelimited", None


def main(argv: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    args = [a for a in argv if not a.startswith("--")]
    force = "--force" in argv

    if "--index-only" in argv:
        print(f"Index rebuilt: {build_index()} companies")
        return

    if args:
        targets = [a.upper() for a in args]
        force = True
    else:
        universe = load_universe()
        if not universe:
            print("No symbols to fetch.")
            return
        # missing first, then oldest; skip anything still fresh unless --force
        def sort_key(s: str):
            return (os.path.exists(path_for(s)), -age_days(path_for(s)))
        targets = sorted((s for s in universe if force or not is_fresh(s)), key=sort_key)
    targets = targets[:MAX_PER_RUN]
    print(f"Fetching {len(targets)} companies (max {MAX_PER_RUN}/run, {DELAY}s delay)")

    sess = requests.Session()
    sess.headers.update(HEADERS)
    ok = miss = err = 0
    strikes = 0
    for i, sym in enumerate(targets, 1):
        status, data = fetch_one(sess, sym)
        if status == "ok" and data:
            save(sym, data)
            ok += 1
            strikes = 0
        elif status == "missing":
            save(sym, {"symbol": sym, "missing": True,
                       "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d")})
            miss += 1
            strikes = 0
        elif status == "ratelimited":
            strikes += 1
            err += 1
            if strikes >= 3:
                print("Rate-limited three times in a row; stopping early. Re-run later to continue.")
                break
        else:
            err += 1
        if i % 50 == 0:
            print(f"  {i}/{len(targets)}  ok={ok} missing={miss} err={err}")
        time.sleep(DELAY)

    print(f"Done. ok={ok} missing={miss} errors={err}. Index: {build_index()} companies")


if __name__ == "__main__":
    main(sys.argv[1:])
