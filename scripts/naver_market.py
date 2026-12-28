"""Naver Finance market data shared by the screeners."""
import concurrent.futures
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import requests

from quant_common import ROOT_DIR, get_logger, http_get, load_config, load_json, note_failure, save_json

log = get_logger("naver")
CACHE_DIR = os.path.join(ROOT_DIR, ".cache", "candles")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Referer": "https://m.stock.naver.com/",
}

TREND_PAGE_SIZE = 60
MAX_TREND_PAGES = 6
FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([\d.]+)\|([\d.]+)\|([\d.]+)\|([\d.]+)\|([\d.]+)"')

ETF_RE = re.compile(
    r"^(KODEX|TIGER|RISE|ACE|SOL|HANARO|KOSEF|ARIRANG|PLUS|TIMEFOLIO|KIWOOM|BNK|FOCUS|HERO|WOORI|KBSTAR|WON|1Q|KoAct|VITA|TREX|SMART|TRUSTON|KINDEX|UNICORN|MIGHTY|ITF|마이티|마이다스|에셋플러스|파워|히어로즈)\b|\b(ETF|ETN)\b|X클래스|크레딧",
    re.IGNORECASE,
)


def parse_num(val):
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = re.sub(r"[^\d.\-]", "", str(val).replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def classify_stock_type(code, name):
    n = str(name or "").strip()
    c = str(code or "").strip().upper()
    is_spac = bool(re.search(r"(스팩|기업인수|SPAC)", n, re.IGNORECASE))
    is_reit = bool(re.search(r"(리츠|REIT)", n, re.IGNORECASE))
    is_etf = bool(ETF_RE.search(n))
    is_preferred = (
        not is_spac
        and not is_reit
        and not is_etf
        and (
            bool(re.search(r"(\d*우[A-Z]?|우\(전환\)|우선주)$", n))
            or (len(c) == 6 and c[-1] != "0" and c.isdigit())
            or (len(c) == 6 and c[-1] in ("K", "L", "M", "G", "H"))
        )
    )
    return is_spac, is_preferred, is_etf, is_reit


def fetch_market_page(market, page, page_size=100):
    url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
    data = http_get(url, headers=HEADERS).json()
    rows = []
    for s in data.get("stocks", []):
        if s.get("stockEndType") and s.get("stockEndType") != "stock":
            continue
        code = str(s.get("itemCode", "")).strip().zfill(6)
        name = str(s.get("stockName", "")).strip()
        price = parse_num(s.get("closePrice"))
        if not code or not name or price <= 0:
            continue
        diff = parse_num(s.get("compareToPreviousClosePrice"))
        ratio = parse_num(s.get("fluctuationsRatio"))
        dir_code = (s.get("compareToPreviousPrice") or {}).get("code")
        if dir_code in ("4", "5") and ratio > 0:
            ratio = -ratio
            diff = -diff
        is_spac, is_preferred, is_etf, is_reit = classify_stock_type(code, name)
        rows.append({
            "code": code,
            "name": name,
            "market": "코스피" if market == "KOSPI" else "코스닥",
            "marketCode": market,
            "price": int(price),
            "diff": int(diff),
            "changePct": round(ratio, 2),
            "marketValue": parse_num(s.get("marketValue")),
            "volume": int(parse_num(s.get("accumulatedTradingVolume"))),
            "isSpac": is_spac,
            "isPreferred": is_preferred,
            "isEtf": is_etf,
            "isReit": is_reit,
        })
    return rows, int(data.get("totalCount", 0))


def fetch_all_stocks():
    """Every listed stock. Stops when a page is missing, because a partial market skews every ranking."""
    cfg = load_config()["collection"]
    page_size = 100
    items = []
    try:
        for market in ("KOSPI", "KOSDAQ"):
            first_rows, total_count = fetch_market_page(market, 1, page_size)
            items.extend(first_rows)
            pages = range(2, max(1, (total_count + page_size - 1) // page_size) + 1)
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
                for rows, _ in ex.map(lambda page: fetch_market_page(market, page, page_size), pages):
                    items.extend(rows)
    except (requests.RequestException, ValueError) as exc:
        note_failure("market list", exc)
        raise SystemExit("[ABORT] market list is incomplete. Previous data kept.") from None

    dedup = {it["code"]: it for it in items}
    if len(dedup) < cfg["min_universe"]:
        raise SystemExit(f"[ABORT] only {len(dedup)} stocks listed (minimum {cfg['min_universe']}). Previous data kept.")
    return list(dedup.values())


def fetch_1y_candles(code, start_str, end_str):
    """Daily candles between two YYYYMMDD dates. A short disk cache lets both screeners share one download."""
    cache_path = os.path.join(CACHE_DIR, f"{code}_{start_str}_{end_str}.json")
    max_age = load_config()["collection"]["candle_cache_minutes"] * 60
    if os.path.exists(cache_path) and time.time() - os.path.getmtime(cache_path) < max_age:
        cached = load_json(cache_path)
        if cached:
            return cached

    params = {"startDateTime": f"{start_str}0000", "endDateTime": f"{end_str}2359"}
    url = f"https://api.stock.naver.com/chart/domestic/item/{code}/day?{urlencode(params)}"
    try:
        data = http_get(url, headers=HEADERS).json()
        rows = data if isinstance(data, list) else data.get("priceInfos", [])
    except (requests.RequestException, ValueError, AttributeError) as exc:
        note_failure("daily candles", exc)
        return []

    candles = []
    for r in rows:
        dt = re.sub(r"\D", "", str(r.get("localDate") or r.get("date") or ""))[:8]
        close = parse_num(r.get("closePrice") or r.get("close"))
        high = parse_num(r.get("highPrice") or r.get("high") or close)
        low = parse_num(r.get("lowPrice") or r.get("low") or close)
        vol = parse_num(r.get("accumulatedTradingVolume") or r.get("volume"))
        if len(dt) == 8 and close > 0:
            candles.append({"date": dt, "close": close, "high": high, "low": low, "vol": vol})
    if candles:
        save_json(cache_path, candles, indent=None)
    return candles


def clear_stale_candles():
    """Drop expired cache files so repeated local runs do not fill the disk."""
    if not os.path.isdir(CACHE_DIR):
        return
    max_age = load_config()["collection"]["candle_cache_minutes"] * 60
    for name in os.listdir(CACHE_DIR):
        path = os.path.join(CACHE_DIR, name)
        if time.time() - os.path.getmtime(path) >= max_age:
            os.remove(path)


def fetch_fchart(symbol, count, sep="."):
    """Daily OHLCV of a stock or index, oldest first."""
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        text = http_get(url, headers={"User-Agent": "Mozilla/5.0"}).text
    except requests.RequestException as exc:
        note_failure("price history", exc)
        return []
    rows = []
    for d8, o_s, h_s, l_s, c_s, v_s in FCHART_ROW_RE.findall(text):
        if float(c_s) > 0:
            rows.append({
                "d": sep.join((d8[:4], d8[4:6], d8[6:8])),
                "o": float(o_s), "h": float(h_s), "l": float(l_s), "c": float(c_s),
                "v": max(0, int(float(v_s))),
            })
    return sorted(rows, key=lambda x: x["d"])


def fetch_api_json(url, referer="https://m.stock.naver.com/"):
    """Parsed JSON, or None after a logged failure (Naver sometimes answers with an HTML page)."""
    try:
        return http_get(url, headers={**HEADERS, "Referer": referer}).json()
    except (requests.RequestException, ValueError) as exc:
        note_failure("naver api", exc)
        return None


def trend_url(code, size, before=""):
    """Daily investor flow, newest first. Naver returns sessions before `before` (YYYYMMDD) and leaves that
    session out, so page back with the oldest date received. Without `before` the latest session is included."""
    url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={size}"
    return f"{url}&bizdate={before}" if before else url


def trend_before(end_d8, today=None):
    """`before` value whose page still includes end_d8, across the longest market holiday."""
    today = today or datetime.now(timezone(timedelta(hours=9))).date()
    after = datetime.strptime(end_d8, "%Y%m%d").date() + timedelta(days=12)
    return after.strftime("%Y%m%d") if after < today else ""


def _parse_trend_items(items, seen_dates, out_rows):
    oldest_dt = None
    for r in items:
        dt = re.sub(r"\D", "", str(r.get("bizdate") or r.get("localTradedAt") or ""))[:8]
        if len(dt) != 8 or dt in seen_dates:
            continue
        seen_dates.add(dt)
        if oldest_dt is None or dt < oldest_dt:
            oldest_dt = dt
        f_buy = int(parse_num(r.get("foreignerPureBuyQuant")))
        i_buy = int(parse_num(r.get("organPureBuyQuant")))
        p_raw = r.get("individualPureBuyQuant")
        p_buy = int(parse_num(p_raw)) if p_raw is not None else -(f_buy + i_buy)
        out_rows.append({"date": dt, "foreign": f_buy, "inst": i_buy, "indiv": p_buy})
    return oldest_dt


def fetch_trend_for_low52(code, low52_date_str, candles):
    all_rows = []
    seen_dates = set()

    for page in range(1, MAX_TREND_PAGES + 1):
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={TREND_PAGE_SIZE}&page={page}"
        try:
            data = http_get(url, headers=HEADERS).json()
        except (requests.RequestException, ValueError) as exc:
            note_failure("investor flow", exc)
            break
        items = data if isinstance(data, list) else data.get("trends", data.get("items", []))
        if not items:
            break
        oldest_dt = _parse_trend_items(items, seen_dates, all_rows)
        if oldest_dt and low52_date_str and oldest_dt <= low52_date_str:
            break

    if low52_date_str and not any(r["date"] <= low52_date_str for r in all_rows):
        anchor_dt = low52_date_str
        for idx, c in enumerate(candles):
            if c["date"] == low52_date_str:
                post_idx = min(len(candles) - 1, idx + 12)
                anchor_dt = candles[post_idx]["date"]
                break
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=40&bizdate={anchor_dt}"
        try:
            data = http_get(url, headers=HEADERS).json()
            items = data if isinstance(data, list) else data.get("trends", data.get("items", []))
            if items:
                _parse_trend_items(items, seen_dates, all_rows)
        except (requests.RequestException, ValueError) as exc:
            note_failure("investor flow (low date)", exc)

    all_rows.sort(key=lambda x: x["date"], reverse=True)
    return all_rows


def calc_z_score(success_count, total_count, p0=0.50):
    if total_count <= 0:
        return 0.0
    p_hat = success_count / total_count
    denom = math.sqrt(p0 * (1.0 - p0) / total_count)
    return round((p_hat - p0) / denom, 2) if denom > 0 else 0.0


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-9 or norm_b <= 1e-9:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))
