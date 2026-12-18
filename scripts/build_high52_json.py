import concurrent.futures
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
import requests
from requests.adapters import HTTPAdapter

KST = timezone(timedelta(hours=9))
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Referer": "https://m.stock.naver.com/",
}
OUT_PATH = os.path.join("data", "high52_backtest.json")

HIGH_LOOKBACK_DAYS = 3
HIGH_PROXIMITY_PCT = 0.5
MAX_PCT_FROM_LOW = 25.0
MIN_POST_DAYS = 1
TREND_PAGE_SIZE = 60
MAX_TREND_PAGES = 6

ETF_OTHER_RE = re.compile(
    r"^(KODEX|TIGER|RISE|ACE|SOL|HANARO|KOSEF|ARIRANG|PLUS|TIMEFOLIO|KIWOOM|BNK|FOCUS|HERO|WOORI|KBSTAR|WON|1Q|KoAct|VITA|TREX|SMART|TRUSTON|KINDEX|UNICORN|MIGHTY|ITF|마이티|마이다스|에셋플러스|파워|히어로즈)\b|\b(ETF|ETN)\b|X클래스|크레딧",
    re.IGNORECASE,
)


def build_session(pool_size=40):
    session = requests.Session()
    session.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION = build_session(pool_size=40)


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
    is_etf = bool(ETF_OTHER_RE.search(n))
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
    return is_spac, is_preferred, is_reit, is_etf


def fetch_json(url, timeout=6):
    resp = SESSION.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_market_page(market, page, page_size=100):
    url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
    data = fetch_json(url, timeout=6)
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
        is_spac, is_preferred, is_reit, is_etf = classify_stock_type(code, name)
        rows.append({
            "code": code,
            "name": name,
            "market": "코스피" if market == "KOSPI" else "코스닥",
            "price": int(price),
            "diff": int(diff),
            "changePct": round(ratio, 2),
            "isSpac": is_spac,
            "isPreferred": is_preferred,
            "isReit": is_reit,
            "isEtf": is_etf,
        })
    return rows, int(data.get("totalCount", 0))


def fetch_all_stocks():
    page_size = 100
    page_tasks = []
    items = []

    for market in ("KOSPI", "KOSDAQ"):
        try:
            first_rows, total_count = fetch_market_page(market, 1, page_size)
        except Exception:
            continue
        items.extend(first_rows)
        total_pages = max(1, (int(total_count) + page_size - 1) // page_size)
        for page in range(2, min(total_pages, 50) + 1):
            page_tasks.append((market, page))

    if page_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futures = [ex.submit(fetch_market_page, mkt, pg, page_size) for mkt, pg in page_tasks]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    rows, _ = fut.result()
                    items.extend(rows)
                except Exception:
                    continue

    dedup = {}
    for it in items:
        dedup[it["code"]] = it
    return list(dedup.values())


def fetch_1y_candles(code, start_str, end_str):
    params = {
        "startDateTime": f"{start_str}0000",
        "endDateTime": f"{end_str}2359",
    }
    url = f"https://api.stock.naver.com/chart/domestic/item/{code}/day?{urlencode(params)}"
    try:
        data = fetch_json(url, timeout=6)
        rows = data if isinstance(data, list) else data.get("priceInfos", [])
        candles = []
        for r in rows:
            dt = re.sub(r"\D", "", str(r.get("localDate") or r.get("date") or ""))[:8]
            close = parse_num(r.get("closePrice") or r.get("close"))
            high = parse_num(r.get("highPrice") or r.get("high") or close)
            low = parse_num(r.get("lowPrice") or r.get("low") or close)
            vol = parse_num(r.get("accumulatedTradingVolume") or r.get("volume"))
            if len(dt) == 8 and close > 0:
                candles.append({"date": dt, "close": close, "high": high, "low": low, "vol": vol})
        return candles
    except Exception:
        return []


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
            data = fetch_json(url, timeout=6)
        except Exception:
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
            data = fetch_json(url, timeout=6)
            items = data if isinstance(data, list) else data.get("trends", data.get("items", []))
            if items:
                _parse_trend_items(items, seen_dates, all_rows)
        except Exception:
            pass

    all_rows.sort(key=lambda x: x["date"], reverse=True)
    return all_rows


def calc_z_score(success_count, total_count, p0=0.50):
    if total_count <= 0:
        return 0.0
    p_hat = success_count / total_count
    denom = math.sqrt(p0 * (1.0 - p0) / total_count)
    return round((p_hat - p0) / denom, 2) if denom > 0 else 0.0


def analyze_low52_turnaround(candles, trend, low_idx):
    if not candles or not trend or low_idx < 0 or low_idx >= len(candles):
        return None

    trend_by_date = {r["date"]: r for r in trend}
    vol_by_date = {c["date"]: (c["vol"] if c["vol"] > 0 else 1.0) for c in candles}

    pre_f_days = pre_i_days = pre_cnt = 0
    pre_f_net = pre_i_net = pre_vol = 0.0
    for offset in range(-5, 0):
        idx = low_idx + offset
        if idx < 0 or idx >= len(candles):
            continue
        dt = candles[idx]["date"]
        t = trend_by_date.get(dt)
        if not t:
            continue
        pre_cnt += 1
        if t["foreign"] > 0:
            pre_f_days += 1
        if t["inst"] > 0:
            pre_i_days += 1
        pre_f_net += t["foreign"]
        pre_i_net += t["inst"]
        pre_vol += vol_by_date.get(dt, 1.0)

    post_f_days = post_i_days = post_cnt = 0
    post_f_net = post_i_net = post_vol = 0.0
    for offset in range(0, 6):
        idx = low_idx + offset
        if idx < 0 or idx >= len(candles):
            continue
        dt = candles[idx]["date"]
        t = trend_by_date.get(dt)
        if not t:
            continue
        post_cnt += 1
        if t["foreign"] > 0:
            post_f_days += 1
        if t["inst"] > 0:
            post_i_days += 1
        post_f_net += t["foreign"]
        post_i_net += t["inst"]
        post_vol += vol_by_date.get(dt, 1.0)

    if pre_cnt == 0 or post_cnt < MIN_POST_DAYS:
        return None

    pre_dual_int = ((pre_f_net + pre_i_net) / pre_vol) * 100.0 if pre_vol > 0 else 0.0
    post_dual_int = ((post_f_net + post_i_net) / post_vol) * 100.0 if post_vol > 0 else 0.0
    delta_dual_int = post_dual_int - pre_dual_int

    pre_rate = (((pre_f_days + pre_i_days) / (pre_cnt * 2)) * 100.0) if pre_cnt else 0.0
    post_rate = (((post_f_days + post_i_days) / (post_cnt * 2)) * 100.0) if post_cnt else 0.0

    pre_comp = pre_rate * 0.35
    post_comp = post_rate * 0.35
    int_comp = min(max((post_dual_int + 3.0) * 1.5, 0.0), 15.0)
    delta_comp = min(max((delta_dual_int + 3.0) * 1.5, 0.0), 15.0)
    turnaround_score = round(min(100.0, max(0.0, pre_comp + post_comp + int_comp + delta_comp)), 1)

    return {
        "preDays": pre_cnt,
        "postDays": post_cnt,
        "preForeignBuyDays": pre_f_days,
        "preInstBuyDays": pre_i_days,
        "postForeignBuyDays": post_f_days,
        "postInstBuyDays": post_i_days,
        "preForeignRate": round((pre_f_days / pre_cnt) * 100.0, 1),
        "preInstRate": round((pre_i_days / pre_cnt) * 100.0, 1),
        "postForeignRate": round((post_f_days / post_cnt) * 100.0, 1),
        "postInstRate": round((post_i_days / post_cnt) * 100.0, 1),
        "preDualIntensity": round(pre_dual_int, 2),
        "postDualIntensity": round(post_dual_int, 2),
        "deltaDualIntensity": round(delta_dual_int, 2),
        "turnaroundScore": turnaround_score,
    }


def build_vector(win):
    return [
        float(win.get("preForeignRate", 0.0)) / 100.0,
        float(win.get("preInstRate", 0.0)) / 100.0,
        float(win.get("postForeignRate", 0.0)) / 100.0,
        float(win.get("postInstRate", 0.0)) / 100.0,
        math.tanh(float(win.get("preDualIntensity", 0.0)) / 10.0),
        math.tanh(float(win.get("postDualIntensity", 0.0)) / 10.0),
        math.tanh(float(win.get("deltaDualIntensity", 0.0)) / 10.0),
    ]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def main():
    now_kst = datetime.now(KST)
    start_str = (now_kst - timedelta(days=366)).strftime("%Y%m%d")
    end_str = now_kst.strftime("%Y%m%d")

    all_stocks = fetch_all_stocks()
    clean_stocks = [
        s for s in all_stocks
        if not s["isSpac"] and not s["isPreferred"] and not s["isReit"] and not s["isEtf"]
    ]
    all_scanned = []

    def scan_stock(stock):
        candles = fetch_1y_candles(stock["code"], start_str, end_str)
        if len(candles) < 60:
            return None

        high_idx = max(range(len(candles)), key=lambda i: candles[i]["high"])
        high52_price = candles[high_idx]["high"]
        if high52_price <= 0:
            return None

        recent_slice = candles[-HIGH_LOOKBACK_DAYS:]
        recent_max_high = max(c["high"] for c in recent_slice)
        is_recent_high52 = recent_max_high >= high52_price * (1.0 - HIGH_PROXIMITY_PCT / 100.0)
        high_hit_candle = max(recent_slice, key=lambda c: c["high"])
        high52_date = high_hit_candle["date"]

        low_idx = min(range(len(candles)), key=lambda i: candles[i]["low"])
        low52_price = candles[low_idx]["low"]
        low52_date = candles[low_idx]["date"]
        if low52_price <= 0:
            return None

        pct_from_low = round(((stock["price"] - low52_price) / low52_price) * 100.0, 1)
        rally_pct = round(((high52_price - low52_price) / low52_price) * 100.0, 1)
        sparkline = [int(c["close"]) for c in candles[-20:] if c.get("close", 0) > 0]

        return {
            "stock": stock,
            "candles": candles,
            "lowIdx": low_idx,
            "highIdx": high_idx,
            "isRecentHigh52": is_recent_high52,
            "low52Price": int(low52_price),
            "low52DateRaw": low52_date,
            "low52Date": f"{low52_date[:4]}.{low52_date[4:6]}.{low52_date[6:8]}",
            "high52Price": int(high52_price),
            "high52Date": f"{high52_date[:4]}.{high52_date[4:6]}.{high52_date[6:8]}",
            "pctFromLow": pct_from_low,
            "rallyPct": rally_pct,
            "daysLowToHigh": max(0, high_idx - low_idx),
            "sparkline": sparkline,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for meta in ex.map(scan_stock, clean_stocks):
            if meta:
                all_scanned.append(meta)

    high_targets = [m for m in all_scanned if m["isRecentHigh52"] and m["lowIdx"] < m["highIdx"]]
    high_codes = {m["stock"]["code"] for m in high_targets}

    similar_pool = [
        m for m in all_scanned
        if m["stock"]["code"] not in high_codes and 0.0 <= m["pctFromLow"] <= MAX_PCT_FROM_LOW
    ]
    similar_pool.sort(key=lambda m: (m["pctFromLow"], -m["lowIdx"]))
    similar_pool = similar_pool[:160]

    results = []

    def enrich_high(meta):
        stock = meta["stock"]
        trend = fetch_trend_for_low52(stock["code"], meta["low52DateRaw"], meta["candles"])
        win = analyze_low52_turnaround(meta["candles"], trend, meta["lowIdx"]) if trend else None
        if not win:
            return None
        return {
            "code": stock["code"],
            "name": stock["name"],
            "market": stock["market"],
            "price": stock["price"],
            "changePct": stock["changePct"],
            "isSpac": False,
            "isPreferred": False,
            "isReit": False,
            "isEtf": False,
            "high52Price": meta["high52Price"],
            "high52Date": meta["high52Date"],
            "low52Price": meta["low52Price"],
            "low52Date": meta["low52Date"],
            "pctFromLow": meta["pctFromLow"],
            "rallyPct": meta["rallyPct"],
            "daysLowToHigh": meta["daysLowToHigh"],
            "sparkline": meta["sparkline"],
            "turnaroundScore": win["turnaroundScore"],
            "eventWindow": win,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for r in ex.map(enrich_high, high_targets):
            if r:
                results.append(r)

    wins = [x["eventWindow"] for x in results if x.get("eventWindow")]
    ref_vectors = [build_vector(w) for w in wins]
    if ref_vectors:
        vlen = len(ref_vectors[0])
        ref_centroid = [sum(v[i] for v in ref_vectors) / len(ref_vectors) for i in range(vlen)]
    else:
        ref_centroid = [0.55, 0.50, 0.60, 0.55, 0.2, 0.3, 0.15]

    pre_f_sum = sum(w["preForeignBuyDays"] for w in wins)
    pre_i_sum = sum(w["preInstBuyDays"] for w in wins)
    pre_d_sum = sum(w["preDays"] for w in wins)

    post_f_sum = sum(w["postForeignBuyDays"] for w in wins)
    post_i_sum = sum(w["postInstBuyDays"] for w in wins)
    post_d_sum = sum(w["postDays"] for w in wins)

    pre_avg_days = round((pre_f_sum + pre_i_sum) / len(wins), 2) if wins else 0.0
    post_avg_days = round((post_f_sum + post_i_sum) / len(wins), 2) if wins else 0.0
    pre_f_z = calc_z_score(pre_f_sum, pre_d_sum, p0=0.50) if pre_d_sum else 0.0
    post_f_z = calc_z_score(post_f_sum, post_d_sum, p0=0.50) if post_d_sum else 0.0
    avg_delta_int = round(sum(w["deltaDualIntensity"] for w in wins) / len(wins), 2) if wins else 0.0
    avg_rally = round(sum(x["rallyPct"] for x in results) / len(results), 1) if results else 0.0
    ref_turnaround = round(sum(w["turnaroundScore"] for w in wins) / len(wins), 1) if wins else 50.0

    similar_results = []

    def enrich_similar(meta):
        stock = meta["stock"]
        trend = fetch_trend_for_low52(stock["code"], meta["low52DateRaw"], meta["candles"])
        win = analyze_low52_turnaround(meta["candles"], trend, meta["lowIdx"]) if trend else None
        if not win:
            return None

        sim = cosine_similarity(build_vector(win), ref_centroid)
        proximity_bonus = max(0.0, MAX_PCT_FROM_LOW - meta["pctFromLow"]) * 0.25
        sim_score = round(min(100.0, sim * 92.0 + proximity_bonus), 1)

        return {
            "code": stock["code"],
            "name": stock["name"],
            "market": stock["market"],
            "price": stock["price"],
            "changePct": stock["changePct"],
            "isSpac": False,
            "isPreferred": False,
            "isReit": False,
            "isEtf": False,
            "high52Price": meta["high52Price"],
            "high52Date": meta["high52Date"],
            "low52Price": meta["low52Price"],
            "low52Date": meta["low52Date"],
            "pctFromLow": meta["pctFromLow"],
            "rallyPct": meta["rallyPct"],
            "daysLowToHigh": meta["daysLowToHigh"],
            "sparkline": meta["sparkline"],
            "turnaroundScore": win["turnaroundScore"],
            "similarityScore": sim_score,
            "eventWindow": win,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for sr in ex.map(enrich_similar, similar_pool):
            if sr:
                similar_results.append(sr)

    similar_results.sort(key=lambda x: (x["similarityScore"], x["turnaroundScore"]), reverse=True)
    results.sort(key=lambda x: (x["turnaroundScore"], x["rallyPct"]), reverse=True)

    payload = {
        "summary": {
            "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
            "highLookbackDays": HIGH_LOOKBACK_DAYS,
            "totalScanned": len(all_stocks),
            "cleanEquityCount": len(clean_stocks),
            "totalHigh52Count": len(results),
            "commonHigh52Count": len(results),
            "matchedWindowCount": len(wins),
            "similarCount": len(similar_results),
            "preAvgCombinedDays": pre_avg_days,
            "postAvgCombinedDays": post_avg_days,
            "preForeignZ": pre_f_z,
            "postForeignZ": post_f_z,
            "avgDeltaIntensity": avg_delta_int,
            "avgRallyPct": avg_rally,
            "refTurnaroundScore": ref_turnaround,
        },
        "items": results,
        "similarStocks": similar_results[:80],
    }

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
