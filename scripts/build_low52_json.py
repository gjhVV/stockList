import concurrent.futures
import json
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
OUT_PATH = os.path.join("data", "low52_signals.json")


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
        return 0
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = re.sub(r"[^\d.\-]", "", str(val).replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return 0


def fetch_json(url, timeout=5):
    resp = SESSION.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_market_page(market, page, page_size=100):
    url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
    data = fetch_json(url, timeout=5)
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
        capped_total = min(total_count, 3000)
        total_pages = (capped_total + page_size - 1) // page_size
        for page in range(2, total_pages + 1):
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
        data = fetch_json(url, timeout=5)
        rows = data if isinstance(data, list) else data.get("priceInfos", [])
        candles = []
        for r in rows:
            dt = str(r.get("localDate") or r.get("date") or "").strip()
            close = parse_num(r.get("closePrice") or r.get("close"))
            low = parse_num(r.get("lowPrice") or r.get("low") or close)
            vol = parse_num(r.get("accumulatedTradingVolume") or r.get("volume"))
            if dt and close > 0:
                candles.append({"date": dt, "close": close, "low": low, "vol": vol})
        return candles
    except Exception:
        return []


def fetch_trend(code, page_size=15):
    url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={page_size}&page=1"
    try:
        data = fetch_json(url, timeout=5)
        items = data if isinstance(data, list) else data.get("trends", data.get("items", []))
        rows = []
        for r in items:
            dt = str(r.get("bizdate") or r.get("localTradedAt") or "").strip()
            if not dt:
                continue
            f_buy = int(parse_num(r.get("foreignerPureBuyQuant")))
            i_buy = int(parse_num(r.get("organPureBuyQuant")))
            p_raw = r.get("individualPureBuyQuant")
            p_buy = int(parse_num(p_raw)) if p_raw is not None else -(f_buy + i_buy)
            rows.append({"date": dt, "foreign": f_buy, "inst": i_buy, "indiv": p_buy})
        return rows
    except Exception:
        return []


def load_previous_by_code():
    if not os.path.exists(OUT_PATH):
        return {}
    try:
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            prev = json.load(f)
        mapping = {}
        for item in prev.get("candidates", []) + prev.get("upperLimitSamples", []):
            if item.get("code"):
                mapping[item["code"]] = item
        return mapping
    except Exception:
        return {}


def main():
    now_kst = datetime.now(KST)
    start_str = (now_kst - timedelta(days=366)).strftime("%Y%m%d")
    end_str = now_kst.strftime("%Y%m%d")

    stocks = fetch_all_stocks()
    prev_map = load_previous_by_code()
    print(f"[INFO] Loaded {len(stocks)} stocks")

    filtered_for_trend = []
    analyzed = []
    seen_codes = set()

    def scan_low52(stock):
        candles = fetch_1y_candles(stock["code"], start_str, end_str)
        if len(candles) < 30:
            return None
        low_idx = min(range(len(candles)), key=lambda i: candles[i]["low"])
        low52_price = candles[low_idx]["low"]
        low52_date = candles[low_idx]["date"]
        if low52_price <= 0:
            return None
        pct_from_low = round(((stock["price"] - low52_price) / low52_price) * 100, 2)
        is_upper_limit = stock["changePct"] >= 29.0
        if not is_upper_limit and pct_from_low > 25.0:
            return None
        vol10 = sum(c["vol"] for c in candles[-10:]) or 1
        sparkline = [int(c["close"]) for c in candles[-20:] if c.get("close", 0) > 0]
        return {
            "stock": stock,
            "low52Price": int(low52_price),
            "low52Date": f"{low52_date[:4]}.{low52_date[4:6]}.{low52_date[6:8]}",
            "pctFromLow": pct_from_low,
            "isUpperLimit": is_upper_limit,
            "vol10": vol10,
            "sparkline": sparkline,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for meta in ex.map(scan_low52, stocks):
            if meta:
                filtered_for_trend.append(meta)

    def enrich_trend(meta):
        stock = meta["stock"]
        code = stock["code"]
        prev = prev_map.get(code) or {}
        sparkline = meta["sparkline"] or prev.get("sparkline") or []
        trend = fetch_trend(code, page_size=15)

        if len(trend) < 5:
            if prev:
                return {
                    **prev,
                    "price": stock["price"],
                    "changePct": stock["changePct"],
                    "isUpperLimit": meta["isUpperLimit"],
                    "sparkline": sparkline,
                }
            return None

        recent10 = trend[:10]
        recent5 = trend[:5]

        f_buy_days10 = sum(1 for r in recent10 if r["foreign"] > 0)
        i_buy_days10 = sum(1 for r in recent10 if r["inst"] > 0)
        both_buy_days10 = sum(1 for r in recent10 if r["foreign"] > 0 and r["inst"] > 0)

        f_buy_days5 = sum(1 for r in recent5 if r["foreign"] > 0)
        i_buy_days5 = sum(1 for r in recent5 if r["inst"] > 0)

        f_net10 = sum(r["foreign"] for r in recent10)
        i_net10 = sum(r["inst"] for r in recent10)
        f_net5 = sum(r["foreign"] for r in recent5)
        i_net5 = sum(r["inst"] for r in recent5)
        vol10 = meta["vol10"]

        f_intensity10 = round((f_net10 / vol10) * 100, 2)
        i_intensity10 = round((i_net10 / vol10) * 100, 2)
        dual_intensity10 = round(((f_net10 + i_net10) / vol10) * 100, 2)

        f_prob10 = round((f_buy_days10 / len(recent10)) * 100)
        i_prob10 = round((i_buy_days10 / len(recent10)) * 100)

        proximity_bonus = max(0, 25 - max(0, meta["pctFromLow"]))
        recent5_bonus = ((f_buy_days5 + i_buy_days5) / 10.0) * 8.0
        score = round(
            (f_prob10 * 0.28)
            + (i_prob10 * 0.28)
            + (min(max(dual_intensity10, -5), 10) * 2.4)
            + (proximity_bonus * 0.6)
            + (both_buy_days10 * 2.5)
            + recent5_bonus,
            1,
        )

        return {
            "code": code,
            "name": stock["name"],
            "market": stock["market"],
            "price": stock["price"],
            "changePct": stock["changePct"],
            "low52Price": meta["low52Price"],
            "low52Date": meta["low52Date"],
            "pctFromLow": meta["pctFromLow"],
            "isUpperLimit": meta["isUpperLimit"],
            "sparkline": sparkline,
            "foreignBuyDays10": f_buy_days10,
            "instBuyDays10": i_buy_days10,
            "bothBuyDays10": both_buy_days10,
            "foreignProbPct": f_prob10,
            "instProbPct": i_prob10,
            "foreignBuyDays5": f_buy_days5,
            "instBuyDays5": i_buy_days5,
            "foreignNet5": f_net5,
            "instNet5": i_net5,
            "foreignNet10": f_net10,
            "instNet10": i_net10,
            "foreignIntensityPct": f_intensity10,
            "instIntensityPct": i_intensity10,
            "dualIntensityPct": dual_intensity10,
            "score": score,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for res in ex.map(enrich_trend, filtered_for_trend):
            if res and res["code"] not in seen_codes:
                seen_codes.add(res["code"])
                analyzed.append(res)

    upper_samples = [x for x in analyzed if x["isUpperLimit"]]
    candidates = [
        x for x in analyzed
        if not x["isUpperLimit"] and 0 <= x["pctFromLow"] <= 25.0
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)

    summary = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "totalScanned": len(stocks),
        "upperLimitCount": len(upper_samples),
        "candidateCount": len(candidates),
        "upperAvgForeignProb": round(
            sum(x["foreignProbPct"] for x in upper_samples) / len(upper_samples), 1
        ) if upper_samples else 0,
        "upperAvgInstProb": round(
            sum(x["instProbPct"] for x in upper_samples) / len(upper_samples), 1
        ) if upper_samples else 0,
        "upperAvgDualIntensity": round(
            sum(x["dualIntensityPct"] for x in upper_samples) / len(upper_samples), 2
        ) if upper_samples else 0,
    }

    payload = {
        "summary": summary,
        "upperLimitSamples": upper_samples[:50],
        "candidates": candidates[:200],
    }

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Saved {OUT_PATH} (upper={len(upper_samples)}, candidates={len(candidates)})")


if __name__ == "__main__":
    main()
