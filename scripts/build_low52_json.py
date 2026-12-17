import concurrent.futures
import json
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
import requests

KST = timezone(timedelta(hours=9))
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Referer": "https://m.stock.naver.com/",
}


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


def fetch_json(url, timeout=8):
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_all_stocks():
    items = []
    page_size = 100
    for market in ["KOSPI", "KOSDAQ"]:
        try:
            first = fetch_json(
                f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page=1&pageSize={page_size}"
            )
        except Exception:
            continue
        total = min(int(first.get("totalCount", 0)), 3000)
        total_pages = (total + page_size - 1) // page_size

        def parse_page(data):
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
            return rows

        items.extend(parse_page(first))
        for page in range(2, total_pages + 1):
            try:
                data = fetch_json(
                    f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page={page}&pageSize={page_size}"
                )
                items.extend(parse_page(data))
            except Exception:
                continue

    dedup = {}
    for it in items:
        dedup[it["code"]] = it
    return list(dedup.values())


def fetch_1y_candles(code):
    now = datetime.now(KST)
    start = now - timedelta(days=370)
    params = {
        "startDateTime": start.strftime("%Y%m%d") + "0000",
        "endDateTime": now.strftime("%Y%m%d") + "2359",
    }
    url = f"https://api.stock.naver.com/chart/domestic/item/{code}/day?{urlencode(params)}"
    try:
        data = fetch_json(url, timeout=8)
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


def fetch_trend(code, page_size=20):
    url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={page_size}&page=1"
    try:
        data = fetch_json(url, timeout=8)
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


def analyze_stock(stock):
    code = stock["code"]
    candles = fetch_1y_candles(code)
    if len(candles) < 30:
        return None

    low_idx = min(range(len(candles)), key=lambda i: candles[i]["low"])
    low52_price = candles[low_idx]["low"]
    low52_date = candles[low_idx]["date"]
    if low52_price <= 0:
        return None

    pct_from_low = round(((stock["price"] - low52_price) / low52_price) * 100, 2)
    is_upper_limit = stock["changePct"] >= 29.0

    # 상한가 종목이거나 52주 최저가 대비 +25% 이내인 종목만 수급 상세 분석
    if not is_upper_limit and pct_from_low > 25.0:
        return None

    trend = fetch_trend(code, page_size=20)
    if len(trend) < 5:
        return None

    # 최근 10거래일 기준 수급 확률(순매수일 비중) 및 강도 계산
    recent10 = trend[:10]
    f_buy_days = sum(1 for r in recent10 if r["foreign"] > 0)
    i_buy_days = sum(1 for r in recent10 if r["inst"] > 0)
    both_buy_days = sum(1 for r in recent10 if r["foreign"] > 0 and r["inst"] > 0)

    f_net10 = sum(r["foreign"] for r in recent10)
    i_net10 = sum(r["inst"] for r in recent10)
    vol10 = sum(c["vol"] for c in candles[-10:]) or 1

    f_intensity = round((f_net10 / vol10) * 100, 2)
    i_intensity = round((i_net10 / vol10) * 100, 2)
    dual_intensity = round(((f_net10 + i_net10) / vol10) * 100, 2)

    f_prob = round((f_buy_days / len(recent10)) * 100)
    i_prob = round((i_buy_days / len(recent10)) * 100)

    # 종합 점수: 수급 확률 + 강도 + 저점 근접도
    proximity_bonus = max(0, 25 - max(0, pct_from_low))
    score = round(
        (f_prob * 0.30)
        + (i_prob * 0.30)
        + (min(max(dual_intensity, -5), 10) * 2.5)
        + (proximity_bonus * 0.6)
        + (both_buy_days * 3),
        1,
    )

    return {
        "code": code,
        "name": stock["name"],
        "market": stock["market"],
        "price": stock["price"],
        "changePct": stock["changePct"],
        "low52Price": int(low52_price),
        "low52Date": f"{low52_date[:4]}.{low52_date[4:6]}.{low52_date[6:8]}",
        "pctFromLow": pct_from_low,
        "isUpperLimit": is_upper_limit,
        "foreignBuyDays10": f_buy_days,
        "instBuyDays10": i_buy_days,
        "bothBuyDays10": both_buy_days,
        "foreignProbPct": f_prob,
        "instProbPct": i_prob,
        "foreignNet10": f_net10,
        "instNet10": i_net10,
        "foreignIntensityPct": f_intensity,
        "instIntensityPct": i_intensity,
        "dualIntensityPct": dual_intensity,
        "score": score,
    }


def main():
    now_kst = datetime.now(KST)
    stocks = fetch_all_stocks()
    print(f"[INFO] Loaded {len(stocks)} stocks")

    analyzed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(analyze_stock, stocks):
            if res:
                analyzed.append(res)

    upper_samples = [x for x in analyzed if x["isUpperLimit"]]
    candidates = [
        x for x in analyzed
        if not x["isUpperLimit"] and 0 <= x["pctFromLow"] <= 25.0
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)

    # 상한가 표본의 52주 저점 대비 평균 위치 및 수급 확률 요약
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
    out_path = os.path.join("data", "low52_signals.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Saved {out_path} (upper={len(upper_samples)}, candidates={len(candidates)})")


if __name__ == "__main__":
    main()
