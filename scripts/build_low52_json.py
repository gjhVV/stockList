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
OUT_PATH = os.path.join("data", "low52_signals.json")
UPPER_LOOKBACK_DAYS = 5
TOP_SURGE_EXTRA_COUNT = 5
TREND_PAGE_SIZE = 60
MAX_TREND_PAGES = 6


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


def classify_stock_type(code, name):
    n = str(name or "").strip()
    c = str(code or "").strip().upper()
    is_spac = bool(re.search(r"(스팩|기업인수|SPAC)", n, re.IGNORECASE))
    is_preferred = (
        bool(re.search(r"(\d*우[A-Z]?|우선주)$", n))
        or (len(c) == 6 and c[-1] != "0" and c.isdigit())
        or (len(c) == 6 and c[-1] in ("K", "L", "M", "G", "H"))
    )
    return is_spac, is_preferred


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
        is_spac, is_preferred = classify_stock_type(code, name)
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
        data = fetch_json(url, timeout=6)
        rows = data if isinstance(data, list) else data.get("priceInfos", [])
        candles = []
        for r in rows:
            dt = re.sub(r"\D", "", str(r.get("localDate") or r.get("date") or ""))[:8]
            close = parse_num(r.get("closePrice") or r.get("close"))
            low = parse_num(r.get("lowPrice") or r.get("low") or close)
            vol = parse_num(r.get("accumulatedTradingVolume") or r.get("volume"))
            if len(dt) == 8 and close > 0:
                candles.append({"date": dt, "close": close, "low": low, "vol": vol})
        return candles
    except Exception:
        return []


def inspect_upper_and_return(candles, today_change_pct, lookback_days=UPPER_LOOKBACK_DAYS):
    is_upper = today_change_pct >= 29.0
    upper_date = candles[-1]["date"] if (is_upper and candles) else ""
    ret5d = 0.0

    if len(candles) >= 2:
        start_idx = max(1, len(candles) - lookback_days)
        for i in range(start_idx, len(candles)):
            prev_close = candles[i - 1]["close"]
            cur_close = candles[i]["close"]
            if prev_close > 0:
                pct = ((cur_close - prev_close) / prev_close) * 100.0
                if pct >= 29.0:
                    is_upper = True
                    upper_date = candles[i]["date"]
        base_idx = max(0, len(candles) - 1 - lookback_days)
        base_close = candles[base_idx]["close"]
        last_close = candles[-1]["close"]
        if base_close > 0:
            ret5d = ((last_close - base_close) / base_close) * 100.0

    return is_upper, upper_date, round(ret5d, 2)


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
    """최근 10일 수급과 함께 low52_date_str 전후 수급을 확보한다."""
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

    # 과거 날짜가 페이지 조회에 잡히지 않은 경우 low52 이후 10거래일 시점을 bizdate로 직접 역조회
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
    if denom <= 0:
        return 0.0
    return round((p_hat - p0) / denom, 2)


def summarize_low52_event_window(candles, trend, low_idx):
    if not candles or not trend or low_idx < 0 or low_idx >= len(candles):
        return None

    trend_by_date = {r["date"]: r for r in trend}
    vol_by_date = {c["date"]: (c["vol"] if c["vol"] > 0 else 1.0) for c in candles}

    pre_f_days, pre_i_days, pre_f_net, pre_i_net, pre_vol, pre_cnt = 0, 0, 0, 0, 0.0, 0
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

    post_f_days, post_i_days, post_f_net, post_i_net, post_vol, post_cnt = 0, 0, 0, 0, 0.0, 0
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

    if pre_cnt == 0 and post_cnt == 0:
        return None

    pre_f_rate = (pre_f_days / pre_cnt) * 100.0 if pre_cnt else 0.0
    pre_i_rate = (pre_i_days / pre_cnt) * 100.0 if pre_cnt else 0.0
    post_f_rate = (post_f_days / post_cnt) * 100.0 if post_cnt else 0.0
    post_i_rate = (post_i_days / post_cnt) * 100.0 if post_cnt else 0.0

    pre_f_int = (pre_f_net / pre_vol) * 100.0 if pre_vol > 0 else 0.0
    pre_i_int = (pre_i_net / pre_vol) * 100.0 if pre_vol > 0 else 0.0
    post_f_int = (post_f_net / post_vol) * 100.0 if post_vol > 0 else 0.0
    post_i_int = (post_i_net / post_vol) * 100.0 if post_vol > 0 else 0.0

    pre_dual_int = ((pre_f_net + pre_i_net) / pre_vol) * 100.0 if pre_vol > 0 else 0.0
    post_dual_int = ((post_f_net + post_i_net) / post_vol) * 100.0 if post_vol > 0 else 0.0

    pre_f_z = calc_z_score(pre_f_days, pre_cnt, p0=0.50)
    pre_i_z = calc_z_score(pre_i_days, pre_cnt, p0=0.50)
    pre_combined_rate = round((pre_f_rate + pre_i_rate) / 2.0, 1)

    prob_component = (pre_f_rate * 0.25) + (pre_i_rate * 0.20)
    z_component = (max(-2.0, min(pre_f_z, 3.0)) + 2.0) * 4.5 + (max(-2.0, min(pre_i_z, 3.0)) + 2.0) * 2.5
    int_component = min(max(pre_dual_int + 5.0, 0.0), 15.0) * 1.1
    delta_component = min(max((post_dual_int - pre_dual_int) + 5.0, 0.0), 15.0) * 0.6
    low52_strength = round(min(100.0, max(0.0, prob_component + z_component + int_component + delta_component)), 1)

    days_since_low = max(0, (len(candles) - 1) - low_idx)

    return {
        "preDays": pre_cnt,
        "postDays": post_cnt,
        "daysSinceLow": days_since_low,
        "preForeignBuyDays": pre_f_days,
        "preInstBuyDays": pre_i_days,
        "preForeignRate": round(pre_f_rate, 1),
        "preInstRate": round(pre_i_rate, 1),
        "preCombinedRate": pre_combined_rate,
        "preForeignZ": pre_f_z,
        "preInstZ": pre_i_z,
        "postForeignRate": round(post_f_rate, 1),
        "postInstRate": round(post_i_rate, 1),
        "deltaForeignRate": round(post_f_rate - pre_f_rate, 1),
        "deltaInstRate": round(post_i_rate - pre_i_rate, 1),
        "deltaForeignIntensity": round(post_f_int - pre_f_int, 2),
        "deltaInstIntensity": round(post_i_int - pre_i_int, 2),
        "preDualIntensity": round(pre_dual_int, 2),
        "postDualIntensity": round(post_dual_int, 2),
        "deltaDualIntensity": round(post_dual_int - pre_dual_int, 2),
        "low52StrengthScore": low52_strength,
    }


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

    scanned_meta = []

    def scan_stock(stock):
        candles = fetch_1y_candles(stock["code"], start_str, end_str)
        if len(candles) < 30:
            return None
        low_idx = min(range(len(candles)), key=lambda i: candles[i]["low"])
        low52_price = candles[low_idx]["low"]
        low52_date = candles[low_idx]["date"]
        if low52_price <= 0:
            return None

        pct_from_low = round(((stock["price"] - low52_price) / low52_price) * 100, 2)
        is_upper, upper_date, ret5d = inspect_upper_and_return(
            candles, stock["changePct"], UPPER_LOOKBACK_DAYS
        )

        vol10 = sum(c["vol"] for c in candles[-10:]) or 1
        sparkline = [int(c["close"]) for c in candles[-20:] if c.get("close", 0) > 0]
        return {
            "stock": stock,
            "candles": candles,
            "lowIdx": low_idx,
            "low52Price": int(low52_price),
            "low52DateRaw": low52_date,
            "low52Date": f"{low52_date[:4]}.{low52_date[4:6]}.{low52_date[6:8]}",
            "pctFromLow": pct_from_low,
            "isUpperLimit": is_upper,
            "upperDate": upper_date,
            "ret5d": ret5d,
            "vol10": vol10,
            "sparkline": sparkline,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for meta in ex.map(scan_stock, stocks):
            if meta:
                scanned_meta.append(meta)

    non_upper_pool = [m for m in scanned_meta if not m["isUpperLimit"]]
    non_upper_pool.sort(key=lambda m: (m["ret5d"], m["stock"]["changePct"]), reverse=True)
    top5_extra_codes = {m["stock"]["code"] for m in non_upper_pool[:TOP_SURGE_EXTRA_COUNT]}

    for m in scanned_meta:
        m["isTop5Surge"] = m["stock"]["code"] in top5_extra_codes

    filtered_meta = [
        m for m in scanned_meta
        if m["isUpperLimit"] or m["isTop5Surge"] or m["pctFromLow"] <= 25.0
    ]

    raw_records = []
    seen_codes = set()

    def enrich_record(meta):
        stock = meta["stock"]
        code = stock["code"]
        prev = prev_map.get(code) or {}
        sparkline = meta["sparkline"] or prev.get("sparkline") or []
        trend = fetch_trend_for_low52(code, meta["low52DateRaw"], meta["candles"])

        if len(trend) < 5:
            if prev:
                return {
                    **prev,
                    "price": stock["price"],
                    "changePct": stock["changePct"],
                    "isUpperLimit": meta["isUpperLimit"],
                    "isTop5Surge": meta["isTop5Surge"],
                    "isSpac": stock["isSpac"],
                    "isPreferred": stock["isPreferred"],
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
        both_buy_days5 = sum(1 for r in recent5 if r["foreign"] > 0 and r["inst"] > 0)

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

        event_win = summarize_low52_event_window(meta["candles"], trend, meta["lowIdx"])
        low52_strength = event_win["low52StrengthScore"] if event_win else 0.0

        return {
            "code": code,
            "name": stock["name"],
            "market": stock["market"],
            "price": stock["price"],
            "changePct": stock["changePct"],
            "ret5d": meta["ret5d"],
            "low52Price": meta["low52Price"],
            "low52Date": meta["low52Date"],
            "pctFromLow": meta["pctFromLow"],
            "isUpperLimit": meta["isUpperLimit"],
            "isTop5Surge": meta["isTop5Surge"],
            "upperDate": meta["upperDate"],
            "isSpac": stock["isSpac"],
            "isPreferred": stock["isPreferred"],
            "sparkline": sparkline,
            "foreignBuyDays10": f_buy_days10,
            "instBuyDays10": i_buy_days10,
            "bothBuyDays10": both_buy_days10,
            "foreignProbPct": f_prob10,
            "instProbPct": i_prob10,
            "foreignBuyDays5": f_buy_days5,
            "instBuyDays5": i_buy_days5,
            "bothBuyDays5": both_buy_days5,
            "foreignNet5": f_net5,
            "instNet5": i_net5,
            "foreignNet10": f_net10,
            "instNet10": i_net10,
            "foreignIntensityPct": f_intensity10,
            "instIntensityPct": i_intensity10,
            "dualIntensityPct": dual_intensity10,
            "low52StrengthScore": low52_strength,
            "eventWindow": event_win,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(enrich_record, filtered_meta):
            if res and res["code"] not in seen_codes:
                seen_codes.add(res["code"])
                raw_records.append(res)

    upper_only = [x for x in raw_records if x["isUpperLimit"]]
    extra5_only = [x for x in raw_records if not x["isUpperLimit"] and x.get("isTop5Surge")]
    extra5_only.sort(key=lambda x: (x.get("ret5d", 0), x.get("changePct", 0)), reverse=True)
    extra5_only = extra5_only[:TOP_SURGE_EXTRA_COUNT]

    pattern_samples = upper_only + extra5_only
    common_pattern = [x for x in pattern_samples if not x["isSpac"] and not x["isPreferred"]]
    stat_basis = common_pattern if common_pattern else pattern_samples
    win_samples = [x["eventWindow"] for x in stat_basis if x.get("eventWindow")]

    ref_f_prob = (
        sum(x["foreignProbPct"] for x in stat_basis) / len(stat_basis)
        if stat_basis else 55.0
    )
    ref_i_prob = (
        sum(x["instProbPct"] for x in stat_basis) / len(stat_basis)
        if stat_basis else 50.0
    )
    ref_dual_int = (
        sum(x["dualIntensityPct"] for x in stat_basis) / len(stat_basis)
        if stat_basis else 0.0
    )

    pre_f_rate_avg = (
        sum(w["preForeignRate"] for w in win_samples) / len(win_samples)
        if win_samples else 50.0
    )
    pre_i_rate_avg = (
        sum(w["preInstRate"] for w in win_samples) / len(win_samples)
        if win_samples else 50.0
    )
    pre_f_days_sum = sum(w["preForeignBuyDays"] for w in win_samples)
    pre_i_days_sum = sum(w["preInstBuyDays"] for w in win_samples)
    pre_days_sum = sum(w["preDays"] for w in win_samples)

    pre_f_z = calc_z_score(pre_f_days_sum, pre_days_sum, p0=0.50) if pre_days_sum else 0.0
    pre_i_z = calc_z_score(pre_i_days_sum, pre_days_sum, p0=0.50) if pre_days_sum else 0.0
    pre_fi_z = round((pre_f_z + pre_i_z) / 2.0, 2)
    pre_fi_rate = round((pre_f_rate_avg + pre_i_rate_avg) / 2.0, 1)
    pre_lift_pct = round(pre_fi_rate - 50.0, 1)

    ref_post_f_rate = (
        sum(w["postForeignRate"] for w in win_samples) / len(win_samples)
        if win_samples else ref_f_prob
    )
    ref_post_i_rate = (
        sum(w["postInstRate"] for w in win_samples) / len(win_samples)
        if win_samples else ref_i_prob
    )
    ref_delta_f_int = (
        sum(w["deltaForeignIntensity"] for w in win_samples) / len(win_samples)
        if win_samples else 0.0
    )
    ref_delta_i_int = (
        sum(w["deltaInstIntensity"] for w in win_samples) / len(win_samples)
        if win_samples else 0.0
    )
    ref_delta_int = round((ref_delta_f_int + ref_delta_i_int) / 2.0, 2)
    ref_strength_avg = round(
        sum(w["low52StrengthScore"] for w in win_samples) / len(win_samples), 1
    ) if win_samples else 50.0

    def calc_optimal_scores(item):
        ew = item.get("eventWindow") or {}
        has_ew = bool(ew and ew.get("preDays", 0) > 0)

        if has_ew:
            pre_f = ew.get("preForeignRate", 50.0)
            pre_i = ew.get("preInstRate", 50.0)
            pre_f_z_item = ew.get("preForeignZ", 0.0)
            pre_flow_score = (pre_f * 0.16) + (pre_i * 0.08) + max(-1.0, min(pre_f_z_item, 2.5)) * 2.4
        else:
            pre_flow_score = 8.0

        f10 = item["foreignProbPct"]
        i10 = item["instProbPct"]
        sim_f = max(0.0, 100.0 - abs(f10 - ref_f_prob)) * 0.11
        sim_i = max(0.0, 100.0 - abs(i10 - ref_i_prob)) * 0.07
        acc_score = (f10 * 0.06) + (i10 * 0.04) + sim_f + sim_i

        weighted_int = (item["foreignIntensityPct"] * 0.65) + (item["instIntensityPct"] * 0.35)
        int_score = min(max((weighted_int + 3.0) * 1.4, 0.0), 22.0)

        accel_score = (
            ((item["foreignBuyDays5"] * 1.3 + item["instBuyDays5"] * 0.7) / 10.0) * 10.0
            + item.get("bothBuyDays5", 0) * 1.0
        )

        pct_low = max(0.0, float(item["pctFromLow"]))
        if pct_low <= 15.0:
            low_zone_score = 10.0 - (pct_low / 15.0) * 2.5
        else:
            low_zone_score = max(0.0, 7.5 - ((pct_low - 15.0) / 10.0) * 6.5)

        up_prob_index = round(
            min(100.0, max(0.0, pre_flow_score + acc_score + int_score + accel_score + low_zone_score)),
            1,
        )

        days_since = ew.get("daysSinceLow", 20) if has_ew else 20
        timing_bonus = max(0.0, 15.0 - min(days_since, 15)) * 0.6
        pattern_bonus = max(0.0, min(pre_f_z, 3.0)) * 2.0 if pre_f_rate_avg >= 50.0 else 0.0
        total_score = round(up_prob_index + timing_bonus + pattern_bonus, 1)
        return up_prob_index, total_score

    for rec in raw_records:
        up_idx, tot_score = calc_optimal_scores(rec)
        rec["upwardProbIndex"] = up_idx
        rec["score"] = tot_score

    upper_only.sort(key=lambda x: x["score"], reverse=True)
    sample_list = upper_only + extra5_only

    sample_codes = {x["code"] for x in sample_list}
    candidates = [
        x for x in raw_records
        if x["code"] not in sample_codes and 0 <= x["pctFromLow"] <= 25.0
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)

    summary = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "upperLookbackDays": UPPER_LOOKBACK_DAYS,
        "extraSurgeCount": len(extra5_only),
        "totalScanned": len(stocks),
        "upperLimitCount": len(upper_only),
        "sampleTotalCount": len(sample_list),
        "surgeSampleCount": len(stat_basis),
        "candidateCount": len(candidates),
        "upperAvgForeignProb": round(ref_f_prob, 1),
        "upperAvgInstProb": round(ref_i_prob, 1),
        "upperAvgDualIntensity": round(ref_dual_int, 2),
        "low52PreForeignRate": round(pre_f_rate_avg, 1),
        "low52PreInstRate": round(pre_i_rate_avg, 1),
        "low52PreCombinedRate": pre_fi_rate,
        "low52PreLiftPct": pre_lift_pct,
        "low52PreForeignZ": pre_f_z,
        "low52PreInstZ": pre_i_z,
        "low52PreCombinedZ": pre_fi_z,
        "low52PostForeignRate": round(ref_post_f_rate, 1),
        "low52PostInstRate": round(ref_post_i_rate, 1),
        "low52DeltaIntensity": ref_delta_int,
        "low52AvgStrengthScore": ref_strength_avg,
    }

    payload = {
        "summary": summary,
        "upperLimitSamples": sample_list[:85],
        "candidates": candidates[:250],
    }

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(
        f"[INFO] Saved {OUT_PATH} (upper={len(upper_only)}, extra5={len(extra5_only)}, "
        f"candidates={len(candidates)}, preF={round(pre_f_rate_avg,1)}%)"
    )


if __name__ == "__main__":
    main()
