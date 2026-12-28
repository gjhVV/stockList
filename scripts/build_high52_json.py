import concurrent.futures
import math
import os
from datetime import datetime, timedelta, timezone

from naver_market import calc_z_score, clear_stale_candles, cosine_similarity, fetch_1y_candles, fetch_all_stocks, fetch_trend_for_low52
from quant_common import get_logger, load_config, require_complete, save_json

KST = timezone(timedelta(hours=9))
OUT_PATH = os.path.join("data", "high52_backtest.json")

COLLECTION = load_config()["collection"]
CFG = load_config()["high52"]
HIGH_LOOKBACK_DAYS = CFG["high_lookback_days"]
HIGH_PROXIMITY_PCT = CFG["high_proximity_pct"]
MAX_PCT_FROM_LOW = CFG["max_pct_from_low"]
log = get_logger("high52")
MIN_POST_DAYS = 1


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


def main():
    now_kst = datetime.now(KST)
    start_str = (now_kst - timedelta(days=366)).strftime("%Y%m%d")
    end_str = now_kst.strftime("%Y%m%d")

    clear_stale_candles()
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=COLLECTION["workers"]) as ex:
        for meta in ex.map(scan_stock, clean_stocks):
            if meta:
                all_scanned.append(meta)
    require_complete("daily candles", len(clean_stocks), COLLECTION["max_failure_pct"])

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

    with concurrent.futures.ThreadPoolExecutor(max_workers=COLLECTION["workers"]) as ex:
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

    with concurrent.futures.ThreadPoolExecutor(max_workers=COLLECTION["workers"]) as ex:
        for sr in ex.map(enrich_similar, similar_pool):
            if sr:
                similar_results.append(sr)
    require_complete("investor flow", len(high_targets) + len(similar_pool), COLLECTION["max_failure_pct"])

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
    save_json(OUT_PATH, payload)
    log.info(f"Saved {OUT_PATH} (high52={len(results)}, similar={len(similar_results)})")


if __name__ == "__main__":
    main()
