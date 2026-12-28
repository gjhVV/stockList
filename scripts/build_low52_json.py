import concurrent.futures
import math
import os
from datetime import datetime, timedelta, timezone

from naver_market import calc_z_score, clear_stale_candles, cosine_similarity, fetch_1y_candles, fetch_all_stocks, fetch_trend_for_low52
from quant_common import get_logger, load_config, require_complete, save_json

KST = timezone(timedelta(hours=9))
OUT_PATH = os.path.join("data", "low52_signals.json")

COLLECTION = load_config()["collection"]
CFG = load_config()["low52"]
SAMPLE_LOOKBACK_DAYS = CFG["sample_lookback_days"]
TOP_SURGE_EXTRA_COUNT = CFG["top_surge_extra_count"]
MAX_PCT_FROM_LOW = CFG["max_pct_from_low"]
MAX_RANGE_POS_PCT = CFG["max_range_pos_pct"]
CORE_LOW_PCT = CFG["core_low_pct"]
MIN_AVG_VAL_20D_KRW = CFG["min_avg_val_20d_krw"]
MIN_SIMILARITY_SCORE = CFG["min_similarity_score"]
log = get_logger("low52")


def inspect_window_metrics(candles, today_change_pct, lookback_days=SAMPLE_LOOKBACK_DAYS):
    if not candles:
        return False, "", 0.0

    window = candles[-lookback_days:]
    has_upper = today_change_pct >= 29.0
    upper_date = candles[-1]["date"] if has_upper else ""

    for i in range(len(window) - 1):
        prev_c = window[i]["close"]
        curr_c = window[i + 1]["close"]
        if prev_c > 0:
            step_pct = ((curr_c - prev_c) / prev_c) * 100.0
            if step_pct >= 29.0:
                has_upper = True
                if not upper_date:
                    upper_date = window[i + 1]["date"]

    base_idx = max(0, len(candles) - lookback_days)
    base_close = candles[base_idx]["close"]
    last_close = candles[-1]["close"]
    ret_window = ((last_close - base_close) / base_close) * 100.0 if base_close > 0 else 0.0
    return has_upper, upper_date, round(ret_window, 2)


def summarize_low52_event_window(candles, trend, low_idx):
    if not candles or not trend or low_idx < 0 or low_idx >= len(candles):
        return None

    trend_by_date = {r["date"]: r for r in trend}
    vol_by_date = {c["date"]: (c["vol"] if c["vol"] > 0 else 1.0) for c in candles}

    def collect_range(offsets):
        f_days = i_days = cnt = 0
        f_net = i_net = 0.0
        vol_sum = 0.0
        for off in offsets:
            idx = low_idx + off
            if idx < 0 or idx >= len(candles):
                continue
            dt = candles[idx]["date"]
            t = trend_by_date.get(dt)
            if not t:
                continue
            cnt += 1
            if t["foreign"] > 0:
                f_days += 1
            if t["inst"] > 0:
                i_days += 1
            f_net += t["foreign"]
            i_net += t["inst"]
            vol_sum += vol_by_date.get(dt, 1.0)
        f_rate = (f_days / cnt) * 100.0 if cnt else 0.0
        i_rate = (i_days / cnt) * 100.0 if cnt else 0.0
        f_int = (f_net / vol_sum) * 100.0 if vol_sum > 0 else 0.0
        i_int = (i_net / vol_sum) * 100.0 if vol_sum > 0 else 0.0
        return cnt, f_days, i_days, f_rate, i_rate, f_int, i_int

    pre_cnt, pre_f_days, pre_i_days, pre_f_rate, pre_i_rate, pre_f_int, pre_i_int = collect_range(range(-5, 0))
    post_cnt, post_f_days, post_i_days, post_f_rate, post_i_rate, post_f_int, post_i_int = collect_range(range(0, 6))
    _, _, _, d3_f_rate, d3_i_rate, d3_f_int, d3_i_int = collect_range(range(-3, 1))

    if pre_cnt == 0 and post_cnt == 0:
        return None

    pre_dual_int = pre_f_int + pre_i_int
    post_dual_int = post_f_int + post_i_int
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
        "d3ForeignRate": round(d3_f_rate, 1),
        "d3InstRate": round(d3_i_rate, 1),
        "d3ForeignIntensity": round(d3_f_int, 2),
        "d3InstIntensity": round(d3_i_int, 2),
        "low52StrengthScore": low52_strength,
    }


def build_flow_vector(rec):
    ew = rec.get("eventWindow") or {}
    return [
        float(ew.get("preForeignRate", rec.get("foreignProbPct", 0.0))) / 100.0,
        float(ew.get("preInstRate", rec.get("instProbPct", 0.0))) / 100.0,
        float(ew.get("postForeignRate", rec.get("foreignProbPct", 0.0))) / 100.0,
        float(ew.get("postInstRate", rec.get("instProbPct", 0.0))) / 100.0,
        math.tanh(float(ew.get("preDualIntensity", rec.get("dualIntensityPct", 0.0))) / 8.0),
        math.tanh(float(ew.get("deltaDualIntensity", 0.0)) / 8.0),
        math.tanh(float(ew.get("d3ForeignIntensity", rec.get("foreignIntensityPct", 0.0))) / 8.0),
        math.tanh(float(ew.get("d3InstIntensity", rec.get("instIntensityPct", 0.0))) / 8.0),
    ]


def main():
    now_kst = datetime.now(KST)
    start_str = (now_kst - timedelta(days=366)).strftime("%Y%m%d")
    end_str = now_kst.strftime("%Y%m%d")

    clear_stale_candles()
    all_stocks = fetch_all_stocks()
    clean_stocks = [
        s for s in all_stocks
        if not s["isSpac"] and not s["isPreferred"] and not s["isEtf"] and not s["isReit"]
    ]
    log.info(f"Loaded {len(all_stocks)} stocks -> {len(clean_stocks)} clean equities")

    scanned_meta = []

    def scan_stock(stock):
        candles = fetch_1y_candles(stock["code"], start_str, end_str)
        if len(candles) < 30:
            return None
        low_idx = min(range(len(candles)), key=lambda i: candles[i]["low"])
        low52_price = candles[low_idx]["low"]
        low52_date = candles[low_idx]["date"]
        high52_price = max(c["high"] for c in candles)
        if low52_price <= 0:
            return None

        pct_from_low = round(((stock["price"] - low52_price) / low52_price) * 100.0, 2)
        if high52_price > low52_price:
            range_pos_pct = round(((stock["price"] - low52_price) / (high52_price - low52_price)) * 100.0, 1)
        else:
            range_pos_pct = 50.0
        has_upper, upper_date, ret_window = inspect_window_metrics(candles, stock["changePct"], SAMPLE_LOOKBACK_DAYS)
        recent20 = candles[-20:]
        avg_val_20d = sum(c["close"] * c["vol"] for c in recent20) / len(recent20)
        zero_vol_5 = sum(1 for c in candles[-5:] if c["vol"] <= 0)
        is_liquid = (avg_val_20d >= MIN_AVG_VAL_20D_KRW) and (candles[-1]["vol"] > 0) and (zero_vol_5 < 2)
        vol10 = sum(c["vol"] for c in candles[-10:]) or 1.0
        sparkline = [int(c["close"]) for c in candles[-20:] if c.get("close", 0) > 0]

        return {
            "stock": stock,
            "candles": candles,
            "lowIdx": low_idx,
            "low52Price": int(low52_price),
            "high52Price": int(high52_price),
            "low52DateRaw": low52_date,
            "low52Date": f"{low52_date[:4]}.{low52_date[4:6]}.{low52_date[6:8]}",
            "pctFromLow": pct_from_low,
            "rangePosPct": range_pos_pct,
            "avgVal20d": avg_val_20d,
            "avgVal20dEok": round(avg_val_20d / 1e8, 2),
            "isLiquid": is_liquid,
            "isUpperLimit": has_upper,
            "upperDate": upper_date,
            "retWindow": ret_window,
            "vol10": vol10,
            "sparkline": sparkline,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=COLLECTION["workers"]) as ex:
        for meta in ex.map(scan_stock, clean_stocks):
            if meta:
                scanned_meta.append(meta)
    require_complete("daily candles", len(clean_stocks), COLLECTION["max_failure_pct"])

    non_upper_pool = [m for m in scanned_meta if not m["isUpperLimit"]]
    non_upper_pool.sort(key=lambda m: (m["retWindow"], m["stock"]["changePct"]), reverse=True)
    top5_codes = {m["stock"]["code"] for m in non_upper_pool[:TOP_SURGE_EXTRA_COUNT]}

    for m in scanned_meta:
        m["isTop5Surge"] = m["stock"]["code"] in top5_codes

    dropped_illiquid = sum(
        1 for m in scanned_meta
        if (not m["isLiquid"])
        and ((0.0 <= m["pctFromLow"] <= MAX_PCT_FROM_LOW) or (0.0 <= m["rangePosPct"] <= MAX_RANGE_POS_PCT))
    )

    target_meta = [
        m for m in scanned_meta
        if m["isUpperLimit"]
        or m["isTop5Surge"]
        or (
            m["isLiquid"]
            and (
                (0.0 <= m["pctFromLow"] <= MAX_PCT_FROM_LOW)
                or (0.0 <= m["rangePosPct"] <= MAX_RANGE_POS_PCT)
            )
        )
    ]

    raw_records = []
    seen_codes = set()

    def enrich_record(meta):
        stock = meta["stock"]
        code = stock["code"]
        trend = fetch_trend_for_low52(code, meta["low52DateRaw"], meta["candles"])
        if len(trend) < 5:
            return None

        recent10 = trend[:10]
        recent5 = trend[:5]
        vol10 = meta["vol10"]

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

        f_int10 = round((f_net10 / vol10) * 100.0, 2)
        i_int10 = round((i_net10 / vol10) * 100.0, 2)
        dual_int10 = round(((f_net10 + i_net10) / vol10) * 100.0, 2)

        event_win = summarize_low52_event_window(meta["candles"], trend, meta["lowIdx"])
        if not event_win:
            return None

        low_zone_type = "LOW52_NEAR" if meta["pctFromLow"] <= MAX_PCT_FROM_LOW else "RANGE_BOTTOM_30"

        return {
            "code": code,
            "name": stock["name"],
            "market": stock["market"],
            "price": stock["price"],
            "changePct": stock["changePct"],
            "marketValue": stock.get("marketValue"),
            "ret5d": meta["retWindow"],
            "low52Price": meta["low52Price"],
            "high52Price": meta["high52Price"],
            "low52Date": meta["low52Date"],
            "pctFromLow": meta["pctFromLow"],
            "rangePosPct": meta["rangePosPct"],
            "lowZoneType": low_zone_type,
            "avgVal20dEok": meta["avgVal20dEok"],
            "avgTradingValue": round(meta["avgVal20d"], 0),
            "isLiquid": meta["isLiquid"],
            "isUpperLimit": meta["isUpperLimit"],
            "isTop5Surge": meta["isTop5Surge"],
            "upperDate": meta["upperDate"],
            "isSpac": False,
            "isPreferred": False,
            "sparkline": meta["sparkline"],
            "foreignBuyDays10": f_buy_days10,
            "instBuyDays10": i_buy_days10,
            "bothBuyDays10": both_buy_days10,
            "foreignProbPct": round((f_buy_days10 / len(recent10)) * 100.0),
            "instProbPct": round((i_buy_days10 / len(recent10)) * 100.0),
            "foreignBuyDays5": f_buy_days5,
            "instBuyDays5": i_buy_days5,
            "bothBuyDays5": both_buy_days5,
            "foreignNet5": f_net5,
            "instNet5": i_net5,
            "foreignNet10": f_net10,
            "instNet10": i_net10,
            "foreignIntensityPct": f_int10,
            "instIntensityPct": i_int10,
            "dualIntensityPct": dual_int10,
            "low52StrengthScore": event_win["low52StrengthScore"],
            "eventWindow": event_win,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=COLLECTION["workers"]) as ex:
        for res in ex.map(enrich_record, target_meta):
            if res and res["code"] not in seen_codes:
                seen_codes.add(res["code"])
                raw_records.append(res)
    require_complete("investor flow", len(target_meta), COLLECTION["max_failure_pct"])

    upper_samples = [x for x in raw_records if x["isUpperLimit"]]
    extra5_samples = [x for x in raw_records if not x["isUpperLimit"] and x["isTop5Surge"]]
    extra5_samples.sort(key=lambda x: x["ret5d"], reverse=True)
    extra5_samples = extra5_samples[:TOP_SURGE_EXTRA_COUNT]

    ref_samples = upper_samples + extra5_samples
    ref_vectors = [build_flow_vector(x) for x in ref_samples]
    if ref_vectors:
        vec_len = len(ref_vectors[0])
        ref_centroid = [sum(v[i] for v in ref_vectors) / len(ref_vectors) for i in range(vec_len)]
    else:
        ref_centroid = [0.55, 0.50, 0.55, 0.50, 0.2, 0.1, 0.15, 0.15]

    ref_codes = {x["code"] for x in ref_samples}
    candidates = []

    for rec in raw_records:
        sim = round(cosine_similarity(build_flow_vector(rec), ref_centroid) * 100.0, 1)
        ew = rec["eventWindow"]
        pct_low = float(rec["pctFromLow"])
        range_pos = float(rec.get("rangePosPct", 50.0))
        days_since = int(ew.get("daysSinceLow", 30))

        zone_score = 20.0 if pct_low <= CORE_LOW_PCT else max(0.0, 20.0 - ((pct_low - CORE_LOW_PCT) / 15.0) * 14.0)
        recency_score = max(0.0, 15.0 - min(days_since, 45) * 0.33)
        flow_score = min(15.0, max(0.0, (ew["preCombinedRate"] / 100.0) * 10.0 + max(0.0, ew["preDualIntensity"]) * 0.8))

        rec["similarityScore"] = sim
        rec["score"] = round(sim * 0.50 + zone_score + recency_score + flow_score, 1)

        in_low_zone = (0.0 <= pct_low <= MAX_PCT_FROM_LOW) or (0.0 <= range_pos <= MAX_RANGE_POS_PCT)
        if rec["code"] not in ref_codes and rec.get("isLiquid") and in_low_zone and sim >= MIN_SIMILARITY_SCORE:
            candidates.append(rec)

    ref_samples.sort(key=lambda x: (x["isUpperLimit"], x["ret5d"]), reverse=True)
    candidates.sort(key=lambda x: (x["score"], x["similarityScore"], x.get("avgVal20dEok", 0.0)), reverse=True)

    win_samples = [x["eventWindow"] for x in ref_samples if x.get("eventWindow")]
    pre_f_rate_avg = sum(w["preForeignRate"] for w in win_samples) / len(win_samples) if win_samples else 50.0
    pre_i_rate_avg = sum(w["preInstRate"] for w in win_samples) / len(win_samples) if win_samples else 50.0
    pre_f_days_sum = sum(w["preForeignBuyDays"] for w in win_samples)
    pre_i_days_sum = sum(w["preInstBuyDays"] for w in win_samples)
    pre_days_sum = sum(w["preDays"] for w in win_samples)

    pre_f_z = calc_z_score(pre_f_days_sum, pre_days_sum, p0=0.50) if pre_days_sum else 0.0
    pre_i_z = calc_z_score(pre_i_days_sum, pre_days_sum, p0=0.50) if pre_days_sum else 0.0
    pre_fi_rate = round((pre_f_rate_avg + pre_i_rate_avg) / 2.0, 1)

    summary = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "upperLookbackDays": SAMPLE_LOOKBACK_DAYS,
        "extraSurgeCount": len(extra5_samples),
        "totalScanned": len(all_stocks),
        "cleanEquityCount": len(clean_stocks),
        "droppedIlliquidCount": dropped_illiquid,
        "minAvgVal20dEok": round(MIN_AVG_VAL_20D_KRW / 1e8, 1),
        "maxRangePosPct": MAX_RANGE_POS_PCT,
        "upperLimitCount": len(upper_samples),
        "sampleTotalCount": len(ref_samples),
        "candidateCount": len(candidates),
        "minSimilarityScore": MIN_SIMILARITY_SCORE,
        "low52PreForeignRate": round(pre_f_rate_avg, 1),
        "low52PreInstRate": round(pre_i_rate_avg, 1),
        "low52PreCombinedRate": pre_fi_rate,
        "low52PreLiftPct": round(pre_fi_rate - 50.0, 1),
        "low52PreForeignZ": pre_f_z,
        "low52PreInstZ": pre_i_z,
        "low52PreCombinedZ": round((pre_f_z + pre_i_z) / 2.0, 2),
    }

    payload = {
        "summary": summary,
        "upperLimitSamples": ref_samples[:85],
        "candidates": candidates[:300],
    }

    os.makedirs("data", exist_ok=True)
    save_json(OUT_PATH, payload)
    log.info(
        f"Saved {OUT_PATH} (ref={len(ref_samples)}, upper={len(upper_samples)}, "
        f"extra5={len(extra5_samples)}, candidates={len(candidates)}, dropped_illiquid={dropped_illiquid})"
    )


if __name__ == "__main__":
    main()
