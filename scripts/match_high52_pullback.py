import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone


from naver_market import fetch_fchart
from quant_common import load_json, save_json
from quant_execution_core import compute_net_return_pct

DATA_DIR = "data"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
DEEP_LEDGER_JSON = "data/signal_ledger.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_JSON = "data/high52_pullback.json"

KST = timezone(timedelta(hours=9))
FCHART_COUNT = 260
LOOKBACK_52W = 240
SPARK_LEN = 60
MAX_CANDIDATES = 180

HARD_MIN_VAL_20D_KRW = 300_000_000      # 3억 미만 제외
MIN_INVEST_VAL_20D_KRW = 1_000_000_000  # 10억 미만 진입 제외
MIN_FLOW_DEEP_SCORE = 45.0
MAX_PULLBACK_DD_PCT = -20.0
SUMMARY_5D_SKIP_INTENSITY = -5.0

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
CODE_RE = re.compile(r"^[0-9A-Z]{6}$")

FLOW_CONTAINERS = ("picks", "qualified", "trades", "items", "candidates", "signals", "stocks", "rows", "passed")
SKIP_KEYS = {"launchBenchmark", "sampleLeaders", "marketContext", "series"}

TIER_RANK = {
    "A_DOUBLE_PASS": 0,
    "B_TREND_READY": 1,
    "B_BREAKOUT_WAIT": 2,
    "C_WATCH": 3,
    "D_SKIP": 4,
    "RISK_BLOCK": 5,
}


def normalize_market_opt(mkt):
    s = str(mkt or "").strip().upper()
    if s in ("코스피", "KOSPI", "KS", "STK"):
        return "KOSPI"
    if s in ("코스닥", "KOSDAQ", "KQ", "KSQ"):
        return "KOSDAQ"
    return ""


def norm_code(raw):
    s = str(raw or "").strip().upper()
    if s.isdigit() and len(s) < 6:
        s = s.zfill(6)
    if CODE_RE.match(s) and sum(ch.isdigit() for ch in s) >= 4:
        return s
    return ""


def to_float(v):
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        n = float(str(v).replace(",", "").strip())
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def pick_val(dicts, keys):
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for k in keys:
            if k in d and d[k] is not None and d[k] != "":
                return d[k]
    return None


def mean_safe(vals):
    return sum(vals) / len(vals) if vals else 0.0


def extract_flow_fields(rec, source_name):
    vm = rec.get("verifiedMetrics") if isinstance(rec.get("verifiedMetrics"), dict) else {}
    sf = rec.get("safety") if isinstance(rec.get("safety"), dict) else {}
    lp = rec.get("launchProfile") if isinstance(rec.get("launchProfile"), dict) else {}
    em = rec.get("entryMetrics") if isinstance(rec.get("entryMetrics"), dict) else {}

    deep_score = to_float(pick_val((rec, em), ("deepScore", "deep_score", "flowScore", "score")))
    dual5 = to_float(pick_val((rec, lp, em), ("recent5dDualIntensity", "last5DualIntensity", "dualIntensity5d", "dual5d")))
    delta_dual = to_float(pick_val((vm, rec, em), ("deltaDualIntensity", "deltaDual", "dualDelta")))
    delta_5v5 = to_float(pick_val((lp, rec), ("deltaIntensity5v5",)))
    pre_dual = to_float(pick_val((vm,), ("preDualIntensity",)))
    post_dual = to_float(pick_val((vm,), ("postDualIntensity",)))
    rs5d = to_float(pick_val((rec, em), ("rs5d",)))
    rs20d = to_float(pick_val((rec, em), ("rs20d",)))

    raw_grade = sf.get("grade") or pick_val((em, rec), ("safetyGrade", "safety_grade", "riskGrade", "grade"))
    safety_grade = str(raw_grade).strip().upper() if raw_grade else "UNKNOWN"

    if all(x is None for x in (deep_score, dual5, delta_dual, delta_5v5)) and safety_grade == "UNKNOWN":
        return None

    return {
        "deepScore": round(deep_score, 1) if deep_score is not None else None,
        "recent5dDualIntensity": round(dual5, 2) if dual5 is not None else None,
        "deltaDualIntensity": round(delta_dual, 2) if delta_dual is not None else None,
        "deltaIntensity5v5": round(delta_5v5, 2) if delta_5v5 is not None else None,
        "flowFadeWarn": bool(delta_5v5 is not None and delta_5v5 < -10.0),
        "rebalanceFlag": bool(rec.get("rebalanceFlag")),
        "rebalanceSpikeDates": rec.get("rebalanceSpikeDates") or [],
        "preDualIntensity": round(pre_dual, 2) if pre_dual is not None else None,
        "postDualIntensity": round(post_dual, 2) if post_dual is not None else None,
        "rs5d": round(rs5d, 2) if rs5d is not None else None,
        "rs20d": round(rs20d, 2) if rs20d is not None else None,
        "safetyGrade": safety_grade,
        "flowTier": "DEEP_VERIFIED",
        "flowSource": source_name,
        "flowUpdatedAt": str(rec.get("flowLatestDate") or ""),
    }


def walk_flow_records(obj, out):
    if isinstance(obj, list):
        for x in obj:
            walk_flow_records(x, out)
    elif isinstance(obj, dict):
        code = norm_code(obj.get("code") or obj.get("itemCode") or obj.get("ticker"))
        if code:
            out.append((code, obj))
        for k in FLOW_CONTAINERS:
            if k in SKIP_KEYS:
                continue
            v = obj.get(k)
            if isinstance(v, (list, dict)):
                walk_flow_records(v, out)


def walk_cand_records(obj, out):
    if isinstance(obj, list):
        for x in obj:
            walk_cand_records(x, out)
    elif isinstance(obj, dict):
        code = norm_code(obj.get("code") or obj.get("itemCode") or obj.get("ticker"))
        if code:
            out.append((code, obj))
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            if isinstance(v, (list, dict)):
                walk_cand_records(v, out)


def load_flow_map():
    flow_map = {}

    def ingest(path, source_name, overwrite=False):
        data = load_json(path, None)
        if not data:
            return
        recs = []
        walk_flow_records(data, recs)
        for code, rec in recs:
            parsed = extract_flow_fields(rec, source_name)
            if not parsed:
                continue
            prev = flow_map.get(code)
            if prev is None or overwrite:
                if prev:
                    for k, v in prev.items():
                        if parsed.get(k) in (None, "UNKNOWN", "") and v not in (None, "UNKNOWN", ""):
                            parsed[k] = v
                flow_map[code] = parsed
            else:
                for k, v in parsed.items():
                    if prev.get(k) in (None, "UNKNOWN", "") and v not in (None, "UNKNOWN", ""):
                        prev[k] = v

    ingest(DEEP_FLOW_JSON, "deep_flow_picks", overwrite=True)
    ingest(DEEP_LEDGER_JSON, "signal_ledger", overwrite=False)
    return flow_map


def load_latest_flow_map():
    for path in LATEST_FLOW_PATHS:
        data = load_json(path, None)
        if not data:
            continue
        rows = data if isinstance(data, list) else (data.get("stocks") or data.get("items") or data.get("data") or [])
        if not isinstance(rows, list) or not rows:
            continue
        updated_at = str(data.get("updatedAt") or "") if isinstance(data, dict) else ""
        out = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            code = norm_code(r.get("code") or r.get("itemCode") or r.get("ticker"))
            if not code:
                continue
            raw_f5 = r.get("foreign5d")
            raw_i5 = r.get("inst5d")
            f5d = to_float(raw_f5 if raw_f5 is not None else r.get("foreignNet"))
            i5d = to_float(raw_i5 if raw_i5 is not None else r.get("instNet"))
            f_streak = int(to_float(r.get("foreignStreak")) or 0)
            i_streak = int(to_float(r.get("instStreak")) or 0)
            p_streak = int(to_float(r.get("indivStreak")) or 0)
            mval_eok = to_float(r.get("marketValue"))
            px = to_float(r.get("price"))
            mkt = normalize_market_opt(r.get("marketCode") or r.get("market") or r.get("marketName"))
            out[code] = {
                "foreign5d": f5d if f5d is not None else 0.0,
                "inst5d": i5d if i5d is not None else 0.0,
                "foreignStreak": f_streak,
                "instStreak": i_streak,
                "indivStreak": p_streak,
                "marketValueEok": round(mval_eok, 1) if mval_eok is not None else None,
                "price": px if px is not None else 0.0,
                "market": mkt,
                "updatedAt": updated_at,
            }
        return out, updated_at, path
    return {}, "", ""


def enrich_with_latest_flow(deep_flow, latest_rec, avg_val_20d_krw, curr_close):
    if deep_flow:
        merged = dict(deep_flow)
        if latest_rec:
            merged["foreignStreak"] = latest_rec["foreignStreak"]
            merged["instStreak"] = latest_rec["instStreak"]
            merged["indivStreak"] = latest_rec["indivStreak"]
            merged["marketValueEok"] = latest_rec["marketValueEok"]
        return merged

    if not latest_rec:
        return None

    ref_px = latest_rec["price"] if latest_rec["price"] > 0 else curr_close
    dual_val_5d = (latest_rec["foreign5d"] + latest_rec["inst5d"]) * ref_px
    denom = avg_val_20d_krw * 5.0
    dual5d_est = round(dual_val_5d / denom * 100.0, 2) if denom > 0 else 0.0

    return {
        "deepScore": None,
        "recent5dDualIntensity": dual5d_est,
        "deltaDualIntensity": None,
        "deltaIntensity5v5": None,
        "flowFadeWarn": False,
        "rebalanceFlag": False,
        "rebalanceSpikeDates": [],
        "indivDominatedWarn": bool(latest_rec["indivStreak"] >= 3 and dual5d_est < -3.0),
        "foreign5dQty": int(latest_rec["foreign5d"]),
        "inst5dQty": int(latest_rec["inst5d"]),
        "dual5dEokEst": round(dual_val_5d / 1e8, 2),
        "foreignStreak": latest_rec["foreignStreak"],
        "instStreak": latest_rec["instStreak"],
        "indivStreak": latest_rec["indivStreak"],
        "marketValueEok": latest_rec["marketValueEok"],
        "safetyGrade": "UNKNOWN",
        "flowTier": "SUMMARY_5D",
        "flowSource": "latest_flow_5d",
        "flowUpdatedAt": latest_rec["updatedAt"],
    }


def calc_flow_score(flow):
    if not flow:
        return None

    if flow.get("flowTier") == "SUMMARY_5D":
        dual5 = float(flow.get("recent5dDualIntensity") or 0.0)
        f5d = float(flow.get("foreign5dQty") or 0.0)
        i5d = float(flow.get("inst5dQty") or 0.0)
        f_s = int(flow.get("foreignStreak") or 0)
        i_s = int(flow.get("instStreak") or 0)
        p_s = int(flow.get("indivStreak") or 0)

        score = 45.0 + max(-25.0, min(20.0, dual5))
        if (f_s >= 2 and i_s >= 2) or (f5d > 0 and i5d > 0):
            score += 8.0
        elif f5d > 0 or i5d > 0:
            score += 2.0
        if p_s >= 3 and dual5 < -3.0:
            score -= 8.0
        return round(max(0.0, min(75.0, score)), 1)

    deep = flow.get("deepScore")
    dual5 = flow.get("recent5dDualIntensity")
    dd = flow.get("deltaDualIntensity")
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()

    score = float(deep) if deep is not None else 45.0
    if dual5 is not None:
        score += 10.0 if dual5 > 0 else (-8.0 if dual5 < 0 else 0.0)
    if dd is not None:
        score += 10.0 if dd > 0 else (2.0 if dd == 0 else -15.0)
    if grade == "SAFE":
        score += 5.0
    elif grade not in ("", "UNKNOWN"):
        score -= 25.0
    return round(max(0.0, min(100.0, score)), 1)


def is_risk_blocked(flow):
    if not flow:
        return False
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()
    return grade not in ("", "SAFE", "UNKNOWN")


def is_flow_sustain_pass(flow):
    if not flow or flow.get("flowTier") != "DEEP_VERIFIED":
        return False
    deep = flow.get("deepScore")
    dual5 = flow.get("recent5dDualIntensity")
    dd = flow.get("deltaDualIntensity")
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()
    return (
        deep is not None and deep >= MIN_FLOW_DEEP_SCORE
        and dual5 is not None and dual5 > 0
        and dd is not None and dd >= 0
        and grade == "SAFE"
    )


def is_event_pinned(rows, vol_dry_ratio):
    last3 = [r["c"] for r in rows[-3:]]
    if len(last3) == 3:
        avg3 = mean_safe(last3)
        if avg3 > 0 and (max(last3) - min(last3)) / avg3 <= 0.002:
            return True
    if rows[-1]["v"] == 0 or vol_dry_ratio < 0.35:
        return True
    return False


def fetch_ohlcv(symbol, count=FCHART_COUNT):
    return fetch_fchart(symbol, count, ".")


def collect_candidates(deep_flow_map, latest_flow_map):
    cands = {}
    sources = []

    if os.path.isdir(DATA_DIR):
        for fname in sorted(os.listdir(DATA_DIR)):
            low = fname.lower()
            if not low.endswith(".json"):
                continue
            if "high52" in low and low != "high52_pullback.json":
                sources.append((os.path.join(DATA_DIR, fname), fname))

    sources.append((DEEP_FLOW_JSON, "deep_flow_picks.json"))
    sources.append((DEEP_LEDGER_JSON, "signal_ledger.json"))

    for path, tag in sources:
        data = load_json(path, None)
        if not data:
            continue
        recs = []
        if tag in ("deep_flow_picks.json", "signal_ledger.json"):
            walk_flow_records(data, recs)
        else:
            walk_cand_records(data, recs)
        for code, r in recs:
            prev = cands.get(code)
            name = r.get("name") or r.get("stockName") or (prev["name"] if prev else code)
            mkt_new = normalize_market_opt(
                r.get("indexKey") or r.get("market") or r.get("marketName") or r.get("mkt")
            )
            mkt_latest = (latest_flow_map.get(code) or {}).get("market") or ""
            mkt = mkt_latest or mkt_new or (prev["market"] if prev else "")
            cands[code] = {
                "code": code,
                "name": name,
                "market": mkt,
                "source": prev["source"] if (prev and tag == "deep_flow_picks.json") else tag,
                "hasDeepFlow": code in deep_flow_map,
            }

    ordered = sorted(cands.values(), key=lambda x: (0 if x["hasDeepFlow"] else 1, x["code"]))
    return ordered[:MAX_CANDIDATES], [tag for _, tag in sources]


def main():
    deep_flow_map = load_flow_map()
    latest_flow_map, latest_flow_updated_at, latest_flow_path = load_latest_flow_map()

    idx_map = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        rows = fetch_ohlcv(mkt, count=120)
        idx_map[mkt] = {r["d"]: r["c"] for r in rows}

    candidates, scanned_sources = collect_candidates(deep_flow_map, latest_flow_map)

    def process_cand(cand):
        rows = fetch_ohlcv(cand["code"], count=FCHART_COUNT)
        if len(rows) < 70:
            return "short", None

        recent20 = rows[-20:]
        avg_val_20d = sum(r["c"] * r["v"] for r in recent20) / len(recent20)
        if avg_val_20d < HARD_MIN_VAL_20D_KRW:
            return "liq", None

        curr_close = rows[-1]["c"]
        ma20 = mean_safe([r["c"] for r in rows[-20:]])
        ma60 = mean_safe([r["c"] for r in rows[-60:]])
        if ma20 <= 0 or ma60 <= 0:
            return "short", None

        w_start = max(0, len(rows) - LOOKBACK_52W)
        high240 = max(r["h"] for r in rows[w_start:])
        if high240 <= 0:
            return "short", None

        dd_from_high = round((curr_close - high240) / high240 * 100.0, 2)
        if dd_from_high < MAX_PULLBACK_DD_PCT:
            return "deep_dd", None

        ma20_dist = round((curr_close - ma20) / ma20 * 100.0, 2)
        ma60_dist = round((curr_close - ma60) / ma60 * 100.0, 2)

        v5 = mean_safe([r["v"] for r in rows[-5:]])
        v20 = max(1.0, mean_safe([r["v"] for r in rows[-20:]]))
        vol_dry_ratio = round(v5 / v20, 2)

        latest_rec = latest_flow_map.get(cand["code"])
        resolved_mkt = (latest_rec["market"] if (latest_rec and latest_rec.get("market")) else cand["market"])
        mkt_key = resolved_mkt or "KOSPI"
        market_unknown = not bool(resolved_mkt)

        c60 = rows[-61]["c"]
        stock_ret60 = (curr_close - c60) / c60 * 100.0 if c60 > 0 else 0.0
        m_idx = idx_map.get(mkt_key) or {}
        idx_now = m_idx.get(rows[-1]["d"])
        idx_prev = m_idx.get(rows[-61]["d"])
        if idx_now and idx_prev and idx_prev > 0:
            mkt_ret60 = (idx_now - idx_prev) / idx_prev * 100.0
            rs60_pct = round(stock_ret60 - mkt_ret60, 2)
        else:
            rs60_pct = round(stock_ret60, 2)

        if not (curr_close >= ma60 and ma20 >= ma60):
            return "downtrend", None

        if ma20_dist > 7.0:
            zone = "EXTENDED"
        elif dd_from_high >= -2.0:
            zone = "BREAKOUT_ZONE"
        elif -15.0 <= dd_from_high < -2.0 and -3.0 <= ma20_dist <= 5.0:
            zone = "PULLBACK_SWEET"
        elif ma20_dist > 5.0:
            zone = "EXTENDED"
        else:
            zone = "DEEP_PULLBACK"

        t_score = 50.0
        if -15.0 <= dd_from_high <= -2.0:
            t_score += 20.0
        elif -2.0 < dd_from_high <= 0.0:
            t_score += 10.0
        else:
            t_score += max(-20.0, (dd_from_high + 15.0) * 3.0)

        if -3.0 <= ma20_dist <= 5.0:
            t_score += 15.0
        elif 5.0 < ma20_dist <= 7.0:
            t_score += 5.0
        elif ma20_dist > 7.0:
            t_score += max(-25.0, 5.0 - (ma20_dist - 7.0) * 2.5)
        else:
            t_score += max(-15.0, (ma20_dist + 3.0) * 2.5)

        if 0.40 <= vol_dry_ratio <= 0.90:
            t_score += 15.0
        elif vol_dry_ratio < 0.40:
            t_score -= 15.0
        elif vol_dry_ratio <= 1.15:
            t_score += 5.0
        else:
            t_score += max(-15.0, -(vol_dry_ratio - 1.15) * 10.0)

        trend_score = round(max(0.0, min(100.0, t_score)), 1)

        flow = enrich_with_latest_flow(deep_flow_map.get(cand["code"]), latest_rec, avg_val_20d, curr_close)
        flow_score = calc_flow_score(flow)
        risk_blocked = is_risk_blocked(flow)
        event_pinned = is_event_pinned(rows, vol_dry_ratio)
        flow_ok = is_flow_sustain_pass(flow)
        liq_pass_10eok = avg_val_20d >= MIN_INVEST_VAL_20D_KRW

        flow_eff = flow_score if flow_score is not None else 35.0
        action_score = round(max(0.0, min(100.0, trend_score * 0.55 + flow_eff * 0.45)), 1)

        summary_neg = bool(
            flow and flow.get("flowTier") == "SUMMARY_5D"
            and flow.get("recent5dDualIntensity") is not None
            and flow["recent5dDualIntensity"] < 0
        )

        if risk_blocked or event_pinned:
            tier, double_pass = "RISK_BLOCK", False
        elif not liq_pass_10eok:
            tier, double_pass = "D_SKIP", False
        elif flow and flow.get("flowTier") == "DEEP_VERIFIED" and flow.get("deltaDualIntensity") is not None and flow["deltaDualIntensity"] < 0:
            tier, double_pass = "D_SKIP", False
        elif flow and flow.get("flowTier") == "SUMMARY_5D" and flow.get("recent5dDualIntensity") is not None and flow["recent5dDualIntensity"] < SUMMARY_5D_SKIP_INTENSITY:
            tier, double_pass = "D_SKIP", False
        elif zone == "PULLBACK_SWEET" and 0.40 <= vol_dry_ratio <= 0.90 and flow_ok:
            tier, double_pass = "A_DOUBLE_PASS", True
        elif zone == "BREAKOUT_ZONE" and flow_ok:
            tier, double_pass = "B_BREAKOUT_WAIT", False
        elif zone == "PULLBACK_SWEET" and 0.40 <= vol_dry_ratio <= 0.90 and not summary_neg:
            tier, double_pass = "B_TREND_READY", False
        else:
            tier, double_pass = "C_WATCH", False

        spark_closes = [round(r["c"], 1) for r in rows[-SPARK_LEN:]]

        return "ok", {
            "code": cand["code"],
            "name": cand["name"],
            "market": mkt_key,
            "marketUnknown": market_unknown,
            "source": cand["source"],
            "currClose": int(curr_close),
            "high240": int(high240),
            "ma20": int(ma20),
            "ma60": int(ma60),
            "stopLow20d": int(min(r["l"] for r in rows[-20:])),
            "avgVal20dEok": round(avg_val_20d / 1e8, 2),
            "liqPass10Eok": liq_pass_10eok,
            "drawdownFromHigh240Pct": dd_from_high,
            "ma20ReclaimPct": ma20_dist,
            "ma60DistPct": ma60_dist,
            "volDryRatio": vol_dry_ratio,
            "rs60Pct": rs60_pct,
            "pullbackZone": zone,
            "tier": tier,
            "doublePass": double_pass,
            "riskBlocked": risk_blocked,
            "eventPinned": event_pinned,
            "trendScore": trend_score,
            "flowScore": flow_score,
            "actionScore": action_score,
            "flow": flow,
            "spark60": spark_closes,
        }

    results = []
    dropped_liq = 0
    dropped_downtrend = 0
    dropped_deep_dd = 0
    dropped_short = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        for tag, rec in ex.map(process_cand, candidates):
            if tag == "ok" and rec is not None:
                results.append(rec)
            elif tag == "liq":
                dropped_liq += 1
            elif tag == "downtrend":
                dropped_downtrend += 1
            elif tag == "deep_dd":
                dropped_deep_dd += 1
            else:
                dropped_short += 1

    results.sort(key=lambda x: (TIER_RANK.get(x["tier"], 9), -x["actionScore"], -x["rs60Pct"]))

    tier_counts = {}
    for r in results:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1

    deep_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "DEEP_VERIFIED")
    summary_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "SUMMARY_5D")

    sessions = sorted(idx_map.get("KOSPI") or {})
    today = sessions[-1] if sessions else ""
    prices = {code: rec["price"] for code, rec in latest_flow_map.items() if rec.get("price", 0) > 0}
    for r in results:
        if r.get("currClose", 0) > 0:
            prices[r["code"]] = r["currClose"]
    prev_payload = load_json(OUT_JSON, {}) or {}
    prev_book = prev_payload.get("performanceBook") if isinstance(prev_payload, dict) else []
    perf_book = update_pullback_book(prev_book, results, sessions, prices, idx_map, today) if today else (prev_book or [])
    perf_summary = summarize_pullback_book(perf_book)

    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "scannedSources": scanned_sources,
        "latestFlowSource": latest_flow_path,
        "latestFlowUpdatedAt": latest_flow_updated_at,
        "latestFlowUniverseCount": len(latest_flow_map),
        "candidatePoolCount": len(candidates),
        "matchedCount": len(results),
        "flowJoinedCount": deep_joined + summary_joined,
        "deepFlowJoinedCount": deep_joined,
        "summaryFlowJoinedCount": summary_joined,
        "doublePassCount": sum(1 for r in results if r.get("doublePass")),
        "eventPinnedCount": sum(1 for r in results if r.get("eventPinned")),
        "tierCounts": tier_counts,
        "droppedLowLiq": dropped_liq,
        "droppedDownTrend": dropped_downtrend,
        "droppedDeepDD": dropped_deep_dd,
        "droppedShortHist": dropped_short,
        "performanceSummary": perf_summary,
        "performanceBook": perf_book,
        "items": results,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    save_json(OUT_JSON, payload)

    print(
        f"[HIGH52 PULLBACK] saved {OUT_JSON} | pool={len(candidates)} | matched={len(results)} | "
        f"flow_joined={payload['flowJoinedCount']}(deep={deep_joined}, 5d={summary_joined}) | "
        f"double_pass={payload['doublePassCount']} | event_pinned={payload['eventPinnedCount']} | "
        f"tiers={tier_counts} | perf_book={len(perf_book)} | dropped_liq={dropped_liq} | "
        f"dropped_downtrend={dropped_downtrend} | dropped_deep_dd={dropped_deep_dd}"
    )


TRACKABLE_TIERS = ("A_DOUBLE_PASS", "B_TREND_READY", "B_BREAKOUT_WAIT", "C_WATCH")
BOOK_MAX_ENTRIES = 300
BOOK_COOLDOWN_SESSIONS = 5


def update_pullback_book(prev_book, items, sessions, prices, idx_map, today):
    """Forward, zero-backfill Track B verification ledger with t+1 next-close entry and 0.35% round-trip cost."""
    book = [dict(r) for r in (prev_book or []) if isinstance(r, dict) and r.get("code") and r.get("signalDate")]
    if not today or not sessions:
        return book[-BOOK_MAX_ENTRIES:]

    sess_idx = {d: i for i, d in enumerate(sessions)}
    today_i = sess_idx.get(today)
    if today_i is None:
        return book[-BOOK_MAX_ENTRIES:]

    for rec in book:
        code = rec["code"]
        mkt = rec.get("market") if rec.get("market") in ("KOSPI", "KOSDAQ") else "KOSPI"
        px = to_float(prices.get(code))
        idx_now = to_float((idx_map.get(mkt) or {}).get(today))

        if rec.get("status") == "PENDING_ENTRY":
            sig_i = sess_idx.get(rec["signalDate"])
            if rec["signalDate"] < today and (sig_i is None or today_i >= sig_i + 1):
                if px and px > 0 and idx_now and idx_now > 0:
                    rec["status"] = "OPEN"
                    rec["entryDate"] = today
                    rec["entryPrice"] = round(px, 2)
                    rec["entryIdx"] = round(idx_now, 2)
                    rec["lastDate"] = today
                    rec["lastPrice"] = round(px, 2)
                    rec["holdDays"] = 0
                    rec["netReturnPct"] = compute_net_return_pct(px, px)
                    rec["alphaPct"] = rec["netReturnPct"]
                    rec["maxReturnPct"] = rec["netReturnPct"]
                else:
                    rec["status"] = "SKIPPED_NO_PRICE"
            continue

        if rec.get("status") != "OPEN":
            continue
        if rec.get("lastDate") == today:
            continue

        entry_px = to_float(rec.get("entryPrice"))
        entry_idx = to_float(rec.get("entryIdx"))
        if not entry_px or entry_px <= 0:
            continue

        ent_i = sess_idx.get(rec.get("entryDate"))
        hold_days = (today_i - ent_i) if ent_i is not None else int(rec.get("holdDays") or 0) + 1
        rec["holdDays"] = max(0, hold_days)
        rec["lastDate"] = today

        if px and px > 0:
            net_pct = compute_net_return_pct(entry_px, px)
            idx_pct = ((idx_now - entry_idx) / entry_idx * 100.0) if (idx_now and entry_idx and entry_idx > 0) else 0.0
            alpha_pct = round(net_pct - idx_pct, 2)
            rec["lastPrice"] = round(px, 2)
            rec["netReturnPct"] = net_pct
            rec["alphaPct"] = alpha_pct
            prev_max = to_float(rec.get("maxReturnPct"))
            rec["maxReturnPct"] = round(max(prev_max, net_pct), 2) if prev_max is not None else net_pct

            if rec["holdDays"] >= 5 and rec.get("ret5d") is None:
                rec["ret5d"] = net_pct
                rec["alpha5d"] = alpha_pct
            if rec["holdDays"] >= 20 and rec.get("ret20d") is None:
                rec["ret20d"] = net_pct
                rec["alpha20d"] = alpha_pct
            if rec["holdDays"] >= 60 and rec.get("ret60d") is None:
                rec["ret60d"] = net_pct
                rec["alpha60d"] = alpha_pct
                rec["status"] = "CLOSED"
                rec["exitDate"] = today

    existing_keys = {(r["signalDate"], r["code"]) for r in book}
    recent_active = {
        r["code"]
        for r in book
        if r.get("status") == "PENDING_ENTRY"
        or (r.get("status") == "OPEN" and int(r.get("holdDays") or 0) < BOOK_COOLDOWN_SESSIONS)
    }

    for it in items or []:
        code = it.get("code")
        tier = it.get("tier")
        if not code or tier not in TRACKABLE_TIERS or it.get("eventPinned") or it.get("riskBlocked"):
            continue
        if (today, code) in existing_keys or code in recent_active:
            continue
        book.append({
            "signalDate": today,
            "code": code,
            "name": it.get("name") or code,
            "market": it.get("market") if it.get("market") in ("KOSPI", "KOSDAQ") else "KOSPI",
            "tier": tier,
            "actionScore": it.get("actionScore"),
            "signalPrice": it.get("currClose"),
            "status": "PENDING_ENTRY",
            "entryDate": None,
            "entryPrice": None,
            "entryIdx": None,
            "lastDate": today,
            "lastPrice": it.get("currClose"),
            "holdDays": 0,
            "netReturnPct": None,
            "alphaPct": None,
            "maxReturnPct": None,
            "ret5d": None,
            "alpha5d": None,
            "ret20d": None,
            "alpha20d": None,
            "ret60d": None,
            "alpha60d": None,
            "exitDate": None,
        })
        existing_keys.add((today, code))
        recent_active.add(code)

    book.sort(key=lambda r: (r["signalDate"], TIER_RANK.get(r.get("tier"), 9), r["code"]))
    return book[-BOOK_MAX_ENTRIES:]


def summarize_pullback_book(book):
    """Aggregate Track B forward outcomes by tier and checkpoint (5d / 20d / 60d)."""
    rows = [r for r in (book or []) if isinstance(r, dict)]

    def horizon_stats(subset, ret_key, alpha_key):
        vals = [r[ret_key] for r in subset if r.get(ret_key) is not None]
        alphas = [r[alpha_key] for r in subset if r.get(alpha_key) is not None]
        if not vals:
            return {"count": 0, "avgNetPct": None, "avgAlphaPct": None, "winRatePct": None}
        return {
            "count": len(vals),
            "avgNetPct": round(sum(vals) / len(vals), 2),
            "avgAlphaPct": round(sum(alphas) / len(alphas), 2) if alphas else None,
            "winRatePct": round(sum(1 for v in vals if v > 0) / len(vals) * 100.0, 1),
        }

    def tier_summary(subset):
        open_nets = [r["netReturnPct"] for r in subset if r.get("status") == "OPEN" and r.get("netReturnPct") is not None]
        return {
            "total": len(subset),
            "openCount": sum(1 for r in subset if r.get("status") == "OPEN"),
            "openAvgNetPct": round(sum(open_nets) / len(open_nets), 2) if open_nets else None,
            "d5": horizon_stats(subset, "ret5d", "alpha5d"),
            "d20": horizon_stats(subset, "ret20d", "alpha20d"),
            "d60": horizon_stats(subset, "ret60d", "alpha60d"),
        }

    by_tier = {"ALL": tier_summary(rows)}
    for t in TRACKABLE_TIERS:
        by_tier[t] = tier_summary([r for r in rows if r.get("tier") == t])

    return {
        "mode": "FORWARD_NO_BACKFILL_T1",
        "note": "신호일 다음 거래일(t+1) 종가 진입 · 왕복 비용 0.35% 반영 · 전향 누적 검증(과거 검증 없음)",
        "counts": {
            "total": len(rows),
            "pending": sum(1 for r in rows if r.get("status") == "PENDING_ENTRY"),
            "open": sum(1 for r in rows if r.get("status") == "OPEN"),
            "closed": sum(1 for r in rows if r.get("status") == "CLOSED"),
        },
        "byTier": by_tier,
    }


if __name__ == "__main__":
    main()
