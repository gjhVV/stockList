import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone


from naver_market import fetch_fchart
from quant_common import load_json, save_json
from quant_execution_core import compute_net_return_pct, latest_closed_session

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
                "priceDate": str(r.get("priceDate") or "").replace("-", "").replace(".", ""),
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
        }, rows

    results = []
    series_by_code = {}
    dropped_liq = 0
    dropped_downtrend = 0
    dropped_deep_dd = 0
    dropped_short = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res_tuple in ex.map(process_cand, candidates):
            tag, rec = res_tuple[0], res_tuple[1]
            if tag == "ok" and rec is not None:
                results.append(rec)
                if len(res_tuple) > 2 and res_tuple[2]:
                    series_by_code[rec["code"]] = {r["d"]: (r["c"], r["v"]) for r in res_tuple[2]}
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
    raw_today = sessions[-1] if sessions else ""
    closed_session = latest_closed_session(datetime.now(KST)).replace("-", ".")

    prev_payload = load_json(OUT_JSON, {}) or {}
    prev_book = prev_payload.get("performanceBook") if isinstance(prev_payload, dict) else []
    prev_archived = prev_payload.get("performanceArchived") if isinstance(prev_payload, dict) else None

    if raw_today and raw_today <= closed_session:
        # Fetch split-adjusted fchart series for active tracked codes not in today's candidate results.
        active_missing = sorted({
            r["code"]
            for r in (prev_book or [])
            if isinstance(r, dict)
            and r.get("status") in ("PENDING_ENTRY", "OPEN")
            and r.get("code")
            and r["code"] not in series_by_code
        })
        if active_missing:
            with ThreadPoolExecutor(max_workers=6) as ex:
                for code, rows in zip(active_missing, ex.map(lambda c: fetch_ohlcv(c, count=FCHART_COUNT), active_missing)):
                    if rows:
                        series_by_code[code] = {r["d"]: (r["c"], r["v"]) for r in rows}

    perf_book, perf_archived = update_pullback_book(
        prev_book, results, sessions, series_by_code, idx_map, raw_today,
        closed_session=closed_session, prev_archived=prev_archived,
    ) if raw_today else (prev_book or [], prev_archived or _empty_archived())
    perf_summary = summarize_pullback_book(perf_book, perf_archived)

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
        "performanceArchived": perf_archived,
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
BOOK_MAX_CLOSED = 100
BOOK_COOLDOWN_SESSIONS = 5
SETTLE_GRACE_SESSIONS = 10
CHECKPOINTS = ((5, "ret5d", "alpha5d", "d5"), (20, "ret20d", "alpha20d", "d20"), (60, "ret60d", "alpha60d", "d60"))


def _has_series_coverage(series, target_day):
    """True only when split-adjusted chart fetch succeeded and reaches at least target_day."""
    return isinstance(series, dict) and bool(series) and max(series.keys()) >= target_day


def _traded_close(series, day):
    """Return positive close for a traded day from a {day: (close, vol) | close} series, else None."""
    if not isinstance(series, dict) or day not in series:
        return None
    val = series[day]
    if isinstance(val, (tuple, list)):
        px = to_float(val[0]) if len(val) > 0 else None
        vol = to_float(val[1]) if len(val) > 1 else 1.0
        return px if (px and px > 0 and vol is not None and vol > 0) else None
    px = to_float(val)
    return px if (px and px > 0) else None


def _calc_alpha(net_pct, idx_series, entry_day, target_day):
    """Return net_pct - index_return_pct, or None whenever either index close is missing."""
    if net_pct is None or not isinstance(idx_series, dict):
        return None
    ie = to_float(idx_series.get(entry_day))
    it = to_float(idx_series.get(target_day))
    if not ie or ie <= 0 or not it or it <= 0:
        return None
    return round(net_pct - (it - ie) / ie * 100.0, 2)


def _empty_horizon_acc():
    return {"count": 0, "missing": 0, "sumNet": 0.0, "sumAlpha": 0.0, "alphaCount": 0, "wins": 0}


def _empty_tier_acc():
    return {
        "total": 0, "closed": 0, "missing": 0, "skipped": 0,
        "d5": _empty_horizon_acc(), "d20": _empty_horizon_acc(), "d60": _empty_horizon_acc(),
    }


def _empty_archived():
    return {k: _empty_tier_acc() for k in ("ALL", *TRACKABLE_TIERS)}


def _clone_archived(prev_archived):
    base = _empty_archived()
    if not isinstance(prev_archived, dict):
        return base
    for k in base:
        src = prev_archived.get(k)
        if not isinstance(src, dict):
            continue
        for f in ("total", "closed", "missing", "skipped"):
            base[k][f] = int(src.get(f) or 0)
        for hk in ("d5", "d20", "d60"):
            hs = src.get(hk)
            if isinstance(hs, dict):
                base[k][hk] = {
                    "count": int(hs.get("count") or 0),
                    "missing": int(hs.get("missing") or 0),
                    "sumNet": float(hs.get("sumNet") or 0.0),
                    "sumAlpha": float(hs.get("sumAlpha") or 0.0),
                    "alphaCount": int(hs.get("alphaCount") or 0),
                    "wins": int(hs.get("wins") or 0),
                }
    return base


def _fold_into_archived(archived, rows):
    for r in rows:
        keys = ["ALL"]
        if r.get("tier") in TRACKABLE_TIERS:
            keys.append(r["tier"])
        st = r.get("status")
        for k in keys:
            acc = archived[k]
            acc["total"] += 1
            if st == "CLOSED":
                acc["closed"] += 1
            elif st == "CLOSED_MISSING_PRICE":
                acc["missing"] += 1
            elif st == "SKIPPED_NO_PRICE":
                acc["skipped"] += 1
            for _, rk, ak, hk in CHECKPOINTS:
                val = r.get(rk)
                if val is not None:
                    acc[hk]["count"] += 1
                    acc[hk]["sumNet"] += float(val)
                    if float(val) > 0:
                        acc[hk]["wins"] += 1
                    av = r.get(ak)
                    if av is not None:
                        acc[hk]["sumAlpha"] += float(av)
                        acc[hk]["alphaCount"] += 1
                elif r.get(f"{rk}Missing"):
                    acc[hk]["missing"] += 1


def update_pullback_book(prev_book, items, sessions, price_series_by_code, idx_map, today,
                         closed_session=None, prev_archived=None):
    """Forward, zero-backfill Track B observation ledger (closed-session only, split-adjusted t+1/5/20/60)."""
    book = [dict(r) for r in (prev_book or []) if isinstance(r, dict) and r.get("code") and r.get("signalDate")]
    archived = _clone_archived(prev_archived)
    if not today or not sessions:
        return book, archived

    # B: Never freeze intraday prices or record intraday signals before market close.
    if closed_session and today > closed_session:
        return book, archived

    valid_sessions = [d for d in sessions if not closed_session or d <= closed_session]
    sess_idx = {d: i for i, d in enumerate(valid_sessions)}
    today_i = sess_idx.get(today)
    if today_i is None:
        return book, archived

    for rec in book:
        code = rec["code"]
        mkt = rec.get("market") if rec.get("market") in ("KOSPI", "KOSDAQ") else "KOSPI"
        series = (price_series_by_code or {}).get(code) or {}
        idx_series = (idx_map or {}).get(mkt) or {}

        # C, L: Exact t+1 entry from split-adjusted series. If chart fetch failed today, keep PENDING to retry.
        if rec.get("status") == "PENDING_ENTRY":
            sig_i = sess_idx.get(rec["signalDate"])
            if sig_i is not None and today_i >= sig_i + 1:
                entry_target = valid_sessions[sig_i + 1]
                if _has_series_coverage(series, entry_target):
                    entry_px = _traded_close(series, entry_target)
                    if entry_px is not None:
                        rec["status"] = "OPEN"
                        rec["entryDate"] = entry_target
                        rec["entryPrice"] = round(entry_px, 2)
                        entry_idx = to_float(idx_series.get(entry_target))
                        rec["entryIdx"] = round(entry_idx, 2) if (entry_idx and entry_idx > 0) else None
                        rec["lastDate"] = entry_target
                        rec["lastPrice"] = round(entry_px, 2)
                        rec["holdDays"] = 0
                        rec["netReturnPct"] = compute_net_return_pct(entry_px, entry_px)
                        rec["alphaPct"] = _calc_alpha(rec["netReturnPct"], idx_series, entry_target, entry_target)
                        rec["maxReturnPct"] = rec["netReturnPct"]
                    else:
                        rec["status"] = "SKIPPED_NO_PRICE"
                        rec["entryDate"] = entry_target
                        rec["entryPrice"] = None
                        rec["lastDate"] = today
                elif today_i >= sig_i + 1 + SETTLE_GRACE_SESSIONS:
                    rec["status"] = "SKIPPED_NO_PRICE"
                    rec["entryDate"] = entry_target
                    rec["entryPrice"] = None
                    rec["lastDate"] = today
            if rec.get("status") != "OPEN":
                continue

        if rec.get("status") != "OPEN":
            continue

        entry_day = rec.get("entryDate")
        ent_i = sess_idx.get(entry_day)
        if ent_i is None:
            continue

        # L: Require split-adjusted entry_day in the SAME fetched series (never mix with stale stored entryPrice).
        entry_adj = _traded_close(series, entry_day)
        if entry_adj is None:
            # Chart fetch failed (or delisted). Only close after +60 + grace sessions; otherwise retry next run.
            if today_i >= ent_i + 60 + SETTLE_GRACE_SESSIONS:
                rec["holdDays"] = max(0, today_i - ent_i)
                rec["status"] = "CLOSED_MISSING_PRICE"
                rec["exitDate"] = today
                rec["lastDate"] = today
                rec["ret60dMissing"] = True
            continue

        rec["entryPrice"] = round(entry_adj, 2)
        hold_days = max(0, today_i - ent_i)
        rec["holdDays"] = hold_days
        rec["lastDate"] = today

        # C, D, F, L: Compute +5 / +20 / +60 only when series actually covers target_day.
        for h, rk, ak, _ in CHECKPOINTS:
            if today_i >= ent_i + h and rec.get(rk) is None and not rec.get(f"{rk}Missing"):
                target_day = valid_sessions[ent_i + h]
                if not _has_series_coverage(series, target_day):
                    continue  # transient fetch lag -> retry next run
                px_t = _traded_close(series, target_day)
                if px_t is not None:
                    net_h = compute_net_return_pct(entry_adj, px_t)
                    rec[rk] = net_h
                    rec[ak] = _calc_alpha(net_h, idx_series, entry_day, target_day)
                else:
                    rec[f"{rk}Missing"] = True

        # E, L, M: Settle at +60; if halted on +60, wait up to SETTLE_GRACE_SESSIONS for resumption before marking missing.
        if today_i >= ent_i + 60:
            if rec.get("ret60d") is not None:
                rec["status"] = "CLOSED"
                rec["exitDate"] = valid_sessions[ent_i + 60]
                rec["lastPrice"] = round(_traded_close(series, rec["exitDate"]) or rec.get("lastPrice") or 0.0, 2)
                rec["netReturnPct"] = rec["ret60d"]
                rec["alphaPct"] = rec["alpha60d"]
            else:
                resumed = next(
                    (d for d in valid_sessions[ent_i + 60:today_i + 1] if _traded_close(series, d) is not None),
                    None,
                )
                if resumed:
                    px_res = _traded_close(series, resumed)
                    net_res = compute_net_return_pct(entry_adj, px_res)
                    rec["ret60d"] = net_res
                    rec["alpha60d"] = _calc_alpha(net_res, idx_series, entry_day, resumed)
                    rec["ret60dMissing"] = False
                    rec["status"] = "CLOSED"
                    rec["exitDate"] = resumed
                    rec["settledNote"] = "RESUMED"
                    rec["lastPrice"] = round(px_res, 2)
                    rec["netReturnPct"] = net_res
                    rec["alphaPct"] = rec["alpha60d"]
                elif today_i >= ent_i + 60 + SETTLE_GRACE_SESSIONS:
                    rec["status"] = "CLOSED_MISSING_PRICE"
                    rec["exitDate"] = today
                    rec["ret60dMissing"] = True
            continue

        # Live unrealized update while still OPEN (< 60 sessions).
        px_now = _traded_close(series, today)
        if px_now is not None:
            net_now = compute_net_return_pct(entry_adj, px_now)
            alpha_now = _calc_alpha(net_now, idx_series, entry_day, today)
            rec["lastPrice"] = round(px_now, 2)
            rec["netReturnPct"] = net_now
            rec["alphaPct"] = alpha_now
            prev_max = to_float(rec.get("maxReturnPct"))
            rec["maxReturnPct"] = round(max(prev_max, net_now), 2) if prev_max is not None else net_now

    # H: Per-tier independent recording so C_WATCH -> A_DOUBLE_PASS upgrade during cooldown is captured.
    existing_keys = {(r["signalDate"], r["code"], r.get("tier")) for r in book}
    recent_active = {
        (r["code"], r.get("tier"))
        for r in book
        if r.get("status") == "PENDING_ENTRY"
        or (r.get("status") == "OPEN" and int(r.get("holdDays") or 0) < BOOK_COOLDOWN_SESSIONS)
    }

    for it in items or []:
        code = it.get("code")
        tier = it.get("tier")
        if not code or tier not in TRACKABLE_TIERS or it.get("eventPinned") or it.get("riskBlocked"):
            continue
        if (today, code, tier) in existing_keys or (code, tier) in recent_active:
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
        existing_keys.add((today, code, tier))
        recent_active.add((code, tier))

    # A, O: NEVER prune PENDING_ENTRY or OPEN records; archive oldest completed rows beyond BOOK_MAX_CLOSED (100).
    active_rows = [r for r in book if r.get("status") in ("PENDING_ENTRY", "OPEN")]
    done_rows = [r for r in book if r.get("status") not in ("PENDING_ENTRY", "OPEN")]
    done_rows.sort(key=lambda r: (r["signalDate"], TIER_RANK.get(r.get("tier"), 9), r["code"]))
    if len(done_rows) > BOOK_MAX_CLOSED:
        overflow = done_rows[:-BOOK_MAX_CLOSED]
        _fold_into_archived(archived, overflow)
        done_rows = done_rows[-BOOK_MAX_CLOSED:]

    merged = done_rows + active_rows
    merged.sort(key=lambda r: (r["signalDate"], TIER_RANK.get(r.get("tier"), 9), r["code"]))
    return merged, archived


def summarize_pullback_book(book, archived=None):
    """Aggregate Track B forward outcomes by tier and checkpoint (merging archived completed stats)."""
    rows = [r for r in (book or []) if isinstance(r, dict)]
    arch = _clone_archived(archived)

    def build_tier(tier_key, subset):
        a = arch[tier_key]
        open_nets = [r["netReturnPct"] for r in subset if r.get("status") == "OPEN" and r.get("netReturnPct") is not None]
        horizons = {}
        for _, rk, ak, hk in CHECKPOINTS:
            ha = a[hk]
            vals = [float(r[rk]) for r in subset if r.get(rk) is not None]
            alphas = [float(r[ak]) for r in subset if r.get(rk) is not None and r.get(ak) is not None]
            miss = ha["missing"] + sum(1 for r in subset if r.get(rk) is None and r.get(f"{rk}Missing"))
            cnt = ha["count"] + len(vals)
            acnt = ha["alphaCount"] + len(alphas)
            if cnt == 0:
                horizons[hk] = {"count": 0, "missing": miss, "avgNetPct": None, "avgAlphaPct": None, "winRatePct": None}
            else:
                horizons[hk] = {
                    "count": cnt,
                    "missing": miss,
                    "avgNetPct": round((ha["sumNet"] + sum(vals)) / cnt, 2),
                    "avgAlphaPct": round((ha["sumAlpha"] + sum(alphas)) / acnt, 2) if acnt > 0 else None,
                    "winRatePct": round((ha["wins"] + sum(1 for v in vals if v > 0)) / cnt * 100.0, 1),
                }
        return {
            "total": a["total"] + len(subset),
            "recentUniqueCodes": len({r["code"] for r in subset}),
            "openCount": sum(1 for r in subset if r.get("status") == "OPEN"),
            "openAvgNetPct": round(sum(open_nets) / len(open_nets), 2) if open_nets else None,
            **horizons,
        }

    by_tier = {"ALL": build_tier("ALL", rows)}
    for t in TRACKABLE_TIERS:
        by_tier[t] = build_tier(t, [r for r in rows if r.get("tier") == t])

    a_all = arch["ALL"]
    return {
        "mode": "FORWARD_NO_BACKFILL_T1_ADJUSTED",
        "note": "장 마감 확정 종가 · 수정주가 기준 t+1 진입 · 비용 0.35% · 관찰 기록용(겹침 구간 포함, 매매 근거 아님)",
        "counts": {
            "total": a_all["total"] + len(rows),
            "pending": sum(1 for r in rows if r.get("status") == "PENDING_ENTRY"),
            "open": sum(1 for r in rows if r.get("status") == "OPEN"),
            "closed": a_all["closed"] + sum(1 for r in rows if r.get("status") == "CLOSED"),
            "missing": a_all["missing"] + sum(1 for r in rows if r.get("status") == "CLOSED_MISSING_PRICE"),
            "skipped": a_all["skipped"] + sum(1 for r in rows if r.get("status") == "SKIPPED_NO_PRICE"),
        },
        "byTier": by_tier,
    }


if __name__ == "__main__":
    main()
