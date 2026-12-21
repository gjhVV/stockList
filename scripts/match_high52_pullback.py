import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

DATA_DIR = "data"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
DEEP_LEDGER_JSON = "data/signal_ledger.json"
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
        return float(str(v).replace(",", "").strip())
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


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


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
        "preDualIntensity": round(pre_dual, 2) if pre_dual is not None else None,
        "postDualIntensity": round(post_dual, 2) if post_dual is not None else None,
        "rs5d": round(rs5d, 2) if rs5d is not None else None,
        "rs20d": round(rs20d, 2) if rs20d is not None else None,
        "safetyGrade": safety_grade,
        "flowSource": source_name,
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
                        if parsed.get(k) in (None, "UNKNOWN") and v not in (None, "UNKNOWN"):
                            parsed[k] = v
                flow_map[code] = parsed
            else:
                for k, v in parsed.items():
                    if prev.get(k) in (None, "UNKNOWN") and v not in (None, "UNKNOWN"):
                        prev[k] = v

    ingest(DEEP_FLOW_JSON, "deep_flow_picks", overwrite=True)
    ingest(DEEP_LEDGER_JSON, "signal_ledger", overwrite=False)
    return flow_map


def calc_flow_score(flow):
    if not flow:
        return None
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
    if not flow:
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
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code != 200:
            return []
        rows = []
        for m in FCHART_ROW_RE.finditer(res.text):
            d8, o_s, h_s, l_s, c_s, v_s = m.groups()
            c = float(c_s)
            if c <= 0:
                continue
            rows.append({
                "d": f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}",
                "o": float(o_s),
                "h": float(h_s),
                "l": float(l_s),
                "c": c,
                "v": max(0, int(float(v_s))),
            })
        rows.sort(key=lambda x: x["d"])
        return rows
    except Exception:
        return []


def collect_candidates(flow_map):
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
            mkt = mkt_new or (prev["market"] if prev else "")
            cands[code] = {
                "code": code,
                "name": name,
                "market": mkt,
                "source": prev["source"] if (prev and tag == "deep_flow_picks.json") else tag,
                "hasFlow": code in flow_map,
            }

    ordered = sorted(cands.values(), key=lambda x: (0 if x["hasFlow"] else 1, x["code"]))
    return ordered[:MAX_CANDIDATES], [tag for _, tag in sources]


def main():
    flow_map = load_flow_map()
    idx_map = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        rows = fetch_ohlcv(mkt, count=120)
        idx_map[mkt] = {r["d"]: r["c"] for r in rows}

    candidates, scanned_sources = collect_candidates(flow_map)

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

        mkt_key = cand["market"] or "KOSPI"
        market_unknown = not bool(cand["market"])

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

        flow = flow_map.get(cand["code"])
        flow_score = calc_flow_score(flow)
        risk_blocked = is_risk_blocked(flow)
        event_pinned = is_event_pinned(rows, vol_dry_ratio)
        flow_ok = is_flow_sustain_pass(flow)
        liq_pass_10eok = avg_val_20d >= MIN_INVEST_VAL_20D_KRW

        flow_eff = flow_score if flow_score is not None else 35.0
        action_score = round(max(0.0, min(100.0, trend_score * 0.55 + flow_eff * 0.45)), 1)

        if risk_blocked or event_pinned:
            tier, double_pass = "RISK_BLOCK", False
        elif not liq_pass_10eok:
            tier, double_pass = "D_SKIP", False
        elif flow and flow.get("deltaDualIntensity") is not None and flow["deltaDualIntensity"] < 0:
            tier, double_pass = "D_SKIP", False
        elif zone == "PULLBACK_SWEET" and 0.40 <= vol_dry_ratio <= 0.90 and flow_ok:
            tier, double_pass = "A_DOUBLE_PASS", True
        elif zone == "BREAKOUT_ZONE" and flow_ok:
            tier, double_pass = "B_BREAKOUT_WAIT", False
        elif zone == "PULLBACK_SWEET" and 0.40 <= vol_dry_ratio <= 0.90:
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

    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "scannedSources": scanned_sources,
        "candidatePoolCount": len(candidates),
        "matchedCount": len(results),
        "flowJoinedCount": sum(1 for r in results if r.get("flow") is not None),
        "doublePassCount": sum(1 for r in results if r.get("doublePass")),
        "eventPinnedCount": sum(1 for r in results if r.get("eventPinned")),
        "tierCounts": tier_counts,
        "droppedLowLiq": dropped_liq,
        "droppedDownTrend": dropped_downtrend,
        "droppedDeepDD": dropped_deep_dd,
        "droppedShortHist": dropped_short,
        "items": results,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[HIGH52 PULLBACK] saved {OUT_JSON} | pool={len(candidates)} | matched={len(results)} | "
        f"flow_joined={payload['flowJoinedCount']} | double_pass={payload['doublePassCount']} | "
        f"event_pinned={payload['eventPinnedCount']} | tiers={tier_counts} | "
        f"dropped_liq={dropped_liq} | dropped_downtrend={dropped_downtrend} | dropped_deep_dd={dropped_deep_dd}"
    )


if __name__ == "__main__":
    main()
