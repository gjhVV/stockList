import gzip
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

RAW_52W_GZ = "data/raw_52w_daily.json.gz"
WATCHLIST_JSON = "data/low52_watchlist.json"
LOW52_SIG_JSON = "data/low52_signals.json"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
DEEP_LEDGER_JSON = "data/signal_ledger.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_JSON = "data/low52_t0_similarity.json"

KST = timezone(timedelta(hours=9))
FCHART_COUNT = 320
LOOKBACK_52W = 240
SPARK_LEN = 60
MAX_DAYS_FROM_T0 = 45

HARD_MIN_VAL_20D_KRW = 300_000_000      # 3억 미만 완전 제외
MIN_INVEST_VAL_20D_KRW = 1_000_000_000  # 10억 미만 LOW_LIQ(D_SKIP) 태깅 및 진입 제외
SWEET_SPOT_T0_MIN = 3.0
SWEET_SPOT_T0_MAX = 15.0
SWEET_SPOT_MA20_MIN = -2.0
SWEET_SPOT_MA20_MAX = 8.0
MIN_FLOW_DEEP_SCORE = 45.0
SUMMARY_5D_SKIP_INTENSITY = -5.0        # Layer 2 5일 수급강도가 -5% 미만이면 D_SKIP

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
CODE_RE = re.compile(r"^[0-9A-Z]{6}$")

FLOW_CONTAINERS = ("picks", "qualified", "trades", "items", "candidates", "signals", "stocks", "rows", "passed")
SKIP_KEYS = {"launchBenchmark", "sampleLeaders", "marketContext", "series"}

FEATURES = [
    ("pre60_avg_range_pct", "60일 변동폭", 1.0),
    ("pre20_avg_range_pct", "20일 변동폭", 1.1),
    ("pre20_vol_ratio_vs60", "거래량 20/60", 1.25),
    ("pre10_vol_ratio_vs60", "거래량 10/60", 1.15),
    ("pre10_ret_pct", "10일 등락", 0.9),
    ("pre20_ret_pct", "20일 등락", 0.8),
    ("pre60_rs_pct", "60일 상대강도", 1.2),
]

TIER_RANK = {
    "A_DOUBLE_PASS": 0,
    "B_PRICE_READY": 1,
    "B_WAIT_PULLBACK": 2,
    "C_WATCH": 3,
    "D_SKIP": 4,
    "RISK_BLOCK": 5,
}


def normalize_market(mkt):
    s = str(mkt or "").strip().upper()
    if s in ("코스피", "KOSPI", "KS", "STK"):
        return "KOSPI"
    if s in ("코스닥", "KOSDAQ", "KQ", "KSQ"):
        return "KOSDAQ"
    return "KOSPI"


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


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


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
    launch_sim = to_float(pick_val((rec, em), ("launchSimPct", "simPct")))
    rs5d = to_float(pick_val((rec, em), ("rs5d",)))
    rs20d = to_float(pick_val((rec, em), ("rs20d",)))
    vol_surge = to_float(pick_val((rec, em), ("volSurgeRatio",)))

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
        "launchSimPct": round(launch_sim, 1) if launch_sim is not None else None,
        "rs5d": round(rs5d, 2) if rs5d is not None else None,
        "rs20d": round(rs20d, 2) if rs20d is not None else None,
        "volSurgeRatio": round(vol_surge, 2) if vol_surge is not None else None,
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
    """Layer 2: latest_flow.json 전종목(영문 혼합 코드 포함) 고정 5거래일 수급 로드"""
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
            mkt_raw = str(r.get("marketCode") or r.get("market") or "").strip().upper()
            mkt = "KOSDAQ" if ("KOSDAQ" in mkt_raw or "닥" in mkt_raw) else ("KOSPI" if mkt_raw else "")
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
        score += 10.0 if dd > 0 else (-15.0 if dd < 0 else 0.0)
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


def is_flow_pass(flow):
    """A_DOUBLE_PASS는 Layer 1(DEEP_VERIFIED) + SAFE 검증 완료 종목만 허용"""
    if not flow or flow.get("flowTier") != "DEEP_VERIFIED":
        return False
    deep = flow.get("deepScore")
    dual5 = flow.get("recent5dDualIntensity")
    dd = flow.get("deltaDualIntensity")
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()
    return (
        deep is not None and deep >= MIN_FLOW_DEEP_SCORE
        and dual5 is not None and dual5 > 0
        and dd is not None and dd > 0
        and grade == "SAFE"
    )


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def iqr(vals):
    if len(vals) < 4:
        return max(1e-6, (max(vals) - min(vals)) if vals else 1.0)
    s = sorted(vals)
    q1 = s[len(s) // 4]
    q3 = s[(len(s) * 3) // 4]
    return max(1e-6, q3 - q1)


def mean_safe(vals):
    return sum(vals) / len(vals) if vals else 0.0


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


def build_index_map(index_series):
    out = {"KOSPI": {}, "KOSDAQ": {}}
    for mkt, rows in (index_series or {}).items():
        nm = normalize_market(mkt)
        m = out.setdefault(nm, {})
        for r in (rows or []):
            d = r.get("d")
            c = r.get("c")
            if d and c:
                m[d] = float(c)

    for mkt in ("KOSPI", "KOSDAQ"):
        live_rows = fetch_ohlcv(mkt, count=360)
        if live_rows:
            m = out.setdefault(mkt, {})
            for r in live_rows:
                m[r["d"]] = float(r["c"])
    return out


def calc_rs_pct(rows, end_idx, idx_map, market):
    m = idx_map.get(normalize_market(market)) or {}
    if not m or end_idx < 60:
        return 0.0
    d_now = rows[end_idx]["d"]
    d_prev = rows[end_idx - 60]["d"]
    c_now = rows[end_idx]["c"]
    c_prev = rows[end_idx - 60]["c"]
    if c_prev <= 0:
        return 0.0
    stock_ret = (c_now - c_prev) / c_prev * 100.0

    idx_now = m.get(d_now)
    idx_prev = m.get(d_prev)
    if not idx_now or not idx_prev:
        dates = sorted(m.keys())
        prev_dates = [d for d in dates if d <= d_now]
        if len(prev_dates) > 60:
            idx_now = m[prev_dates[-1]]
            idx_prev = m[prev_dates[-61]]
    if not idx_now or not idx_prev or idx_prev <= 0:
        return round(stock_ret, 2)
    mkt_ret = (idx_now - idx_prev) / idx_prev * 100.0
    return round(stock_ret - mkt_ret, 2)


def calc_window_features(rows, end_idx, idx_map=None, market="KOSPI"):
    if end_idx < 60:
        return None
    s60 = rows[end_idx - 59:end_idx + 1]
    s20 = rows[end_idx - 19:end_idx + 1]
    s10 = rows[end_idx - 9:end_idx + 1]

    def avg_range_pct(seg):
        arr = []
        for r in seg:
            c = r.get("c", 0)
            if c > 0:
                arr.append((r.get("h", c) - r.get("l", c)) / c * 100.0)
        return mean_safe(arr)

    v60 = max(1.0, mean_safe([r.get("v", 0) for r in s60]))
    v20 = mean_safe([r.get("v", 0) for r in s20])
    v10 = mean_safe([r.get("v", 0) for r in s10])

    c_end = rows[end_idx].get("c", 0)
    c_10 = rows[end_idx - 10].get("c", c_end)
    c_20 = rows[end_idx - 20].get("c", c_end)
    if c_end <= 0 or c_10 <= 0 or c_20 <= 0:
        return None

    return {
        "pre60_avg_range_pct": round(avg_range_pct(s60), 3),
        "pre20_avg_range_pct": round(avg_range_pct(s20), 3),
        "pre20_vol_ratio_vs60": round(v20 / v60, 3),
        "pre10_vol_ratio_vs60": round(v10 / v60, 3),
        "pre10_ret_pct": round((c_end - c_10) / c_10 * 100.0, 2),
        "pre20_ret_pct": round((c_end - c_20) / c_20 * 100.0, 2),
        "pre60_rs_pct": calc_rs_pct(rows, end_idx, idx_map or {}, market),
    }


def collect_candidates(flow_map):
    cands = {}
    wl = load_json(WATCHLIST_JSON, {})
    for key in ("signals", "watchlist"):
        for r in (wl.get(key) or []):
            if not isinstance(r, dict):
                continue
            code = norm_code(r.get("code"))
            if code:
                cands[code] = {
                    "code": code,
                    "name": r.get("name") or code,
                    "market": normalize_market(r.get("market")),
                    "source": "watchlist",
                    "watchlistStatus": str(r.get("status") or ("SIGNAL" if key == "signals" else "WATCHING")).upper(),
                    "adoptsMatched": r.get("adoptsMatched") or "",
                }

    sig = load_json(LOW52_SIG_JSON, {})
    for key in ("items", "picks", "candidates", "signals"):
        for r in (sig.get(key) or []):
            if not isinstance(r, dict):
                continue
            code = norm_code(r.get("code") or r.get("itemCode"))
            if code and code not in cands:
                cands[code] = {
                    "code": code,
                    "name": r.get("name") or r.get("stockName") or code,
                    "market": normalize_market(r.get("market")),
                    "source": "low52_sig",
                    "watchlistStatus": "CANDIDATE",
                    "adoptsMatched": "",
                }

    for src_path, src_tag in ((DEEP_FLOW_JSON, "deep_flow"), (DEEP_LEDGER_JSON, "signal_ledger")):
        raw_d = load_json(src_path, None)
        if not raw_d:
            continue
        recs = []
        walk_flow_records(raw_d, recs)
        for code, r in recs:
            if code in cands or code not in flow_map:
                continue
            cands[code] = {
                "code": code,
                "name": r.get("name") or r.get("stockName") or code,
                "market": normalize_market(r.get("indexKey") or r.get("market")),
                "source": src_tag,
                "watchlistStatus": "CANDIDATE",
                "adoptsMatched": "",
            }

    return list(cands.values())


def similarity_score(vec, center, scale):
    num = 0.0
    den = 0.0
    details = []
    for key, label, w in FEATURES:
        d = abs(vec[key] - center[key]) / max(scale[key], 1e-6)
        item_sim = math.exp(-1.15 * d) * 100.0
        num += item_sim * w
        den += w
        details.append({
            "key": key,
            "label": label,
            "value": vec[key],
            "targetMedian": round(center[key], 3),
            "sim": round(item_sim, 1),
        })
    details.sort(key=lambda x: -x["sim"])
    return round(num / den, 1), details


def calc_rebound_metrics(rows, t0_idx, pct_from_t0):
    curr_close = rows[-1]["c"]
    ma20 = mean_safe([r["c"] for r in rows[-20:]])
    ma20_reclaim_pct = round((curr_close - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0

    pre_seg = rows[max(0, t0_idx - 19):t0_idx + 1]
    post_seg = rows[t0_idx + 1:] if t0_idx + 1 < len(rows) else rows[-1:]
    recent5_seg = post_seg[-5:] if len(post_seg) >= 5 else post_seg

    pre_vols = [r["v"] for r in pre_seg]
    post_vols = [r["v"] for r in post_seg]
    recent5_vols = [r["v"] for r in recent5_seg]

    pre_med = max(1.0, median(pre_vols))
    post_med = median(post_vols)
    recent5_med = median(recent5_vols)
    post_max = max(post_vols) if post_vols else 0.0
    pre_mean = max(1.0, mean_safe(pre_vols))
    post_mean = mean_safe(post_vols)

    vol_rebound_ratio = round(min(20.0, post_med / pre_med), 2)
    vol_recent5_ratio = round(min(20.0, recent5_med / pre_med), 2)
    vol_rebound_mean = round(post_mean / pre_mean, 2)

    vol_spike_fade = bool(
        len(post_vols) >= 5
        and vol_rebound_mean >= 5.0
        and post_max > 0
        and (recent5_med / post_max) < 0.20
    )
    eff_vol_ratio = min(vol_rebound_ratio, vol_recent5_ratio) if vol_spike_fade else vol_rebound_ratio

    if ma20_reclaim_pct < -2.0:
        ma20_pts = max(-20.0, (ma20_reclaim_pct + 2.0) * 2.5)
    elif ma20_reclaim_pct <= 5.0:
        ma20_pts = 10.0 + ((ma20_reclaim_pct + 2.0) / 7.0) * 15.0
    else:
        ma20_pts = 20.0

    if eff_vol_ratio >= 1.0:
        vol_pts = min(25.0, (eff_vol_ratio - 1.0) * 18.0)
    else:
        vol_pts = max(-20.0, (eff_vol_ratio - 1.0) * 20.0)

    fade_penalty = 15.0 if vol_spike_fade else 0.0

    overheat_penalty = 0.0
    if pct_from_t0 > SWEET_SPOT_T0_MAX:
        overheat_penalty += min(25.0, (pct_from_t0 - SWEET_SPOT_T0_MAX) * 2.0)
    if ma20_reclaim_pct > SWEET_SPOT_MA20_MAX:
        overheat_penalty += min(20.0, (ma20_reclaim_pct - SWEET_SPOT_MA20_MAX) * 2.5)
    overheat_penalty = round(overheat_penalty, 1)

    if pct_from_t0 > SWEET_SPOT_T0_MAX or ma20_reclaim_pct > SWEET_SPOT_MA20_MAX:
        entry_zone = "OVERHEATED"
    elif pct_from_t0 < 0.0:
        entry_zone = "BELOW_T0"
    elif (
        SWEET_SPOT_T0_MIN <= pct_from_t0 <= SWEET_SPOT_T0_MAX
        and SWEET_SPOT_MA20_MIN <= ma20_reclaim_pct <= SWEET_SPOT_MA20_MAX
    ):
        entry_zone = "SWEET_SPOT"
    else:
        entry_zone = "EARLY_BASE"

    score = round(max(0.0, min(100.0, 50.0 + ma20_pts + vol_pts - overheat_penalty - fade_penalty)), 1)
    return (
        score,
        vol_rebound_ratio,
        vol_recent5_ratio,
        vol_rebound_mean,
        vol_spike_fade,
        ma20_reclaim_pct,
        overheat_penalty,
        entry_zone,
    )


def days_age_factor(days_from_t0):
    if 2 <= days_from_t0 <= 30:
        return 1.03
    if days_from_t0 <= 45:
        return 0.96
    return 0.80


def classify_tier(liq_pass, entry_zone, vol_rebound_ratio, vol_spike_fade, flow, risk_blocked):
    if risk_blocked:
        return "RISK_BLOCK", False
    if not liq_pass or entry_zone == "BELOW_T0":
        return "D_SKIP", False

    if flow:
        if flow.get("flowTier") == "DEEP_VERIFIED":
            if flow.get("deltaDualIntensity") is not None and flow["deltaDualIntensity"] < 0:
                return "D_SKIP", False
        elif flow.get("flowTier") == "SUMMARY_5D":
            if flow.get("recent5dDualIntensity") is not None and flow["recent5dDualIntensity"] < SUMMARY_5D_SKIP_INTENSITY:
                return "D_SKIP", False

    if vol_spike_fade:
        return "C_WATCH", False

    flow_ok = is_flow_pass(flow)
    if entry_zone == "SWEET_SPOT" and vol_rebound_ratio >= 1.5 and flow_ok:
        return "A_DOUBLE_PASS", True
    if entry_zone == "OVERHEATED" and flow_ok:
        return "B_WAIT_PULLBACK", False

    summary_neg = bool(
        flow and flow.get("flowTier") == "SUMMARY_5D"
        and flow.get("recent5dDualIntensity") is not None
        and flow["recent5dDualIntensity"] < 0
    )
    if entry_zone == "SWEET_SPOT" and vol_rebound_ratio >= 1.5 and not summary_neg:
        return "B_PRICE_READY", False
    return "C_WATCH", False


def main():
    if not os.path.exists(RAW_52W_GZ):
        print(f"[ERROR] Missing {RAW_52W_GZ}")
        return

    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    idx_map = build_index_map(raw.get("indexSeries"))
    deep_flow_map = load_flow_map()
    latest_flow_map, latest_flow_updated_at, latest_flow_path = load_latest_flow_map()

    success_profiles = []
    for st in (raw.get("stocks") or []):
        if st.get("label") != 1:
            continue
        rows = st.get("rows") or []
        t0_pos = int(st.get("t0Pos", 65))
        mkt = normalize_market(st.get("market"))
        feats = calc_window_features(rows, t0_pos, idx_map=idx_map, market=mkt)
        if feats:
            success_profiles.append({
                "code": st.get("code"),
                "name": st.get("name"),
                "market": mkt,
                "t0Date": st.get("t0Date"),
                "maxRallyPct": st.get("maxRallyPct"),
                "feats": feats,
            })

    if len(success_profiles) < 5:
        print(f"[ERROR] Not enough success profiles: {len(success_profiles)}")
        return

    center = {}
    scale = {}
    for key, _, _ in FEATURES:
        vals = [p["feats"][key] for p in success_profiles]
        center[key] = median(vals)
        scale[key] = iqr(vals) * 1.05

    candidates = collect_candidates(deep_flow_map)

    def process_cand(cand):
        rows = fetch_ohlcv(cand["code"], count=FCHART_COUNT)
        if len(rows) < 70:
            return "short", None

        recent20 = rows[-20:]
        avg_val_20d = sum(r["c"] * r["v"] for r in recent20) / len(recent20)
        if avg_val_20d < HARD_MIN_VAL_20D_KRW:
            return "liq", None

        w_start = max(0, len(rows) - LOOKBACK_52W)
        t0_idx = min(range(w_start, len(rows)), key=lambda i: rows[i]["c"])
        days_from_t0 = len(rows) - 1 - t0_idx
        if days_from_t0 > MAX_DAYS_FROM_T0:
            return "stale", None
        if t0_idx < 60:
            return "short", None

        latest_rec = latest_flow_map.get(cand["code"])
        mkt = latest_rec["market"] if (latest_rec and latest_rec.get("market")) else cand["market"]

        feats = calc_window_features(rows, t0_idx, idx_map=idx_map, market=mkt)
        if not feats:
            return "short", None

        raw_score, details = similarity_score(feats, center, scale)
        sim_score = round(min(99.9, raw_score * days_age_factor(days_from_t0)), 1)

        t0_close = rows[t0_idx]["c"]
        curr_close = rows[-1]["c"]
        pct_from_t0 = round((curr_close - t0_close) / t0_close * 100.0, 2) if t0_close > 0 else 0.0

        (
            rebound_score,
            vol_rebound_ratio,
            vol_recent5_ratio,
            vol_rebound_mean,
            vol_spike_fade,
            ma20_reclaim_pct,
            overheat_penalty,
            entry_zone,
        ) = calc_rebound_metrics(rows, t0_idx, pct_from_t0)

        flow = enrich_with_latest_flow(deep_flow_map.get(cand["code"]), latest_rec, avg_val_20d, curr_close)
        flow_score = calc_flow_score(flow)
        risk_blocked = is_risk_blocked(flow)
        liq_pass_10eok = avg_val_20d >= MIN_INVEST_VAL_20D_KRW
        tier, double_pass = classify_tier(
            liq_pass_10eok, entry_zone, vol_rebound_ratio, vol_spike_fade, flow, risk_blocked
        )

        flow_eff = flow_score if flow_score is not None else 35.0
        status_bonus = 5.0 if cand["watchlistStatus"] == "SIGNAL" else (2.0 if cand["watchlistStatus"].startswith("WATCH") else 0.0)
        action_score = round(max(0.0, min(100.0, sim_score * 0.25 + rebound_score * 0.35 + flow_eff * 0.40 + status_bonus)), 1)

        best_peer = None
        best_peer_sim = -1.0
        for p in success_profiles:
            p_sim, _ = similarity_score(feats, p["feats"], scale)
            if p_sim > best_peer_sim:
                best_peer_sim = p_sim
                best_peer = p

        spark_rows = rows[-SPARK_LEN:]
        spark_closes = [round(r["c"], 1) for r in spark_rows]
        t0_pos_spark = t0_idx - (len(rows) - len(spark_rows))

        return "ok", {
            "code": cand["code"],
            "name": cand["name"],
            "market": mkt,
            "source": cand["source"],
            "watchlistStatus": cand["watchlistStatus"],
            "adoptsMatched": cand["adoptsMatched"],
            "avgVal20dEok": round(avg_val_20d / 1e8, 2),
            "liqPass10Eok": liq_pass_10eok,
            "t0Date": rows[t0_idx]["d"],
            "t0Close": int(t0_close),
            "daysFromT0": days_from_t0,
            "currClose": int(curr_close),
            "pctFromT0": pct_from_t0,
            "entryZone": entry_zone,
            "overheatPenalty": overheat_penalty,
            "tier": tier,
            "doublePass": double_pass,
            "riskBlocked": risk_blocked,
            "actionScore": action_score,
            "similarityScore": sim_score,
            "rawSimilarityScore": raw_score,
            "reboundScore": rebound_score,
            "flowScore": flow_score,
            "flow": flow,
            "volReboundRatio": vol_rebound_ratio,
            "volRecent5Ratio": vol_recent5_ratio,
            "volReboundMean": vol_rebound_mean,
            "volSpikeFade": vol_spike_fade,
            "ma20ReclaimPct": ma20_reclaim_pct,
            "spark60": spark_closes,
            "t0PosInSpark": t0_pos_spark if 0 <= t0_pos_spark < len(spark_closes) else None,
            "nearestPeer": {
                "code": best_peer["code"],
                "name": best_peer["name"],
                "t0Date": best_peer["t0Date"],
                "maxRallyPct": best_peer["maxRallyPct"],
                "peerSim": best_peer_sim,
            } if best_peer else None,
            "topMatches": details[:2],
            "features": feats,
        }

    results = []
    dropped_low_liq = 0
    dropped_stale_t0 = 0
    dropped_short_hist = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        for tag, rec in ex.map(process_cand, candidates):
            if tag == "ok" and rec is not None:
                results.append(rec)
            elif tag == "liq":
                dropped_low_liq += 1
            elif tag == "stale":
                dropped_stale_t0 += 1
            else:
                dropped_short_hist += 1

    results.sort(key=lambda x: (TIER_RANK.get(x["tier"], 9), -x["actionScore"], -x["similarityScore"]))

    tier_counts = {}
    for r in results:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1

    deep_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "DEEP_VERIFIED")
    summary_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "SUMMARY_5D")

    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "chartWindowDays": SPARK_LEN,
        "lookback52wDays": LOOKBACK_52W,
        "maxDaysFromT0": MAX_DAYS_FROM_T0,
        "featureEvalPoint": "T0_AT_BOTTOM",
        "scoreWeights": {"similarity": 0.25, "rebound": 0.35, "flow": 0.40},
        "successCount": len(success_profiles),
        "candidateCount": len(results),
        "flowPoolSize": len(deep_flow_map),
        "latestFlowSource": latest_flow_path,
        "latestFlowUpdatedAt": latest_flow_updated_at,
        "latestFlowUniverseCount": len(latest_flow_map),
        "flowJoinedCount": deep_joined + summary_joined,
        "deepFlowJoinedCount": deep_joined,
        "summaryFlowJoinedCount": summary_joined,
        "doublePassCount": sum(1 for r in results if r.get("doublePass")),
        "volSpikeFadeCount": sum(1 for r in results if r.get("volSpikeFade")),
        "lowLiqTaggedCount": sum(1 for r in results if not r.get("liqPass10Eok")),
        "tierCounts": tier_counts,
        "droppedLowLiq": dropped_low_liq,
        "droppedStaleT0": dropped_stale_t0,
        "droppedShortHist": dropped_short_hist,
        "targetProfile": {
            key: {"label": label, "median": round(center[key], 3), "iqr": round(scale[key], 3)}
            for key, label, _ in FEATURES
        },
        "items": results,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[T0 SIMILARITY] saved {OUT_JSON} | success={len(success_profiles)} | matched={len(results)} | "
        f"flow_joined={payload['flowJoinedCount']}(deep={deep_joined}, 5d={summary_joined}) | "
        f"double_pass={payload['doublePassCount']} | spike_fade={payload['volSpikeFadeCount']} | "
        f"tiers={tier_counts} | dropped_liq={dropped_low_liq} | dropped_stale={dropped_stale_t0}"
    )


if __name__ == "__main__":
    main()
