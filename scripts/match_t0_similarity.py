import gzip
import html as html_lib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_indicators import (  # noqa: E402
    calc_kalman_trend,
    calc_squeeze_momentum,
    compute_watchdog_indicators,
)

RAW_52W_GZ = "data/raw_52w_daily.json.gz"
BLUEPRINT_JSON = "data/blueprint_52w_report.json"
WATCHLIST_JSON = "data/low52_watchlist.json"
LOW52_SIG_JSON = "data/low52_signals.json"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
DEEP_LEDGER_JSON = "data/signal_ledger.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_JSON = "data/low52_t0_similarity.json"

KST = timezone(timedelta(hours=9))
FCHART_COUNT = 340
LOOKBACK_52W = 240
SPARK_LEN = 60
MIN_PROFILE_RALLY_PCT = 40.0
MAX_DAYS_FROM_T0 = 45
MAX_BASE_DAYS_FROM_T0 = 120             # 바닥 다지기(T0 대비 +25% 이내 또는 52주 레인지 하위 35%) 허용 상한
MAX_LOW_RANGE_POS_PCT = 35.0
MAX_LATEST_FLOW_EXTRA_CANDS = 80        # latest_flow.json 저가권 수급 유입 추가 후보 상한
MAX_ONDEMAND_DEEP_ENRICH = 45           # 상위 유동성 후보 온디맨드 T0 수급·안전성 정밀 검증 상한

HARD_MIN_VAL_20D_KRW = 300_000_000      # 3억 미만 완전 제외
MIN_INVEST_VAL_20D_KRW = 1_000_000_000  # 10억 미만 LOW_LIQ(D_SKIP) 태깅 및 진입 제외
SWEET_SPOT_T0_MIN = 2.0
SWEET_SPOT_T0_MAX = 18.0
SWEET_SPOT_MA20_MIN = -2.0
SWEET_SPOT_MA20_MAX = 9.0
MIN_FLOW_DEEP_SCORE = 45.0
SUMMARY_5D_SKIP_INTENSITY = -5.0        # Layer 2 5일 수급강도가 -5% 미만이면 D_SKIP
DISCLOSURE_LOOKBACK_DAYS = 30
OVERHANG_WARN_DAYS = 180
REQUEST_DELAY_SEC = 0.08

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
CODE_RE = re.compile(r"^[0-9A-Z]{6}$")
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")
TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
ETF_PREFIX_RE = re.compile(
    r"^(KODEX|TIGER|RISE|ACE|SOL|HANARO|KOSEF|ARIRANG|PLUS|TIMEFOLIO|TIME|KIWOOM|BNK|FOCUS|HERO|WOORI|KBSTAR|WON|1Q|KoAct|VITA|TREX|SMART|TRUSTON|KINDEX|UNICORN|MIGHTY|ITF|N2|MIDAS|마이티|마이다스|에셋플러스|파워|히어로즈)\b|\b(ETF|ETN)\b",
    re.IGNORECASE,
)
PREF_CODE_RE = re.compile(r"^\d{5}[5-9KLMN]$", re.IGNORECASE)
PREF_NAME_RE = re.compile(r"(\d?우B?|\d?우\(전환\))$")

DANGER_DISCLOSURE_KEYWORDS = (
    "유상증자", "전환사채", "신주인수권부사채", "교환사채", "감자결정", "자본감소",
    "배임", "횡령", "불성실공시", "상장적격성", "회생절차", "매매거래정지",
    "관리종목지정", "공개매수", "주식교환", "간이주식교환", "상장폐지", "정리매매",
)
OVERHANG_KEYWORDS = ("유상증자", "전환사채", "신주인수권부사채", "교환사채", "감자결정", "자본감소")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}

FLOW_CONTAINERS = ("picks", "qualified", "trades", "items", "candidates", "signals", "stocks", "rows", "passed")
SKIP_KEYS = {"launchBenchmark", "sampleLeaders", "marketContext", "series"}

# 가격·거래량 기반 T0 구조 피처 (7개)
FEATURES = [
    ("pre60_avg_range_pct", "60일 변동폭", 1.0),
    ("pre20_avg_range_pct", "20일 변동폭", 1.1),
    ("pre20_vol_ratio_vs60", "거래량 20/60", 1.25),
    ("pre10_vol_ratio_vs60", "거래량 10/60", 1.15),
    ("pre10_ret_pct", "10일 등락", 0.9),
    ("pre20_ret_pct", "20일 등락", 0.8),
    ("pre60_rs_pct", "60일 상대강도", 1.2),
]

# 성공군 T0 전후 외인·기관 매매동향 피처 (5개, raw_52w_daily.json.gz에서 직접 추출)
FLOW_T0_FEATURES = [
    ("pre20_dual_int", "저점전20일 수급강도", 1.2),
    ("pre10_dual_pos_rate", "저점전10일 쌍매수비율", 1.3),
    ("pre60_f_int", "저점전60일 외인강도", 1.0),
    ("pre10_vs_pre20_dual_int", "저점 전 10일 수급 변화(20일 대비)", 1.4),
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


def parse_int(v):
    n = to_float(v)
    return int(round(n)) if n is not None else 0


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def normalize_date_dot(raw):
    m = DATE_ANY_RE.search(str(raw or ""))
    return f"{m.group(1)}.{m.group(2)}.{m.group(3)}" if m else ""


def strip_html(raw):
    return " ".join(html_lib.unescape(TAG_RE.sub(" ", raw or "")).split())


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


def is_excluded_instrument(raw, code_override=""):
    raw = raw or {}
    if raw.get("isSpac") or raw.get("isPreferred") or raw.get("isReit") or raw.get("isEtf"):
        return True
    if raw.get("isHalt") or raw.get("isHalted") or raw.get("halted") or raw.get("isTradingHalt") or raw.get("isSuspended"):
        return True
    name = str(raw.get("name") or raw.get("stockName") or "")
    code = norm_code(code_override or raw.get("code") or raw.get("itemCode"))
    if any(k in name for k in ("스팩", "SPAC", "기업인수", "리츠", "REIT", "인프라", "거래정지", "매매정지")):
        return True
    if ETF_PREFIX_RE.search(name):
        return True
    if PREF_CODE_RE.match(code) or PREF_NAME_RE.search(name):
        return True
    sp = [to_float(x) for x in (raw.get("sparkline") or [])]
    sp = [x for x in sp if x is not None and x > 0]
    if len(sp) >= 5 and min(sp) == max(sp):
        return True
    return False


def is_event_pinned_series(rows):
    if len(rows) < 15:
        return False
    closes = [float(r["c"]) for r in rows[-15:] if r.get("c", 0) > 0]
    if len(closes) < 15:
        return False
    min_c, max_c = min(closes), max(closes)
    if min_c <= 0:
        return False
    band_pct = ((max_c - min_c) / min_c) * 100.0
    distinct_ratio = len({round(c, 1) for c in closes}) / len(closes)
    return band_pct <= 2.2 and distinct_ratio <= 0.6


def load_blueprint_auc_map():
    bp = load_json(BLUEPRINT_JSON, {})
    auc_map = {}
    for bucket in ("topFlowVolSignals", "topPriceConfirmSignals"):
        for r in (bp.get(bucket) or []):
            if isinstance(r, dict) and r.get("feature") and r.get("auc") is not None:
                auc_map[str(r["feature"])] = float(r["auc"])
    return auc_map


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
            name = str(r.get("name") or r.get("stockName") or "").strip()
            raw_f5 = r.get("foreign5d")
            raw_i5 = r.get("inst5d")
            f5d = to_float(raw_f5 if raw_f5 is not None else r.get("foreignNet"))
            i5d = to_float(raw_i5 if raw_i5 is not None else r.get("instNet"))
            f_streak = int(to_float(r.get("foreignStreak")) or 0)
            i_streak = int(to_float(r.get("instStreak")) or 0)
            p_streak = int(to_float(r.get("indivStreak")) or 0)
            mval_eok = to_float(r.get("marketValue"))
            px = to_float(r.get("price"))
            sp = [to_float(x) for x in (r.get("sparkline") or [])]
            sp = [x for x in sp if x is not None and x > 0]
            ret1m = ((sp[-1] - sp[0]) / sp[0] * 100.0) if len(sp) >= 5 and sp[0] > 0 else None
            mkt_raw = str(r.get("marketCode") or r.get("market") or "").strip().upper()
            mkt = "KOSDAQ" if ("KOSDAQ" in mkt_raw or "닥" in mkt_raw) else ("KOSPI" if mkt_raw else "")
            out[code] = {
                "code": code,
                "name": name or code,
                "foreign5d": f5d if f5d is not None else 0.0,
                "inst5d": i5d if i5d is not None else 0.0,
                "foreignStreak": f_streak,
                "instStreak": i_streak,
                "indivStreak": p_streak,
                "marketValueEok": round(mval_eok, 1) if mval_eok is not None else None,
                "price": px if px is not None else 0.0,
                "ret1m": round(ret1m, 2) if ret1m is not None else None,
                "market": mkt,
                "updatedAt": updated_at,
                "raw": r,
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
    elif grade == "CAUTION":
        score -= 10.0
    elif grade not in ("", "UNKNOWN"):
        score -= 25.0
    return round(max(0.0, min(100.0, score)), 1)


def is_risk_blocked(flow, event_pinned=False):
    if event_pinned:
        return True
    if not flow:
        return False
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()
    return grade == "DROP"


def is_flow_pass(flow):
    """A_DOUBLE_PASS는 Layer 1(DEEP_VERIFIED) + SAFE 검증 완료 + 양수 수급 전환 종목만 허용"""
    if not flow or flow.get("flowTier") != "DEEP_VERIFIED":
        return False
    deep = flow.get("deepScore")
    dual5 = flow.get("recent5dDualIntensity")
    dd = flow.get("deltaDualIntensity")
    grade = str(flow.get("safetyGrade") or "UNKNOWN").upper()
    if grade != "SAFE" or dual5 is None or dual5 <= 0 or dd is None or dd <= 0:
        return False
    if deep is not None and deep >= MIN_FLOW_DEEP_SCORE:
        return True
    f_score = calc_flow_score(flow)
    return bool(f_score is not None and f_score >= 50.0 and dual5 >= 1.5 and dd >= 10.0)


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


def fetch_json_api(url, referer="https://m.stock.naver.com/"):
    hdrs = dict(HEADERS)
    hdrs["Referer"] = referer
    try:
        res = requests.get(url, headers=hdrs, timeout=8)
        if res.status_code != 200 or res.text.lstrip().startswith("<"):
            return None
        return res.json()
    except Exception:
        return None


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


def fetch_stock_trend_window(code, start_dot, now_kst, max_pages=3):
    """후보 종목의 T0 전후 일별 외인·기관 순매수 조회 (네이버 모바일 API)"""
    by_date = {}
    seen = set()
    bizdate = now_kst.strftime("%Y%m%d")
    start_d8 = start_dot.replace(".", "")
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"

    for attempt in range(max_pages):
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60&bizdate={bizdate}"
        data = fetch_json_api(url, referer=ref)
        if data is None and attempt == 0:
            data = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60", referer=ref)
        if data is None:
            break

        items = data if isinstance(data, list) else (data.get("dealTrendInfos") or data.get("result") or data.get("items") or [])
        if not isinstance(items, list) or not items:
            break

        added = 0
        oldest_d8 = None
        for row in items:
            if not isinstance(row, dict):
                continue
            d_dot = normalize_date_dot(row.get("bizdate") or row.get("localTradedAt") or row.get("date"))
            if not d_dot:
                continue
            d8 = d_dot.replace(".", "")
            if oldest_d8 is None or d8 < oldest_d8:
                oldest_d8 = d8
            if d_dot in seen:
                continue
            seen.add(d_dot)

            close_p = parse_int(row.get("closePrice"))
            vol = parse_int(row.get("accumulatedTradingVolume"))
            inst_q = parse_int(row.get("organPureBuyQuant"))
            frgn_q = parse_int(row.get("foreignerPureBuyQuant"))
            if close_p <= 0:
                continue
            by_date[d_dot] = {
                "d": d_dot,
                "c": close_p,
                "v": max(0, vol),
                "fq": frgn_q,
                "iq": inst_q,
                "fv": frgn_q * close_p,
                "iv": inst_q * close_p,
                "tv": close_p * max(0, vol),
            }
            added += 1

        if added == 0 or not oldest_d8 or oldest_d8 <= start_d8:
            break
        try:
            bizdate = (datetime.strptime(oldest_d8, "%Y%m%d").date() - timedelta(days=1)).strftime("%Y%m%d")
        except ValueError:
            break
        time.sleep(REQUEST_DELAY_SEC)

    return by_date


def extract_finance_values(fin_json, keyword):
    if not isinstance(fin_json, dict):
        return []
    info = fin_json.get("financeInfo") or fin_json
    titles = info.get("trTitleList") or []
    rows = info.get("rowList") or []
    valid_keys = [
        t.get("key") for t in titles
        if t.get("key") and str(t.get("isConsensus", "N")).upper() != "Y"
    ] or [t.get("key") for t in titles if t.get("key")]

    for row in rows:
        if keyword in str(row.get("title") or ""):
            cols = row.get("columns") or {}
            vals = []
            for k in valid_keys:
                cell = cols.get(k)
                raw_v = cell.get("value") if isinstance(cell, dict) else cell
                v = to_float(raw_v)
                if v is not None:
                    vals.append(v)
            return vals
    return []


def check_safety_ondemand(code, now_kst):
    """naver_deep_flow_crawler.py와 동일한 기준의 재무·공시 지뢰 검증"""
    hard_reasons = []
    soft_warnings = []
    penalty = 0.0
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"

    basic = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/basic", referer=ref)
    if isinstance(basic, dict):
        stop_info = basic.get("tradeStopType")
        if isinstance(stop_info, dict):
            stop_name = str(stop_info.get("name") or "").upper()
            stop_text = str(stop_info.get("text") or "")
            is_normal = ("TRADING" in stop_name) or ("운영" in stop_text)
            is_stop = ("정지" in stop_text) or any(k in stop_name for k in ("STOP", "HALT", "SUSPEND"))
            if is_stop and not is_normal:
                hard_reasons.append(f"시장경보:{stop_text or stop_name}")
        for fld in ("stockStatus", "marketWarning", "investmentCaution", "warningText"):
            txt = str(basic.get(fld) or "")
            for tag in ("관리종목", "투자경고", "투자위험", "거래정지"):
                if tag in txt and f"시장경보:{tag}" not in hard_reasons:
                    hard_reasons.append(f"시장경보:{tag}")

    fin_ratios = {}
    annual = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/finance/annual", referer=ref)
    if isinstance(annual, dict):
        op_a = extract_finance_values(annual, "영업이익")
        opm_a = extract_finance_values(annual, "영업이익률")
        debt_a = extract_finance_values(annual, "부채비율")
        roe_a = extract_finance_values(annual, "ROE")
        pbr_a = extract_finance_values(annual, "PBR")
        if roe_a:
            fin_ratios["roe"] = round(roe_a[-1], 2)
        if opm_a:
            fin_ratios["opMargin"] = round(opm_a[-1], 2)
        if debt_a:
            fin_ratios["debtRatio"] = round(debt_a[-1], 1)
        if pbr_a:
            fin_ratios["pbrAnnual"] = round(pbr_a[-1], 2)
        if len(op_a) >= 3 and all(x < 0 for x in op_a[-3:]):
            hard_reasons.append("3년연속영업적자")
        if debt_a:
            if debt_a[-1] < 0:
                hard_reasons.append("자본잠식(부채비율음수)")
            elif debt_a[-1] >= 400.0 and op_a and op_a[-1] < 0:
                hard_reasons.append(f"고부채적자(부채{debt_a[-1]:.0f}%)")
        if pbr_a and roe_a and 0 < pbr_a[-1] < 0.3 and roe_a[-1] < 0:
            soft_warnings.append("가치함정주의")
            penalty += 5.0

    quarter = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/finance/quarter", referer=ref)
    if isinstance(quarter, dict):
        op_q = extract_finance_values(quarter, "영업이익")
        if op_q and op_q[-1] < 0:
            soft_warnings.append("최근분기적자")
            penalty += 8.0

    hard_cutoff = now_kst.date() - timedelta(days=DISCLOSURE_LOOKBACK_DAYS)
    warn_cutoff = now_kst.date() - timedelta(days=OVERHANG_WARN_DAYS)
    disc_data = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/disclosure?pageSize=40&page=1", referer=ref)
    raw_list = []
    if isinstance(disc_data, list):
        raw_list = disc_data
    elif isinstance(disc_data, dict):
        raw_list = disc_data.get("disclosures") or disc_data.get("items") or disc_data.get("result") or []

    seen_overhang = set()
    overhang_pen_added = False
    for item in raw_list[:40]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("tit") or "").strip()
        d_dot = normalize_date_dot(item.get("datetime") or item.get("date") or item.get("regDate") or item.get("dt"))
        if not title or not d_dot:
            continue
        try:
            nd = datetime.strptime(d_dot, "%Y.%m.%d").date()
        except ValueError:
            continue
        if nd < warn_cutoff:
            continue
        if nd >= hard_cutoff:
            for kw in DANGER_DISCLOSURE_KEYWORDS:
                if kw in title:
                    hard_reasons.append(f"최근공시:{kw}({d_dot[5:]})")
                    break
        else:
            for kw in OVERHANG_KEYWORDS:
                if kw in title and kw not in seen_overhang:
                    seen_overhang.add(kw)
                    soft_warnings.append(f"오버행주의:{kw}({d_dot[5:]})")
                    if not overhang_pen_added:
                        penalty += 10.0
                        overhang_pen_added = True
                    break
        if len(hard_reasons) >= 3:
            break

    return {
        "grade": "DROP" if hard_reasons else ("CAUTION" if soft_warnings else "SAFE"),
        "hardReasons": hard_reasons,
        "softWarnings": soft_warnings,
        "penalty": penalty,
        "finRatios": fin_ratios,
    }


def fetch_industry_name_map():
    """네이버 업종 코드 -> 한글 업종명 전체 79개 매핑표 (pageSize=60 페이징, 원시 업종#코드 노출 방지)"""
    out = {}
    for page in range(1, 4):
        data = fetch_json_api(f"https://m.stock.naver.com/api/stocks/industry?page={page}&pageSize=60")
        if not isinstance(data, dict):
            break
        grps = data.get("groups") or []
        for g in grps:
            if isinstance(g, dict) and g.get("no") is not None and g.get("name"):
                out[str(g["no"]).strip()] = str(g["name"]).strip()
        if len(grps) < 60:
            break
    return out


def _parse_num_suffix(raw):
    if raw is None:
        return None
    s = str(raw).replace(",", "").replace("배", "").replace("%", "").replace("원", "").strip()
    return to_float(s)


def fetch_valuation_and_sector(code, industry_map, latest_flow_map, stock_ret20_pct, fin_ratios=None):
    """종목별 PER/PBR/외인소진율/한글업종명 + 업종 시총 1위 대장주 대비 키맞추기 갭 산출"""
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"
    integ = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/integration", referer=ref)
    out = dict(fin_ratios or {})
    if not isinstance(integ, dict):
        return out

    info_map = {}
    for x in (integ.get("totalInfos") or []):
        if isinstance(x, dict) and x.get("code"):
            info_map[str(x["code"])] = x.get("value")

    per_v = _parse_num_suffix(info_map.get("per"))
    pbr_v = _parse_num_suffix(info_map.get("pbr"))
    cns_per = _parse_num_suffix(info_map.get("cnsPer"))
    frgn_v = _parse_num_suffix(info_map.get("foreignRate"))
    if per_v is not None:
        out["per"] = round(per_v, 2)
    if pbr_v is not None:
        out["pbr"] = round(pbr_v, 2)
    elif out.get("pbrAnnual") is not None:
        out["pbr"] = out["pbrAnnual"]
    if cns_per is not None:
        out["cnsPer"] = round(cns_per, 2)
    if frgn_v is not None:
        out["foreignRate"] = round(frgn_v, 2)
    if info_map.get("marketValue"):
        out["marketCapText"] = str(info_map["marketValue"]).strip()

    ind_code = str(integ.get("industryCode") or "").strip()
    if ind_code and ind_code in industry_map:
        out["sectorName"] = industry_map[ind_code]

    # 업종 대장주(시총 최상위 비교종목) 대비 1개월(20거래일) 키맞추기 갭
    peers = [p for p in (integ.get("industryCompareInfo") or []) if isinstance(p, dict) and p.get("itemCode")]
    peers.sort(key=lambda p: _parse_num_suffix(p.get("marketValue")) or 0.0, reverse=True)
    leader = None
    for p in peers:
        p_code = norm_code(p.get("itemCode"))
        if p_code and p_code != code:
            leader = (p_code, str(p.get("stockName") or p_code).strip())
            break
    if leader:
        l_code, l_name = leader
        l_rec = latest_flow_map.get(l_code)
        l_ret1m = l_rec.get("ret1m") if l_rec else None
        out["sectorLeader"] = {"code": l_code, "name": l_name, "ret1m": l_ret1m}
        if l_ret1m is not None and stock_ret20_pct is not None:
            out["sectorCatchupGapPct"] = round(float(stock_ret20_pct) - float(l_ret1m), 1)
    return out


def summarize_flow_slice(rows):
    valid = [r for r in rows if r.get("fv") is not None and r.get("iv") is not None and (r.get("tv") or 0) > 0]
    if not valid:
        return None
    n = len(valid)
    sum_f = sum(r["fv"] for r in valid)
    sum_i = sum(r["iv"] for r in valid)
    sum_tv = sum(r["tv"] for r in valid)
    dual_pos = sum(1 for r in valid if (r["fv"] + r["iv"]) > 0)
    return {
        "cov": n / max(1, len(rows)),
        "f_int": (sum_f / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "i_int": (sum_i / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "dual_int": ((sum_f + sum_i) / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "dual_pos_rate": (dual_pos / n) * 100.0,
        "n": n,
    }


def extract_t0_flow_features(aligned_rows, t0_idx):
    """T0 직전 정보만으로 성공군·후보군 공통 수급 피처를 만든다."""
    pre20 = aligned_rows[max(0, t0_idx - 20):t0_idx]
    pre10 = aligned_rows[max(0, t0_idx - 10):t0_idx]
    pre60 = aligned_rows[max(0, t0_idx - 60):t0_idx]
    s_pre20 = summarize_flow_slice(pre20)
    s_pre10 = summarize_flow_slice(pre10)
    s_pre60 = summarize_flow_slice(pre60)

    if not s_pre20 or s_pre20["cov"] < 0.5:
        return None

    pre20_dual = round(s_pre20["dual_int"], 2)
    pre10_dual = round(s_pre10["dual_int"], 2) if (s_pre10 and s_pre10["cov"] >= 0.5) else pre20_dual
    pre10_pos = round(s_pre10["dual_pos_rate"], 1) if (s_pre10 and s_pre10["cov"] >= 0.5) else round(s_pre20["dual_pos_rate"], 1)
    pre60_f = round(s_pre60["f_int"], 2) if (s_pre60 and s_pre60["cov"] >= 0.4) else round(s_pre20["f_int"], 2)
    pre10_vs_pre20 = round(pre10_dual - pre20_dual, 2)

    return {
        "pre20_dual_int": pre20_dual,
        "pre10_dual_int": pre10_dual,
        "pre10_dual_pos_rate": pre10_pos,
        "pre60_f_int": pre60_f,
        "pre10_vs_pre20_dual_int": pre10_vs_pre20,
        # Legacy display fields; neither participates in candidate matching or ML scoring.
        "post_dual_int": None,
        "delta_dual_int": pre10_vs_pre20,
    }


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

    kal = calc_kalman_trend(rows, end_idx=end_idx)
    sqz = calc_squeeze_momentum(rows, end_idx=end_idx)

    return {
        "pre60_avg_range_pct": round(avg_range_pct(s60), 3),
        "pre20_avg_range_pct": round(avg_range_pct(s20), 3),
        "pre20_vol_ratio_vs60": round(v20 / v60, 3),
        "pre10_vol_ratio_vs60": round(v10 / v60, 3),
        "pre10_ret_pct": round((c_end - c_10) / c_10 * 100.0, 2),
        "pre20_ret_pct": round((c_end - c_20) / c_20 * 100.0, 2),
        "pre60_rs_pct": calc_rs_pct(rows, end_idx, idx_map or {}, market),
        "kalman_dev_pct": kal.get("kalmanDevPct"),
        "sqz_ratio": sqz.get("sqzRatio"),
        "sqz_mom_pct": sqz.get("sqzMomPct"),
    }


def calc_watchdog_bonus(wd, ret5d_pct):
    """Watchdog 시계열 신호(스퀴즈 폭발·동적박스 돌파·웨이브렛 추세·Z과열) 기반 보정 (-2.5 ~ +5.0)"""
    if not wd:
        return 0.0
    bonus = 0.0
    sqz_state = wd.get("sqzState")
    if sqz_state == "RELEASE_UP":
        bonus += 3.0
    elif sqz_state == "EXPAND_UP" and wd.get("kalmanAbove"):
        bonus += 1.5
    elif sqz_state == "COILING" and wd.get("kalmanAbove"):
        bonus += 1.0

    if wd.get("box2BreakoutUp"):
        bonus += 2.0
    if wd.get("waveletRegime") == "TREND" and ret5d_pct > 0:
        bonus += 1.0
    pz = wd.get("priceZ20")
    if pz is not None and pz >= 2.2:
        bonus -= 2.5
    return round(max(-2.5, min(5.0, bonus)), 1)


def collect_candidates(flow_map, latest_flow_map):
    cands = {}
    wl = load_json(WATCHLIST_JSON, {})
    for key in ("signals", "watchlist"):
        for r in (wl.get(key) or []):
            if not isinstance(r, dict):
                continue
            code = norm_code(r.get("code"))
            if code and not is_excluded_instrument(r, code):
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
            if code and code not in cands and not is_excluded_instrument(r, code):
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
            if code in cands or code not in flow_map or is_excluded_instrument(r, code):
                continue
            cands[code] = {
                "code": code,
                "name": r.get("name") or r.get("stockName") or code,
                "market": normalize_market(r.get("indexKey") or r.get("market")),
                "source": src_tag,
                "watchlistStatus": "CANDIDATE",
                "adoptsMatched": "",
            }

    # Layer 2 전종목에서 1개월 눌림/저가권 + 외인/기관 수급 유입 종목 추가 보강
    extra_pullbacks = []
    for code, lr in latest_flow_map.items():
        if code in cands or is_excluded_instrument(lr.get("raw"), code):
            continue
        if lr["price"] < 1000:
            continue
        ret1m = lr.get("ret1m")
        if ret1m is None or not (-28.0 <= ret1m <= 10.0):
            continue
        dual_val = (lr["foreign5d"] + lr["inst5d"]) * lr["price"]
        strong_flow = (
            (lr["foreign5d"] > 0 and lr["inst5d"] > 0)
            or lr["foreignStreak"] >= 2
            or lr["instStreak"] >= 2
        )
        if not (strong_flow and dual_val >= 100_000_000):  # 5일 외인·기관 합산 순매수 1억 이상
            continue
        extra_pullbacks.append((
            1 if (lr["foreign5d"] > 0 and lr["inst5d"] > 0) else 0,
            lr["foreignStreak"] + lr["instStreak"],
            dual_val,
            lr,
        ))

    extra_pullbacks.sort(key=lambda x: x[:3], reverse=True)
    for _, _, _, lr in extra_pullbacks[:MAX_LATEST_FLOW_EXTRA_CANDS]:
        cands[lr["code"]] = {
            "code": lr["code"],
            "name": lr["name"],
            "market": normalize_market(lr.get("market")),
            "source": "latest_low_flow",
            "watchlistStatus": "CANDIDATE",
            "adoptsMatched": "",
        }

    return list(cands.values())


def weighted_similarity(vec, center, scale, feat_specs, auc_map=None):
    num = 0.0
    den = 0.0
    details = []
    auc_map = auc_map or {}
    for key, label, base_w in feat_specs:
        if key not in vec or vec[key] is None or key not in center:
            continue
        auc = auc_map.get(key)
        w = base_w * (1.0 + max(0.0, auc - 0.55) * 1.5) if auc else base_w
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
    if den <= 0:
        return None, []
    details.sort(key=lambda x: -x["sim"])
    return round(num / den, 1), details


def calc_rebound_metrics(rows, t0_idx, pct_from_t0):
    curr_close = rows[-1]["c"]
    ma20 = mean_safe([r["c"] for r in rows[-20:]])
    ma20_reclaim_pct = round((curr_close - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0
    c5_prev = rows[-6]["c"] if len(rows) >= 6 else rows[0]["c"]
    ret5d_pct = round((curr_close - c5_prev) / c5_prev * 100.0, 2) if c5_prev > 0 else 0.0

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
    eff_vol_ratio = min(vol_rebound_ratio, vol_recent5_ratio) if vol_spike_fade else max(vol_rebound_ratio, vol_recent5_ratio)

    vol_confirmed = bool(
        (not vol_spike_fade)
        and (
            vol_recent5_ratio >= 1.25
            or vol_rebound_ratio >= 1.25
            or (vol_recent5_ratio >= 1.05 and ma20_reclaim_pct >= 0.0 and ret5d_pct > 0.0)
        )
    )

    if ma20_reclaim_pct < -2.0:
        ma20_pts = max(-20.0, (ma20_reclaim_pct + 2.0) * 2.5)
    elif ma20_reclaim_pct <= 6.0:
        ma20_pts = 10.0 + ((ma20_reclaim_pct + 2.0) / 8.0) * 15.0
    else:
        ma20_pts = 20.0

    if eff_vol_ratio >= 1.0:
        vol_pts = min(25.0, (eff_vol_ratio - 1.0) * 18.0)
    else:
        vol_pts = max(-20.0, (eff_vol_ratio - 1.0) * 20.0)

    mom_pts = clamp(ret5d_pct * 0.6, -6.0, 6.0)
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

    score = round(max(0.0, min(100.0, 50.0 + ma20_pts + vol_pts + mom_pts - overheat_penalty - fade_penalty)), 1)
    return (
        score,
        vol_rebound_ratio,
        vol_recent5_ratio,
        vol_rebound_mean,
        vol_spike_fade,
        vol_confirmed,
        ma20_reclaim_pct,
        ret5d_pct,
        overheat_penalty,
        entry_zone,
    )


def days_age_factor(days_from_t0):
    if 2 <= days_from_t0 <= 30:
        return 1.03
    if days_from_t0 <= 60:
        return 0.98
    if days_from_t0 <= MAX_BASE_DAYS_FROM_T0:
        return 0.93
    return 0.80


def classify_tier(
    liq_pass, entry_zone, vol_confirmed, vol_spike_fade,
    vol_rebound_ratio, vol_recent5_ratio, ma20_reclaim_pct, ret5d_pct, flow, risk_blocked
):
    if risk_blocked:
        return "RISK_BLOCK", False
    if not liq_pass or entry_zone == "BELOW_T0":
        return "D_SKIP", False

    if flow:
        if flow.get("flowTier") == "DEEP_VERIFIED":
            dd = flow.get("deltaDualIntensity")
            d5 = flow.get("recent5dDualIntensity")
            if dd is not None and dd < -2.0 and (d5 is None or d5 < 0):
                return "D_SKIP", False
        elif flow.get("flowTier") == "SUMMARY_5D":
            if flow.get("recent5dDualIntensity") is not None and flow["recent5dDualIntensity"] < SUMMARY_5D_SKIP_INTENSITY:
                return "D_SKIP", False

    if vol_spike_fade:
        return "C_WATCH", False

    flow_ok = is_flow_pass(flow)
    # 패턴 B: 투매 바닥 후 거래량이 말라 죽지 않은 상태(>=0.70x)에서 외인·기관 강한 매집으로 20일선 돌파 + 5일 상승 전환
    accum_breakout = bool(
        flow_ok
        and ma20_reclaim_pct >= 0.0
        and ret5d_pct > 0.0
        and max(vol_rebound_ratio, vol_recent5_ratio) >= 0.70
        and float((flow or {}).get("recent5dDualIntensity") or 0.0) >= 2.0
    )

    if entry_zone == "SWEET_SPOT" and flow_ok and (vol_confirmed or accum_breakout):
        return "A_DOUBLE_PASS", True
    if entry_zone == "OVERHEATED" and flow_ok:
        return "B_WAIT_PULLBACK", False

    grade = str((flow or {}).get("safetyGrade") or "UNKNOWN").upper()
    summary_neg = bool(
        flow and flow.get("flowTier") == "SUMMARY_5D"
        and flow.get("recent5dDualIntensity") is not None
        and flow["recent5dDualIntensity"] < 0
    )
    deep_neg = bool(
        flow and flow.get("flowTier") == "DEEP_VERIFIED"
        and flow.get("recent5dDualIntensity") is not None
        and flow["recent5dDualIntensity"] < 0
    )
    # 매수 준비: (1) 거래량 돌파 SWEET_SPOT, (2) 수급 검증 완료 + 20일선 안착 SWEET_SPOT/EARLY_BASE
    if entry_zone == "SWEET_SPOT" and vol_confirmed and not summary_neg and not deep_neg and grade in ("SAFE", "UNKNOWN"):
        return "B_PRICE_READY", False
    if entry_zone == "SWEET_SPOT" and flow_ok and ma20_reclaim_pct >= 0.0 and max(vol_rebound_ratio, vol_recent5_ratio) >= 0.70:
        return "B_PRICE_READY", False
    if entry_zone == "EARLY_BASE" and flow_ok and ma20_reclaim_pct >= -1.0 and ret5d_pct > 0.0:
        return "B_PRICE_READY", False
    return "C_WATCH", False


def build_ondemand_deep_flow(existing_flow, trend_by_date, rows, t0_idx, safety_info, latest_rec):
    """후보 종목의 일별 수급·안전성으로 DEEP_VERIFIED 수급 객체 생성"""
    aligned = []
    for r in rows:
        fl = trend_by_date.get(r["d"])
        aligned.append({
            **r,
            "fq": fl["fq"] if fl else None,
            "iq": fl["iq"] if fl else None,
            "fv": fl["fv"] if fl else None,
            "iv": fl["iv"] if fl else None,
            "tv": fl["tv"] if fl else None,
        })

    t0_flow_feats = extract_t0_flow_features(aligned, t0_idx)

    valid_days = [r for r in aligned if r.get("fv") is not None and r.get("iv") is not None and (r.get("tv") or 0) > 0]
    if len(valid_days) < 10:
        return existing_flow, t0_flow_feats

    rec5 = valid_days[-5:]
    prev5 = valid_days[-10:-5] if len(valid_days) >= 10 else valid_days[:5]
    rec20 = valid_days[-20:]
    s_rec5 = summarize_flow_slice(rec5)
    s_prev5 = summarize_flow_slice(prev5)
    s_rec20 = summarize_flow_slice(rec20)
    if not s_rec5 or not s_rec20:
        return existing_flow, t0_flow_feats

    dual5 = round(s_rec5["dual_int"], 2)
    dual20 = round(s_rec20["dual_int"], 2)
    delta_5v5 = round(s_rec5["dual_int"] - (s_prev5["dual_int"] if s_prev5 else 0.0), 2)
    # Deep-flow freshness uses the current 5d-vs-previous-5d change, which is known now.
    delta_dual = delta_5v5
    pre_dual = t0_flow_feats["pre20_dual_int"] if t0_flow_feats else round(s_prev5["dual_int"], 2) if s_prev5 else 0.0
    post_dual = dual5

    # 이미 deep_flow_picks.json에 검증된 종목이면 기존 deepScore/safety 유지하되 T0 수급 피처만 보강
    if existing_flow and existing_flow.get("flowTier") == "DEEP_VERIFIED":
        merged = dict(existing_flow)
        if merged.get("deltaDualIntensity") is None:
            merged["deltaDualIntensity"] = delta_dual
        if merged.get("preDualIntensity") is None:
            merged["preDualIntensity"] = pre_dual
        if merged.get("postDualIntensity") is None:
            merged["postDualIntensity"] = post_dual
        return merged, t0_flow_feats

    # 온디맨드 정밀 deepScore 산출 (naver_deep_flow_crawler.py 기준 정합)
    blended_flow = dual5 * 0.65 + dual20 * 0.35
    flow_part = clamp((blended_flow + 1.5) / 8.5, 0.0, 1.0) * 42.0
    delta_part = clamp((delta_dual + 2.0) / 10.0, 0.0, 1.0) * 30.0
    pos_rate_part = (s_rec5["dual_pos_rate"] / 100.0) * 18.0
    streak_bonus = 0.0
    if latest_rec:
        if latest_rec["foreignStreak"] >= 2 and latest_rec["instStreak"] >= 2:
            streak_bonus = 10.0
        elif latest_rec["foreignStreak"] >= 2 or latest_rec["instStreak"] >= 2:
            streak_bonus = 5.0
    dump_pen = min(15.0, abs(dual5 + 5.0) * 0.8) if dual5 < -5.0 else 0.0
    safety_pen = float((safety_info or {}).get("penalty") or 0.0)
    deep_score = round(clamp(flow_part + delta_part + pos_rate_part + streak_bonus - dump_pen - safety_pen, 0.0, 100.0), 1)

    safety_grade = (safety_info or {}).get("grade", "UNKNOWN")
    out_flow = {
        "deepScore": deep_score,
        "recent5dDualIntensity": dual5,
        "deltaDualIntensity": round(delta_dual, 2),
        "deltaIntensity5v5": delta_5v5,
        "flowFadeWarn": bool(delta_5v5 < -10.0),
        "rebalanceFlag": False,
        "rebalanceSpikeDates": [],
        "preDualIntensity": round(pre_dual, 2),
        "postDualIntensity": round(post_dual, 2),
        "launchSimPct": None,
        "rs5d": None,
        "rs20d": None,
        "volSurgeRatio": None,
        "safetyGrade": safety_grade,
        "hardReasons": (safety_info or {}).get("hardReasons") or [],
        "softWarnings": (safety_info or {}).get("softWarnings") or [],
        "flowTier": "DEEP_VERIFIED",
        "flowSource": "t0_deep_verified",
        "flowUpdatedAt": valid_days[-1]["d"],
    }
    if latest_rec:
        out_flow["foreignStreak"] = latest_rec["foreignStreak"]
        out_flow["instStreak"] = latest_rec["instStreak"]
        out_flow["indivStreak"] = latest_rec["indivStreak"]
        out_flow["marketValueEok"] = latest_rec["marketValueEok"]
    return out_flow, t0_flow_feats


def main():
    if not os.path.exists(RAW_52W_GZ):
        print(f"[ERROR] Missing {RAW_52W_GZ}")
        return

    now_kst = datetime.now(KST)
    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    auc_map = load_blueprint_auc_map()
    idx_map = build_index_map(raw.get("indexSeries"))
    deep_flow_map = load_flow_map()
    latest_flow_map, latest_flow_updated_at, latest_flow_path = load_latest_flow_map()

    success_profiles = []
    success_flow_profiles = []
    for st in (raw.get("stocks") or []):
        # Big rallies define the price pattern; the ML label is a separate after-cost return target.
        if (to_float(st.get("maxRallyPct")) or 0.0) < MIN_PROFILE_RALLY_PCT:
            continue
        rows = st.get("rows") or []
        t0_pos = int(st.get("t0Pos", 65))
        mkt = normalize_market(st.get("market"))
        feats = calc_window_features(rows, t0_pos, idx_map=idx_map, market=mkt)
        flow_feats = extract_t0_flow_features(rows, t0_pos)
        if feats:
            success_profiles.append({
                "code": st.get("code"),
                "name": st.get("name"),
                "market": mkt,
                "t0Date": st.get("t0Date"),
                "maxRallyPct": st.get("maxRallyPct"),
                "feats": feats,
                "flowFeats": flow_feats,
            })
        if flow_feats:
            success_flow_profiles.append(flow_feats)

    if len(success_profiles) < 5:
        print(f"[ERROR] Not enough success profiles: {len(success_profiles)}")
        return

    center = {}
    scale = {}
    for key, _, _ in FEATURES:
        vals = [p["feats"][key] for p in success_profiles]
        center[key] = median(vals)
        scale[key] = iqr(vals) * 1.05

    flow_center = {}
    flow_scale = {}
    if len(success_flow_profiles) >= 5:
        for key, _, _ in FLOW_T0_FEATURES:
            vals = [f[key] for f in success_flow_profiles if f.get(key) is not None]
            if len(vals) >= 5:
                flow_center[key] = median(vals)
                flow_scale[key] = iqr(vals) * 1.05

    candidates = collect_candidates(deep_flow_map, latest_flow_map)

    # Pass 1: 전 후보 OHLCV + 가격/거래량 T0 유사도 + 반등 지표 + 기존 수급 결합
    def process_cand_pass1(cand):
        rows = fetch_ohlcv(cand["code"], count=FCHART_COUNT)
        if len(rows) < 70:
            return "short", None

        recent20 = rows[-20:]
        avg_val_20d = sum(r["c"] * r["v"] for r in recent20) / len(recent20)
        if avg_val_20d < HARD_MIN_VAL_20D_KRW:
            return "liq", None

        w_start = max(0, len(rows) - LOOKBACK_52W)
        t0_idx = min(range(w_start, len(rows)), key=lambda i: rows[i]["c"])
        high240 = max(r["h"] for r in rows[w_start:])
        t0_close = rows[t0_idx]["c"]
        curr_close = rows[-1]["c"]
        days_from_t0 = len(rows) - 1 - t0_idx
        pct_from_t0 = round((curr_close - t0_close) / t0_close * 100.0, 2) if t0_close > 0 else 0.0
        range_pos_pct = (
            round((curr_close - t0_close) / (high240 - t0_close) * 100.0, 1)
            if high240 > t0_close else 50.0
        )

        # 최근 45거래일 신저가 반전 OR 120거래일 이내 바닥권(T0 대비 +25% 이내 또는 52주 레인지 하위 35%) 허용
        in_low_base = (days_from_t0 <= MAX_BASE_DAYS_FROM_T0) and (
            pct_from_t0 <= 25.0 or range_pos_pct <= MAX_LOW_RANGE_POS_PCT
        )
        if days_from_t0 > MAX_DAYS_FROM_T0 and not in_low_base:
            return "stale", None
        if t0_idx < 60:
            return "short", None

        latest_rec = latest_flow_map.get(cand["code"])
        mkt = latest_rec["market"] if (latest_rec and latest_rec.get("market")) else cand["market"]

        feats = calc_window_features(rows, t0_idx, idx_map=idx_map, market=mkt)
        if not feats:
            return "short", None

        raw_price_sim, price_details = weighted_similarity(feats, center, scale, FEATURES, auc_map=auc_map)
        if raw_price_sim is None:
            return "short", None
        price_sim = round(min(99.9, raw_price_sim * days_age_factor(days_from_t0)), 1)

        (
            rebound_score,
            vol_rebound_ratio,
            vol_recent5_ratio,
            vol_rebound_mean,
            vol_spike_fade,
            vol_confirmed,
            ma20_reclaim_pct,
            ret5d_pct,
            overheat_penalty,
            entry_zone,
        ) = calc_rebound_metrics(rows, t0_idx, pct_from_t0)

        event_pinned = is_event_pinned_series(rows)
        flow = enrich_with_latest_flow(deep_flow_map.get(cand["code"]), latest_rec, avg_val_20d, curr_close)
        flow_score = calc_flow_score(flow)
        risk_blocked = is_risk_blocked(flow, event_pinned=event_pinned)
        liq_pass_10eok = avg_val_20d >= MIN_INVEST_VAL_20D_KRW
        tier, double_pass = classify_tier(
            liq_pass_10eok, entry_zone, vol_confirmed, vol_spike_fade,
            vol_rebound_ratio, vol_recent5_ratio, ma20_reclaim_pct, ret5d_pct, flow, risk_blocked
        )

        flow_eff = flow_score if flow_score is not None else 35.0
        status_bonus = 5.0 if cand["watchlistStatus"] == "SIGNAL" else (2.0 if cand["watchlistStatus"].startswith("WATCH") else 0.0)
        watchdog_live = compute_watchdog_indicators(rows)
        watchdog_bonus = calc_watchdog_bonus(watchdog_live, ret5d_pct)
        action_score = round(max(0.0, min(100.0, price_sim * 0.25 + rebound_score * 0.35 + flow_eff * 0.40 + status_bonus + watchdog_bonus)), 1)

        best_peer = None
        best_peer_sim = -1.0
        for p in success_profiles:
            p_sim, _ = weighted_similarity(feats, p["feats"], scale, FEATURES, auc_map=auc_map)
            if p_sim is not None and p_sim > best_peer_sim:
                best_peer_sim = p_sim
                best_peer = p

        spark_rows = rows[-SPARK_LEN:]
        spark_closes = [round(r["c"], 1) for r in spark_rows]
        t0_pos_spark = t0_idx - (len(rows) - len(spark_rows))

        rec = {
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
            "rangePosPct": range_pos_pct,
            "ret5dPct": ret5d_pct,
            "entryZone": entry_zone,
            "overheatPenalty": overheat_penalty,
            "tier": tier,
            "doublePass": double_pass,
            "riskBlocked": risk_blocked,
            "eventPinned": event_pinned,
            "actionScore": action_score,
            "similarityScore": price_sim,
            "rawSimilarityScore": raw_price_sim,
            "priceVolSimScore": price_sim,
            "flowTrendSimScore": None,
            "reboundScore": rebound_score,
            "flowScore": flow_score,
            "flow": flow,
            "t0FlowFeatures": None,
            "watchdog": watchdog_live,
            "watchdogBonus": watchdog_bonus,
            "volReboundRatio": vol_rebound_ratio,
            "volRecent5Ratio": vol_recent5_ratio,
            "volReboundMean": vol_rebound_mean,
            "volSpikeFade": vol_spike_fade,
            "volConfirmed": vol_confirmed,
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
            "topMatches": price_details[:2],
            "features": feats,
            # Pass 2 임시 참조용(저장 전 제거)
            "_rows": rows,
            "_t0Idx": t0_idx,
            "_priceDetails": price_details,
            "_statusBonus": status_bonus,
        }
        return "ok", rec

    results = []
    dropped_low_liq = 0
    dropped_stale_t0 = 0
    dropped_short_hist = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        for tag, rec in ex.map(process_cand_pass1, candidates):
            if tag == "ok" and rec is not None:
                results.append(rec)
            elif tag == "liq":
                dropped_low_liq += 1
            elif tag == "stale":
                dropped_stale_t0 += 1
            else:
                dropped_short_hist += 1

    # Pass 2: 유동성 10억 이상 유망 후보 온디맨드 T0 수급 매매동향 매칭 + 재무/공시 정밀 검증
    zone_prio = {"SWEET_SPOT": 0, "EARLY_BASE": 1, "OVERHEATED": 2, "BELOW_T0": 3}
    enrich_targets = [
        r for r in results
        if r["liqPass10Eok"] and r["entryZone"] != "BELOW_T0" and not r["riskBlocked"]
    ]
    enrich_targets.sort(key=lambda r: (
        zone_prio.get(r["entryZone"], 9),
        0 if r["volConfirmed"] else 1,
        -r["actionScore"],
    ))
    enrich_targets = enrich_targets[:MAX_ONDEMAND_DEEP_ENRICH]

    industry_map = fetch_industry_name_map()

    def enrich_pass2(rec):
        code = rec["code"]
        rows = rec["_rows"]
        t0_idx = rec["_t0Idx"]
        start_idx = max(0, t0_idx - 25)
        start_dot = rows[start_idx]["d"]
        pages_needed = max(2, min(4, math.ceil((len(rows) - start_idx) / 55)))
        trend_map = fetch_stock_trend_window(code, start_dot, now_kst, max_pages=pages_needed)

        existing_flow = rec.get("flow")
        need_safety = not (existing_flow and existing_flow.get("flowTier") == "DEEP_VERIFIED")
        safety_info = check_safety_ondemand(code, now_kst) if need_safety else None

        latest_rec = latest_flow_map.get(code)
        upgraded_flow, t0_flow_feats = build_ondemand_deep_flow(
            existing_flow, trend_map, rows, t0_idx, safety_info, latest_rec
        )

        # 업종 대장주 키맞추기 갭 & PER/PBR/ROE/외인소진율 보강
        stock_ret20 = None
        if len(rows) >= 21 and rows[-21]["c"] > 0:
            stock_ret20 = round((rows[-1]["c"] - rows[-21]["c"]) / rows[-21]["c"] * 100.0, 2)
        elif latest_rec and latest_rec.get("ret1m") is not None:
            stock_ret20 = latest_rec["ret1m"]
        fin_ratios = (safety_info or {}).get("finRatios") or {}
        rec["fundamentals"] = fetch_valuation_and_sector(
            code, industry_map, latest_flow_map, stock_ret20, fin_ratios=fin_ratios
        )

        flow_trend_sim = None
        flow_details = []
        if t0_flow_feats and flow_center:
            flow_trend_sim, flow_details = weighted_similarity(
                t0_flow_feats, flow_center, flow_scale, FLOW_T0_FEATURES, auc_map=auc_map
            )

        rec["flow"] = upgraded_flow
        rec["t0FlowFeatures"] = t0_flow_feats
        rec["flowTrendSimScore"] = flow_trend_sim

        if flow_trend_sim is not None:
            blended_sim = round(rec["priceVolSimScore"] * 0.55 + flow_trend_sim * 0.45, 1)
            rec["similarityScore"] = blended_sim
            combined_details = sorted(rec["_priceDetails"] + flow_details, key=lambda x: -x["sim"])
            rec["topMatches"] = combined_details[:3]

        flow_score = calc_flow_score(upgraded_flow)
        risk_blocked = is_risk_blocked(upgraded_flow, event_pinned=rec["eventPinned"])
        tier, double_pass = classify_tier(
            rec["liqPass10Eok"],
            rec["entryZone"],
            rec["volConfirmed"],
            rec["volSpikeFade"],
            rec["volReboundRatio"],
            rec["volRecent5Ratio"],
            rec["ma20ReclaimPct"],
            rec["ret5dPct"],
            upgraded_flow,
            risk_blocked,
        )
        flow_eff = flow_score if flow_score is not None else 35.0
        rec["flowScore"] = flow_score
        rec["riskBlocked"] = risk_blocked
        rec["tier"] = tier
        rec["doublePass"] = double_pass
        rec["actionScore"] = round(
            max(0.0, min(100.0, rec["similarityScore"] * 0.25 + rec["reboundScore"] * 0.35 + flow_eff * 0.40 + rec["_statusBonus"] + rec.get("watchdogBonus", 0.0))),
            1,
        )
        return code

    if enrich_targets:
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(enrich_pass2, enrich_targets))

    sessions = sorted({bar["d"].replace(".", "-") for r in results for bar in r["_rows"][-90:]})[-90:]
    for r in results:
        r["priceDate"] = r["_rows"][-1]["d"].replace(".", "-")
        r.pop("_rows", None)
        r.pop("_t0Idx", None)
        r.pop("_priceDetails", None)
        r.pop("_statusBonus", None)

    results.sort(key=lambda x: (TIER_RANK.get(x["tier"], 9), -x["actionScore"], -x["similarityScore"]))

    tier_counts = {}
    for r in results:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1

    deep_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "DEEP_VERIFIED")
    summary_joined = sum(1 for r in results if (r.get("flow") or {}).get("flowTier") == "SUMMARY_5D")
    flow_sim_matched = sum(1 for r in results if r.get("flowTrendSimScore") is not None)

    payload = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "sessions": sessions,
        "chartWindowDays": SPARK_LEN,
        "lookback52wDays": LOOKBACK_52W,
        "maxDaysFromT0": MAX_DAYS_FROM_T0,
        "maxBaseDaysFromT0": MAX_BASE_DAYS_FROM_T0,
        "featureEvalPoint": "T0_PRICE_VOL_AND_INVESTOR_FLOW",
        "scoreWeights": {"similarity": 0.25, "rebound": 0.35, "flow": 0.40},
        "similarityBlend": {"priceVol": 0.55, "t0InvestorFlow": 0.45},
        "successCount": len(success_profiles),
        "successFlowProfileCount": len(success_flow_profiles),
        "candidateCount": len(results),
        "flowPoolSize": len(deep_flow_map),
        "onDemandEnrichedCount": len(enrich_targets),
        "flowTrendSimMatchedCount": flow_sim_matched,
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
        "targetFlowProfile": {
            key: {"label": label, "median": round(flow_center[key], 3), "iqr": round(flow_scale[key], 3)}
            for key, label, _ in FLOW_T0_FEATURES
            if key in flow_center
        },
        "items": results,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[T0 SIMILARITY] saved {OUT_JSON} | success={len(success_profiles)}(flowProf={len(success_flow_profiles)}) | "
        f"matched={len(results)} | ondemand={len(enrich_targets)}(flowSim={flow_sim_matched}) | "
        f"flow_joined={payload['flowJoinedCount']}(deep={deep_joined}, 5d={summary_joined}) | "
        f"double_pass={payload['doublePassCount']} | spike_fade={payload['volSpikeFadeCount']} | "
        f"tiers={tier_counts} | dropped_liq={dropped_low_liq} | dropped_stale={dropped_stale_t0}"
    )


if __name__ == "__main__":
    main()
