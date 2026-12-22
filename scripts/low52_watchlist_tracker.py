import gzip
import html as html_lib
import json
import math
import os
import random
import re
import threading
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOW52_SIG_PATH = "data/low52_signals.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
BLUEPRINT_REPORT_PATH = "data/blueprint_52w_report.json"

OUT_STATE_GZ = "data/low52_watchlist_raw.json.gz"
OUT_PUBLIC_JSON = "data/low52_watchlist.json"

KST = timezone(timedelta(hours=9))
CONNECT_TIMEOUT_SEC = 5
READ_TIMEOUT_SEC = 10
WORKERS = 4
TREND_PAGE_DELAY_SEC = 0.03
THROTTLE_COOLDOWN_SEC = 1.8
MAX_THROTTLE_SLEEP_SEC = 4.0

LOOKBACK_52W = 250
PRE_BUF = 65
PRE_WINDOWS = (5, 10, 20, 40, 60)
POST_WINDOWS = (3, 5, 10, 20, 30)
DELTA_WINDOWS = (5, 10, 20)

MIN_RECENT_VAL_20D_KRW = 500_000_000
MIN_REAL_BUY_KRW = 20_000_000
MIN_REAL_BUY_VOL_RATIO = 0.01
MIN_FLOW_COVERAGE_RATIO = 0.70

MAX_FRESH_LOW_AGE_DAYS = 30   # 최근 30거래일 이내 저점 형성 종목 편입
MAX_NEW_PER_DAY = 40
MAX_ACTIVE_WATCHLIST = 150
MAX_ARCHIVE_ITEMS = 80
MAX_TREND_PAGES = 10
HTML_FALLBACK_MAX_PAGES = 10

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
NAVER_LINK_RE = re.compile(r'href="/item/main\.(?:naver|nhn)\?code=(\d{6})"[^>]*>([^<]+)</a>', re.IGNORECASE)
DATE_DOT_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")
HORIZON_RE = re.compile(r"^(?:post|delta)(\d+)_")
TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")

ETF_PREFIX_RE = re.compile(
    r"^(KODEX|TIGER|RISE|ACE|SOL|HANARO|KOSEF|ARIRANG|PLUS|TIMEFOLIO|KIWOOM|BNK|FOCUS|HERO|WOORI|KBSTAR|WON|1Q|KoAct|VITA|TREX|SMART|TRUSTON|KINDEX|UNICORN|MIGHTY|ITF|마이티|마이다스|에셋플러스|파워|히어로즈)\b|\b(ETF|ETN)\b",
    re.IGNORECASE,
)
PREF_CODE_RE = re.compile(r"^\d{5}[5-9KLMN]$", re.IGNORECASE)
PREF_NAME_RE = re.compile(r"(\d?우B?|\d?우\(전환\))$")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}

_THREAD_LOCAL = threading.local()
_SESSIONS_LOCK = threading.Lock()
_SESSIONS = []
_THROTTLE_LOCK = threading.Lock()
_THROTTLE_UNTIL = 0.0
_THROTTLED_COUNT = 0


def get_session():
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is not None:
        return sess
    retry = Retry(
        total=2,
        connect=2,
        read=1,
        status=2,
        backoff_factor=0.4,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=retry)
    sess = requests.Session()
    sess.headers.update(HEADERS)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    with _SESSIONS_LOCK:
        _SESSIONS.append(sess)
    _THREAD_LOCAL.session = sess
    return sess


def close_all_sessions():
    with _SESSIONS_LOCK:
        sessions = list(_SESSIONS)
        _SESSIONS.clear()
    for sess in sessions:
        try:
            sess.close()
        except Exception:
            pass


def trigger_throttle():
    global _THROTTLE_UNTIL, _THROTTLED_COUNT
    with _THROTTLE_LOCK:
        _THROTTLED_COUNT += 1
        target = time.monotonic() + THROTTLE_COOLDOWN_SEC
        if target > _THROTTLE_UNTIL:
            _THROTTLE_UNTIL = target


def respect_throttle():
    with _THROTTLE_LOCK:
        wait = _THROTTLE_UNTIL - time.monotonic()
    if wait > 0:
        time.sleep(min(wait, MAX_THROTTLE_SLEEP_SEC))


def get_throttled_count():
    with _THROTTLE_LOCK:
        return _THROTTLED_COUNT


def to_num(val, default=None):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def parse_int(val):
    if isinstance(val, (int, float)) and math.isfinite(val):
        return int(round(val))
    cleaned = re.sub(r"[^\d.\-]", "", str(val or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return 0
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return 0


def parse_float_or_none(val):
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    cleaned = re.sub(r"[^\d.\-]", "", str(val or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return None
    try:
        n = float(cleaned)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def decode_html(raw_bytes, default_enc="cp949"):
    head = raw_bytes[:1024].decode("ascii", errors="ignore").lower()
    enc = "utf-8" if "charset=utf-8" in head or 'charset="utf-8"' in head else default_enc
    return raw_bytes.decode(enc, errors="replace")


def normalize_date_dot(raw):
    m = DATE_ANY_RE.search(str(raw or ""))
    return f"{m.group(1)}.{m.group(2)}.{m.group(3)}" if m else ""


def strip_html(raw):
    return " ".join(html_lib.unescape(TAG_RE.sub(" ", raw or "")).split())


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def fetch_bytes(url, referer="https://m.stock.naver.com/"):
    respect_throttle()
    sess = get_session()
    try:
        with sess.get(url, headers={"Referer": referer}, timeout=(CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC)) as resp:
            if resp.status_code in (403, 429) or resp.status_code >= 500:
                trigger_throttle()
                return b"", f"http_{resp.status_code}"
            if resp.status_code != 200:
                return b"", f"http_{resp.status_code}"
            return resp.content, ""
    except (requests.RequestException, OSError) as e:
        return b"", str(e)


def fetch_json_api(url, referer="https://m.stock.naver.com/"):
    raw, err = fetch_bytes(url, referer=referer)
    if not raw:
        return None, err
    try:
        return json.loads(raw.decode("utf-8", errors="replace")), ""
    except json.JSONDecodeError as e:
        return None, f"json_err:{e}"


def is_excluded_stock(code, name, raw=None):
    raw = raw or {}
    if not code or not re.match(r"^\d{6}$", code):
        return True
    if raw.get("isSpac") or raw.get("isPreferred") or raw.get("isReit") or raw.get("isEtf"):
        return True
    if raw.get("isHalt") or raw.get("isHalted") or raw.get("halted") or raw.get("isTradingHalt") or raw.get("isSuspended"):
        return True
    if any(k in name for k in ("스팩", "SPAC", "기업인수", "리츠", "REIT", "거래정지", "매매정지")):
        return True
    if ETF_PREFIX_RE.search(name):
        return True
    if PREF_CODE_RE.match(code) or PREF_NAME_RE.search(name):
        return True
    return False


def normalize_market(mkt_raw):
    s = str(mkt_raw or "").upper()
    if "KOSDAQ" in s or "닥" in s:
        return "KOSDAQ"
    return "KOSPI"


def fetch_fchart_ohlcv(symbol, count=260):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    raw, err = fetch_bytes(url, referer="https://finance.naver.com/")
    if not raw:
        return [], err
    rows = []
    for m in FCHART_ROW_RE.finditer(raw.decode("utf-8", errors="replace")):
        d8, o_s, h_s, l_s, c_s, v_s = m.groups()
        c_v = parse_float_or_none(c_s)
        if c_v is None or c_v <= 0:
            continue
        rows.append({
            "date": f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}",
            "open": round(parse_float_or_none(o_s) or c_v, 2),
            "high": round(parse_float_or_none(h_s) or c_v, 2),
            "low": round(parse_float_or_none(l_s) or c_v, 2),
            "close": round(c_v, 2),
            "volume": max(0, parse_int(v_s)),
        })
    rows.sort(key=lambda x: x["date"])
    return rows, ""


def scrape_sise_low():
    url = "https://finance.naver.com/sise/sise_low.naver"
    raw, _ = fetch_bytes(url, referer="https://finance.naver.com/sise/")
    if not raw:
        return []
    html_txt = decode_html(raw, default_enc="cp949")
    found = []
    seen = set()
    for code, raw_name in NAVER_LINK_RE.findall(html_txt):
        name = strip_html(raw_name)
        if code in seen or not name or is_excluded_stock(code, name):
            continue
        seen.add(code)
        found.append({"code": code, "name": name, "market": "", "source": "sise_low"})
    return found


def load_market_map():
    mkt_map = {}
    for path in LATEST_FLOW_PATHS:
        data = load_json(path, None)
        if not data:
            continue
        rows = data if isinstance(data, list) else (data.get("stocks") or data.get("items") or data.get("data") or [])
        if isinstance(rows, list) and rows:
            for r in rows:
                if isinstance(r, dict):
                    c = str(r.get("code") or r.get("itemCode") or r.get("ticker") or "").strip().zfill(6)
                    if c:
                        mkt_map[c] = r.get("market") or r.get("marketName") or r.get("marketCode") or ""
            break
    return mkt_map


def load_low52_seeds(mkt_map, existing_codes):
    seeds = {}

    def add_seed(raw, src_tag, sort_key):
        code = str(raw.get("code") or raw.get("itemCode") or "").strip().zfill(6)
        name = str(raw.get("name") or raw.get("stockName") or "").strip()
        if not name or code in existing_codes or is_excluded_stock(code, name, raw):
            return
        mkt_raw = raw.get("market") or raw.get("marketName") or raw.get("marketCode") or mkt_map.get(code, "")
        if code not in seeds:
            seeds[code] = {
                "code": code,
                "name": name,
                "market": normalize_market(mkt_raw),
                "source": src_tag,
                "_sort": sort_key,
            }

    sig = load_json(LOW52_SIG_PATH, {})
    for key in ("candidates", "items"):
        for r in (sig.get(key) or []):
            if not isinstance(r, dict):
                continue
            ew = r.get("eventWindow") if isinstance(r.get("eventWindow"), dict) else {}
            days_since = int(to_num(ew.get("daysSinceLow"), 999) or 999)
            avg_val_eok = float(to_num(r.get("avgVal20dEok"), 0.0) or 0.0)
            pct_low = float(to_num(r.get("pctFromLow"), 99.0) or 99.0)
            is_fresh = 0 if days_since <= MAX_FRESH_LOW_AGE_DAYS else 1
            is_liq = 0 if (avg_val_eok == 0.0 or avg_val_eok >= 5.0) else 1
            add_seed(r, "low52_sig", (is_fresh, is_liq, days_since, pct_low, -avg_val_eok))

    for r in scrape_sise_low():
        add_seed(r, "sise_low", (0, 0, 0, 0.0, 0.0))

    ordered = sorted(seeds.values(), key=lambda x: x["_sort"])
    for x in ordered:
        x.pop("_sort", None)
    return ordered


def parse_rule_horizon(feature_name):
    m = HORIZON_RE.match(str(feature_name or ""))
    return int(m.group(1)) if m else 0


def load_blueprint_config():
    bp = load_json(BLUEPRINT_REPORT_PATH, None)
    if not bp or not isinstance(bp, dict):
        return {
            "loaded": False,
            "updatedAt": None,
            "preWindowK": 20,
            "postWatchH": 20,
            "ttlDays": 25,
            "minSignalDay": 1,
            "adoptRules": [],
            "subRules": [],
            "priceRules": [],
        }

    rec = bp.get("recommendedStep2Config") or {}
    raw_k = int(to_num(rec.get("optimalPreWindowK"), 20) or 20)
    raw_h = int(to_num(rec.get("optimalPostWatchH"), 20) if rec.get("optimalPostWatchH") is not None else 20)
    pre_k = max(5, min(PRE_BUF, raw_k))
    ttl_days = max(25, min(40, raw_h)) if raw_h > 0 else 25
    min_sig_day = 1

    flow_sigs = [r for r in (bp.get("topFlowVolSignals") or []) if isinstance(r, dict) and r.get("threshold") is not None]
    adopt_rules = [r for r in flow_sigs if r.get("verdict") == "ADOPT"][:5]
    sub_rules = [r for r in flow_sigs if r.get("verdict") == "SUB"][:5]
    price_rules = [
        r for r in (bp.get("topPriceConfirmSignals") or [])
        if isinstance(r, dict) and r.get("verdict") in ("ADOPT", "SUB") and r.get("threshold") is not None
    ][:5]

    return {
        "loaded": True,
        "updatedAt": bp.get("updatedAt"),
        "preWindowK": pre_k,
        "postWatchH": raw_h,
        "ttlDays": ttl_days,
        "minSignalDay": min_sig_day,
        "adoptRules": adopt_rules,
        "subRules": sub_rules,
        "priceRules": price_rules,
    }


def fetch_flows_mobile_window(code, stop_dot, end_dot):
    by_date = {}
    seen_dates = set()
    bizdate = end_dot.replace(".", "")
    stop_d8 = stop_dot.replace(".", "")
    end_d8 = end_dot.replace(".", "")
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"
    last_err = ""

    for attempt in range(MAX_TREND_PAGES):
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60&bizdate={bizdate}"
        data, err = fetch_json_api(url, referer=ref)
        if data is None and attempt == 0:
            data, err = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60", referer=ref)
        if err:
            last_err = err
        if data is None:
            break

        items = data if isinstance(data, list) else (data.get("dealTrendInfos") or data.get("result") or data.get("items") or [])
        if not isinstance(items, list) or not items:
            break

        added_any = False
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
            if d_dot in seen_dates:
                continue
            seen_dates.add(d_dot)
            added_any = True

            close_p = parse_int(row.get("closePrice"))
            vol = parse_int(row.get("accumulatedTradingVolume"))
            inst_qty = parse_int(row.get("organPureBuyQuant"))
            frgn_qty = parse_int(row.get("foreignerPureBuyQuant"))
            if close_p <= 0:
                continue
            if stop_d8 <= d8 <= end_d8:
                by_date[d_dot] = {
                    "fq": frgn_qty,
                    "iq": inst_qty,
                    "fv": frgn_qty * close_p,
                    "iv": inst_qty * close_p,
                    "tv": close_p * max(0, vol),
                }

        if not added_any or not oldest_d8 or oldest_d8 <= stop_d8:
            break
        try:
            bizdate = (datetime.strptime(oldest_d8, "%Y%m%d").date() - timedelta(days=1)).strftime("%Y%m%d")
        except ValueError:
            break
        time.sleep(TREND_PAGE_DELAY_SEC + random.uniform(0.0, 0.03))

    return by_date, last_err


def fetch_flows_html_fallback(code, stop_dot, end_dot):
    by_date = {}
    seen_dates = set()
    stop_d8 = stop_dot.replace(".", "")
    end_d8 = end_dot.replace(".", "")
    last_err = ""

    for page in range(1, HTML_FALLBACK_MAX_PAGES + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        raw, err = fetch_bytes(url, referer=f"https://finance.naver.com/item/frgn.naver?code={code}")
        if err:
            last_err = err
        if not raw:
            break
        html_txt = decode_html(raw, default_enc="cp949")

        added_any = False
        oldest_d8 = None
        for tr_inner in TR_RE.findall(html_txt):
            tds = [strip_html(c) for c in TD_RE.findall(tr_inner)]
            if len(tds) < 7 or not DATE_DOT_RE.match(tds[0]):
                continue
            d_dot = tds[0]
            d8 = d_dot.replace(".", "")
            if oldest_d8 is None or d8 < oldest_d8:
                oldest_d8 = d8
            if d_dot in seen_dates:
                continue
            seen_dates.add(d_dot)
            added_any = True

            close_p = parse_int(tds[1])
            vol = parse_int(tds[4])
            inst_qty = parse_int(tds[5])
            frgn_qty = parse_int(tds[6])
            if close_p <= 0:
                continue
            if stop_d8 <= d8 <= end_d8:
                by_date[d_dot] = {
                    "fq": frgn_qty,
                    "iq": inst_qty,
                    "fv": frgn_qty * close_p,
                    "iv": inst_qty * close_p,
                    "tv": close_p * max(0, vol),
                }

        if not added_any or (oldest_d8 and oldest_d8 <= stop_d8):
            break
        time.sleep(TREND_PAGE_DELAY_SEC + random.uniform(0.0, 0.03))

    return by_date, last_err


def is_real_buy(qty, val, vol):
    if qty is None or val is None or vol is None or qty <= 0 or vol <= 0:
        return False
    return (val >= MIN_REAL_BUY_KRW) or ((qty / vol) >= MIN_REAL_BUY_VOL_RATIO)


def summarize_flow_slice(rows):
    valid = [r for r in rows if r.get("fq") is not None and r.get("iq") is not None and (r.get("tv") or 0) > 0]
    if not valid:
        return None
    n = len(valid)
    f_days = sum(1 for r in valid if is_real_buy(r["fq"], r["fv"], r["v"]))
    i_days = sum(1 for r in valid if is_real_buy(r["iq"], r["iv"], r["v"]))
    dual_pos = sum(1 for r in valid if (r["fv"] + r["iv"]) > 0)
    sum_f = sum(r["fv"] for r in valid)
    sum_i = sum(r["iv"] for r in valid)
    sum_tv = sum(r["tv"] for r in valid)
    return {
        "f_rate": (f_days / n) * 100.0,
        "i_rate": (i_days / n) * 100.0,
        "dual_pos_rate": (dual_pos / n) * 100.0,
        "f_int": (sum_f / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "i_int": (sum_i / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "dual_int": ((sum_f + sum_i) / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "cov": n / max(1, len(rows)),
    }


def lookup_idx_ret(idx_dates, idx_map, d_start, d_end):
    def closest_close(target_d):
        if target_d in idx_map:
            return idx_map[target_d]
        pos = bisect_right(idx_dates, target_d) - 1
        return idx_map[idx_dates[pos]] if pos >= 0 else None

    c0 = closest_close(d_start)
    c1 = closest_close(d_end)
    if c0 and c1 and c0 > 0:
        return ((c1 - c0) / c0) * 100.0
    return None


def extract_live_features(rows, t0_idx, market, idx_pack):
    idx_dates, idx_map = idx_pack.get(market) or idx_pack["KOSPI"]
    feat = {}
    elapsed = (len(rows) - 1) - t0_idx

    pre60_val = mean([r["tvAdj"] for r in rows[t0_idx - 60:t0_idx]]) or 1.0 if t0_idx >= 60 else None
    pre20_val = mean([r["tvAdj"] for r in rows[t0_idx - 20:t0_idx]]) or 1.0 if t0_idx >= 20 else None
    t0_row = rows[t0_idx]

    for k in PRE_WINDOWS:
        if t0_idx < k:
            continue
        sl = rows[t0_idx - k:t0_idx]
        c0, c1 = sl[0]["c"], sl[-1]["c"]
        ret_p = ((c1 - c0) / c0) * 100.0 if c0 > 0 else 0.0
        idx_ret = lookup_idx_ret(idx_dates, idx_map, sl[0]["d"], sl[-1]["d"])
        feat[f"pre{k}_ret_pct"] = round(ret_p, 3)
        feat[f"pre{k}_rs_pct"] = round(ret_p - idx_ret, 3) if idx_ret is not None else None
        feat[f"pre{k}_avg_range_pct"] = round(mean([(r["h"] - r["l"]) / max(r["c"], 1e-6) * 100.0 for r in sl]), 3)
        if k < 60 and pre60_val is not None:
            feat[f"pre{k}_vol_ratio_vs60"] = round(mean([r["tvAdj"] for r in sl]) / pre60_val, 3)
        fl = summarize_flow_slice(sl)
        if fl and fl["cov"] >= 0.65:
            feat[f"pre{k}_f_rate"] = round(fl["f_rate"], 2)
            feat[f"pre{k}_i_rate"] = round(fl["i_rate"], 2)
            feat[f"pre{k}_dual_pos_rate"] = round(fl["dual_pos_rate"], 2)
            feat[f"pre{k}_f_int"] = round(fl["f_int"], 3)
            feat[f"pre{k}_i_int"] = round(fl["i_int"], 3)
            feat[f"pre{k}_dual_int"] = round(fl["dual_int"], 3)

    if pre20_val is not None:
        feat["t0_vol_ratio_vs20"] = round(t0_row["tvAdj"] / pre20_val, 3)
    rng_t0 = t0_row["h"] - t0_row["l"]
    feat["t0_lower_wick_pct"] = round(((min(t0_row["o"], t0_row["c"]) - t0_row["l"]) / rng_t0) * 100.0, 2) if rng_t0 > 0 else 0.0
    if t0_row.get("fv") is not None and t0_row.get("iv") is not None and (t0_row.get("tv") or 0) > 0:
        feat["t0_dual_int"] = round(((t0_row["fv"] + t0_row["iv"]) / t0_row["tv"]) * 100.0, 3)

    t0_close = t0_row["c"]
    t0_low = t0_row["l"]
    for h in POST_WINDOWS:
        if elapsed < h:
            continue
        sl = rows[t0_idx + 1:t0_idx + 1 + h]
        end_idx = t0_idx + h
        ret_h = ((sl[-1]["c"] - t0_close) / t0_close) * 100.0 if t0_close > 0 else 0.0
        idx_ret = lookup_idx_ret(idx_dates, idx_map, t0_row["d"], sl[-1]["d"])
        min_low = min(r["l"] for r in sl)
        ma20_sl = rows[max(0, end_idx - 19):end_idx + 1]
        ma20 = mean([r["c"] for r in ma20_sl])

        feat[f"post{h}_ret_pct"] = round(ret_h, 3)
        feat[f"post{h}_rs_pct"] = round(ret_h - idx_ret, 3) if idx_ret is not None else None
        feat[f"post{h}_min_low_break_pct"] = round(((min_low - t0_low) / max(t0_low, 1e-6)) * 100.0, 3)
        if pre20_val is not None:
            feat[f"post{h}_vol_ratio_vs_pre20"] = round(mean([r["tvAdj"] for r in sl]) / pre20_val, 3)
        feat[f"post{h}_reclaim_ma20_pct"] = round(((sl[-1]["c"] - ma20) / max(ma20, 1e-6)) * 100.0, 3)

        fl = summarize_flow_slice(sl)
        if fl and fl["cov"] >= 0.65:
            feat[f"post{h}_f_rate"] = round(fl["f_rate"], 2)
            feat[f"post{h}_i_rate"] = round(fl["i_rate"], 2)
            feat[f"post{h}_dual_pos_rate"] = round(fl["dual_pos_rate"], 2)
            feat[f"post{h}_f_int"] = round(fl["f_int"], 3)
            feat[f"post{h}_i_int"] = round(fl["i_int"], 3)
            feat[f"post{h}_dual_int"] = round(fl["dual_int"], 3)

    for h in DELTA_WINDOWS:
        if elapsed < h or t0_idx < h:
            continue
        for suf in ("dual_int", "f_int", "i_int", "f_rate", "i_rate"):
            pv = feat.get(f"pre{h}_{suf}")
            qv = feat.get(f"post{h}_{suf}")
            if pv is not None and qv is not None:
                feat[f"delta{h}_{suf}"] = round(qv - pv, 3)

    return feat


def eval_rule_group(rules, feat, elapsed):
    matched = 0
    ready = 0
    details = []
    for r in rules:
        fname = r["feature"]
        thr = float(r["threshold"])
        direction = r.get("direction", "higher")
        req_h = parse_rule_horizon(fname)
        val = feat.get(fname)
        if elapsed < req_h or val is None:
            details.append({
                "feature": fname,
                "status": "pending" if elapsed < req_h else "na",
                "val": val,
                "threshold": thr,
                "direction": direction,
            })
            continue
        ready += 1
        ok = (val >= thr) if direction == "higher" else (val <= thr)
        if ok:
            matched += 1
        details.append({
            "feature": fname,
            "status": "pass" if ok else "fail",
            "val": val,
            "threshold": thr,
            "direction": direction,
        })
    return matched, ready, details


def evaluate_blueprint_rules(feat, elapsed, bp_cfg, last_close, t0_close):
    if not bp_cfg["loaded"]:
        return {
            "status": "WATCHING_NO_BP",
            "signalGrade": None,
            "matchedAdopt": 0, "readyAdopt": 0, "totalAdopt": 0,
            "matchedSub": 0, "readySub": 0, "totalSub": 0,
            "matchedPrice": 0, "readyPrice": 0,
            "ruleDetails": [],
        }

    m_ad, r_ad, d_ad = eval_rule_group(bp_cfg["adoptRules"], feat, elapsed)
    m_sb, r_sb, d_sb = eval_rule_group(bp_cfg["subRules"], feat, elapsed)
    m_pr, r_pr, d_pr = eval_rule_group(bp_cfg["priceRules"], feat, elapsed)

    status = "WATCHING"
    grade = None
    if elapsed >= bp_cfg["minSignalDay"] and last_close >= t0_close:
        if bp_cfg["adoptRules"]:
            need_n = min(2, len(bp_cfg["adoptRules"]))
            if r_ad >= need_n and m_ad >= need_n and (m_ad / r_ad) >= 0.66:
                status = "SIGNAL"
                grade = "ADOPT_RULE"
        elif len(bp_cfg["subRules"]) >= 2:
            if r_sb >= 2 and m_sb >= 2 and (m_sb / r_sb) >= 0.60 and last_close > t0_close:
                status = "SIGNAL"
                grade = "SUB_ONLY"

    return {
        "status": status,
        "signalGrade": grade,
        "matchedAdopt": m_ad, "readyAdopt": r_ad, "totalAdopt": len(bp_cfg["adoptRules"]),
        "matchedSub": m_sb, "readySub": r_sb, "totalSub": len(bp_cfg["subRules"]),
        "matchedPrice": m_pr, "readyPrice": r_pr,
        "ruleDetails": d_ad + d_sb[:3] + d_pr[:2],
    }


def load_state_gz():
    if not os.path.exists(OUT_STATE_GZ):
        return {"active": {}, "archive": []}
    try:
        with gzip.open(OUT_STATE_GZ, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"active": {}, "archive": []}
        return {
            "active": data.get("active") if isinstance(data.get("active"), dict) else {},
            "archive": data.get("archive") if isinstance(data.get("archive"), list) else [],
        }
    except (OSError, EOFError, json.JSONDecodeError):
        return {"active": {}, "archive": []}


def process_stock_worker(args):
    mode, entry, prior_flows, bp_cfg, idx_pack, trading_date = args
    code = entry["code"]
    time.sleep(random.uniform(0.01, 0.04))

    fetch_count = 160 if mode == "existing" else 330
    chron, _ = fetch_fchart_ohlcv(code, count=fetch_count)
    if not chron:
        return ("skip_temp", code, "fchart_empty", None, None)

    zero_vol_5 = sum(1 for r in chron[-5:] if r["volume"] <= 0)
    if zero_vol_5 >= 3 or (mode == "new" and chron[-1]["volume"] <= 0):
        return ("drop", code, "DROPPED_HALT", None, None)

    recent20 = chron[-20:]
    avg_val_20d = sum(r["close"] * r["volume"] for r in recent20) / len(recent20)

    reset_today = False
    reset_count = int(entry.get("resetCount", 0))
    valid_prior = dict(prior_flows) if isinstance(prior_flows, dict) else {}

    if mode == "existing":
        prev_t0_date = entry["t0Date"]
        prev_t0_close = float(entry["t0Close"])
        t0_idx = next((i for i, r in enumerate(chron) if r["date"] == prev_t0_date), None)
        if t0_idx is None:
            chron, _ = fetch_fchart_ohlcv(code, count=260)
            t0_idx = next((i for i, r in enumerate(chron) if r["date"] == prev_t0_date), None)
            if t0_idx is None:
                return ("drop", code, "DROPPED_DATE_MISS", None, None)

        # 수정주가 분할·권리락 감지 시 캐시 무효화
        if abs(chron[t0_idx]["close"] - prev_t0_close) / max(prev_t0_close, 1e-6) >= 0.005:
            valid_prior = {}

        # 저점 종가 이탈 시 새 T0로 리셋
        min_i = min(range(t0_idx, len(chron)), key=lambda i: chron[i]["close"])
        if chron[min_i]["close"] < chron[t0_idx]["close"] * 0.9999:
            t0_idx = min_i
            reset_today = True
            reset_count += 1
    else:
        if len(chron) < LOOKBACK_52W or avg_val_20d < MIN_RECENT_VAL_20D_KRW:
            return ("skip_new", code, "liq_or_short", None, None)
        w_start = len(chron) - LOOKBACK_52W
        t0_idx = min(range(w_start, len(chron)), key=lambda i: chron[i]["close"])
        days_since_low = (len(chron) - 1) - t0_idx
        if t0_idx < PRE_BUF or days_since_low > MAX_FRESH_LOW_AGE_DAYS:
            return ("skip_new", code, "not_fresh_low", None, None)

    elapsed = (len(chron) - 1) - t0_idx
    win_start = max(0, t0_idx - PRE_BUF)
    slice_rows = chron[win_start:]
    start_dot = slice_rows[0]["date"]
    end_dot = slice_rows[-1]["date"]

    # 증분 수집 또는 전체 백필
    if valid_prior and min(valid_prior.keys()) <= start_dot:
        stop_dot = max(valid_prior.keys())
        fetch_tag = "inc_api"
    else:
        stop_dot = start_dot
        fetch_tag = "full_api"

    new_flows, _ = fetch_flows_mobile_window(code, stop_dot, end_dot)
    merged_flows = {**valid_prior, **new_flows}
    cov = sum(1 for r in slice_rows if r["date"] in merged_flows) / len(slice_rows)

    if cov < MIN_FLOW_COVERAGE_RATIO:
        fb_flows, _ = fetch_flows_html_fallback(code, start_dot, end_dot)
        fb_merged = {**merged_flows, **fb_flows}
        fb_cov = sum(1 for r in slice_rows if r["date"] in fb_merged) / len(slice_rows)
        if fb_cov > cov:
            merged_flows = fb_merged
            cov = fb_cov
            fetch_tag = "pc_html"

    # 필요 구간만 캐시에 유지
    trimmed_flows = {d: v for d, v in merged_flows.items() if d >= start_dot}

    aligned = []
    for r in slice_rows:
        fl = trimmed_flows.get(r["date"])
        aligned.append({
            "d": r["date"],
            "o": r["open"],
            "h": r["high"],
            "l": r["low"],
            "c": r["close"],
            "v": r["volume"],
            "fq": fl["fq"] if fl else None,
            "iq": fl["iq"] if fl else None,
            "fv": fl["fv"] if fl else None,
            "iv": fl["iv"] if fl else None,
            "tv": fl["tv"] if fl else None,
            "tvAdj": round(r["close"] * r["volume"], 0),
        })

    t0_rel_idx = t0_idx - win_start
    t0_row = aligned[t0_rel_idx]
    last_row = aligned[-1]
    pct_from_t0 = ((last_row["c"] - t0_row["c"]) / max(t0_row["c"], 1e-6)) * 100.0

    feat = extract_live_features(aligned, t0_rel_idx, entry["market"], idx_pack)
    ev = evaluate_blueprint_rules(feat, elapsed, bp_cfg, last_row["c"], t0_row["c"])

    status = ev["status"]
    if reset_today and status != "SIGNAL":
        status = "RESET_NEW_LOW"

    first_sig_date = entry.get("firstSignalDate")
    if status == "SIGNAL" and not first_sig_date:
        first_sig_date = trading_date

    # 만료 판정
    if elapsed > bp_cfg["ttlDays"]:
        reason = "EXPIRED_AFTER_SIGNAL" if first_sig_date else "EXPIRED"
        arch = {
            "code": code,
            "name": entry["name"],
            "market": entry["market"],
            "t0Date": t0_row["d"],
            "t0Close": t0_row["c"],
            "exitDate": trading_date,
            "exitPrice": last_row["c"],
            "returnPct": round(pct_from_t0, 2),
            "elapsedTradingDays": elapsed,
            "firstSignalDate": first_sig_date,
            "resetCount": reset_count,
            "reason": reason,
        }
        return ("archive", code, fetch_tag, arch, None)

    recent_daily = []
    for r in aligned[-10:]:
        f_eok = round(r["fv"] / 1e8, 2) if r.get("fv") is not None else None
        i_eok = round(r["iv"] / 1e8, 2) if r.get("iv") is not None else None
        recent_daily.append({
            "date": r["d"],
            "close": r["c"],
            "foreignEok": f_eok,
            "instEok": i_eok,
        })

    pre_k = bp_cfg["preWindowK"]
    nearest_k = min(PRE_WINDOWS, key=lambda k: abs(k - pre_k))
    public_rec = {
        "code": code,
        "name": entry["name"],
        "market": entry["market"],
        "source": entry.get("source", "low52"),
        "registeredDate": entry.get("registeredDate", trading_date),
        "t0Date": t0_row["d"],
        "t0Close": t0_row["c"],
        "lastDate": last_row["d"],
        "lastPrice": last_row["c"],
        "pctFromT0": round(pct_from_t0, 2),
        "elapsedTradingDays": elapsed,
        "ttlDays": bp_cfg["ttlDays"],
        "avgVal20dEok": round(avg_val_20d / 1e8, 2),
        "flowCoverage": round(cov, 3),
        "resetCount": reset_count,
        "status": status,
        "signalGrade": ev["signalGrade"],
        "firstSignalDate": first_sig_date,
        "matchedAdopt": ev["matchedAdopt"],
        "readyAdopt": ev["readyAdopt"],
        "totalAdopt": ev["totalAdopt"],
        "matchedSub": ev["matchedSub"],
        "readySub": ev["readySub"],
        "totalSub": ev["totalSub"],
        "matchedPrice": ev["matchedPrice"],
        "readyPrice": ev["readyPrice"],
        "preSnapshot": {
            "windowDays": nearest_k,
            "dualInt": feat.get(f"pre{nearest_k}_dual_int"),
            "fRate": feat.get(f"pre{nearest_k}_f_rate"),
            "iRate": feat.get(f"pre{nearest_k}_i_rate"),
        },
        "ruleDetails": ev["ruleDetails"],
        "sparkline": [r["c"] for r in aligned[-20:]],
        "recentDailyFlows": recent_daily,
    }

    state_rec = {
        "meta": public_rec,
        "flows": trimmed_flows,
    }
    return ("active", code, fetch_tag, public_rec, state_rec)


def main():
    t_start = time.time()
    now_kst = datetime.now(KST)
    bp_cfg = load_blueprint_config()
    state = load_state_gz()
    active_raw = state["active"]
    archive = state["archive"]

    stats = {
        "inc_api": 0, "full_api": 0, "pc_html": 0,
        "new_added": 0, "reset_today": 0, "expired": 0, "dropped": 0,
        "skip_new": 0, "skip_temp": 0, "throttled": 0,
    }

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_ks = ex.submit(fetch_fchart_ohlcv, "KOSPI", 180)
            f_kq = ex.submit(fetch_fchart_ohlcv, "KOSDAQ", 180)
            kospi, _ = f_ks.result()
            kosdaq, _ = f_kq.result()

        if not kospi:
            print("[ERROR] Failed to fetch KOSPI index series.")
            return

        trading_date = kospi[-1]["date"].replace(".", "-")
        idx_pack = {
            "KOSPI": ([x["date"] for x in kospi], {x["date"]: x["close"] for x in kospi}),
            "KOSDAQ": ([x["date"] for x in kosdaq], {x["date"]: x["close"] for x in kosdaq}) if kosdaq else ([x["date"] for x in kospi], {x["date"]: x["close"] for x in kospi}),
        }

        mkt_map = load_market_map()
        existing_codes = set(active_raw.keys())
        new_seeds = load_low52_seeds(mkt_map, existing_codes)
        room = max(0, MAX_ACTIVE_WATCHLIST - len(active_raw))
        new_seeds = new_seeds[:min(MAX_NEW_PER_DAY * 3, room + 30)]  # 필터 탈락 여유 포함

        tasks = []
        for code, obj in active_raw.items():
            meta = obj.get("meta") or {}
            if not meta.get("t0Date") or not meta.get("t0Close"):
                continue
            tasks.append(("existing", meta, obj.get("flows") or {}, bp_cfg, idx_pack, trading_date))

        new_public = []
        new_state = {}
        new_archive = []

        # 1) 기존 관찰 풀 갱신
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for outcome, code, tag, pub, st_rec in ex.map(process_stock_worker, tasks):
                if tag in stats:
                    stats[tag] += 1
                if outcome == "active":
                    new_public.append(pub)
                    new_state[code] = st_rec
                    if pub["status"] == "RESET_NEW_LOW":
                        stats["reset_today"] += 1
                elif outcome == "archive":
                    new_archive.append(pub)
                    stats["expired"] += 1
                elif outcome == "drop":
                    stats["dropped"] += 1
                elif outcome == "skip_temp":
                    stats["skip_temp"] += 1
                    # 일시 오류 시 기존 상태 보존
                    new_state[code] = active_raw[code]
                    new_public.append(active_raw[code]["meta"])

        # 2) 신규 52주 저점 후보 편입
        add_cap = min(MAX_NEW_PER_DAY, max(0, MAX_ACTIVE_WATCHLIST - len(new_state)))
        added_now = 0
        new_tasks = [
            ("new", {**s, "registeredDate": trading_date, "resetCount": 0}, {}, bp_cfg, idx_pack, trading_date)
            for s in new_seeds
        ]
        if add_cap > 0 and new_tasks:
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                for outcome, code, tag, pub, st_rec in ex.map(process_stock_worker, new_tasks):
                    if outcome == "active" and added_now < add_cap and code not in new_state:
                        stats[tag] = stats.get(tag, 0) + 1
                        stats["new_added"] += 1
                        added_now += 1
                        new_public.append(pub)
                        new_state[code] = st_rec
                    else:
                        stats["skip_new"] += 1

        stats["throttled"] = get_throttled_count()

        # 아카이브 병합·중복 제거
        arch_map = {}
        for a in archive + new_archive:
            if isinstance(a, dict) and a.get("code") and a.get("t0Date"):
                arch_map[(a["code"], a["t0Date"])] = a
        merged_archive = sorted(
            arch_map.values(),
            key=lambda x: (str(x.get("exitDate") or ""), x["code"]),
            reverse=True,
        )[:MAX_ARCHIVE_ITEMS]

        signals = sorted(
            [p for p in new_public if p["status"] == "SIGNAL"],
            key=lambda x: (
                x["matchedAdopt"] / max(1, x["readyAdopt"]),
                x["matchedSub"] / max(1, x["readySub"]),
                x["avgVal20dEok"],
            ),
            reverse=True,
        )
        watching = sorted(
            [p for p in new_public if p["status"] != "SIGNAL"],
            key=lambda x: (
                x["matchedAdopt"],
                x["elapsedTradingDays"],
                x["avgVal20dEok"],
            ),
            reverse=True,
        )

        # 상태 캐시 저장 (gzip)
        os.makedirs(os.path.dirname(OUT_STATE_GZ), exist_ok=True)
        with gzip.open(OUT_STATE_GZ, "wt", encoding="utf-8") as f:
            json.dump({"updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"), "active": new_state, "archive": merged_archive}, f, ensure_ascii=False)

        # 대시보드용 요약 JSON 저장
        public_payload = {
            "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
            "tradingDate": trading_date,
            "blueprintLoaded": bp_cfg["loaded"],
            "blueprintUpdatedAt": bp_cfg["updatedAt"],
            "config": {
                "preWindowK": bp_cfg["preWindowK"],
                "postWatchH": bp_cfg["postWatchH"],
                "ttlDays": bp_cfg["ttlDays"],
                "minSignalDay": bp_cfg["minSignalDay"],
                "adoptedRuleCount": len(bp_cfg["adoptRules"]),
                "subRuleCount": len(bp_cfg["subRules"]),
                "priceRuleCount": len(bp_cfg["priceRules"]),
            },
            "activeRules": {
                "adopt": bp_cfg["adoptRules"],
                "sub": bp_cfg["subRules"],
                "price": bp_cfg["priceRules"],
            },
            "counts": {
                "activeTotal": len(new_public),
                "signals": len(signals),
                "watching": len(watching),
                "archiveTotal": len(merged_archive),
                "fetchStats": stats,
            },
            "signals": signals,
            "watchlist": watching,
            "recentArchive": merged_archive,
        }
        with open(OUT_PUBLIC_JSON, "w", encoding="utf-8") as f:
            json.dump(public_payload, f, ensure_ascii=False, indent=2)

        elapsed_s = round(time.time() - t_start, 1)
        gz_kb = round(os.path.getsize(OUT_STATE_GZ) / 1024.0, 1)
        pub_kb = round(os.path.getsize(OUT_PUBLIC_JSON) / 1024.0, 1)
        print(
            f"[LOW52 WATCHLIST] date={trading_date} | bp_loaded={bp_cfg['loaded']} | "
            f"active={len(new_public)} (signals={len(signals)}, new={stats['new_added']}, "
            f"reset={stats['reset_today']}, exp={stats['expired']}) | "
            f"{elapsed_s}s | gz={gz_kb}KB json={pub_kb}KB | fetch={stats}"
        )
    finally:
        close_all_sessions()


if __name__ == "__main__":
    main()
