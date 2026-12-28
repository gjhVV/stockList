import gzip
import hashlib
import html as html_lib
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_execution_core import EXECUTION_POLICY  # noqa: E402

LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_RAW_GZ = "data/raw_52w_daily.json.gz"

KST = timezone(timedelta(hours=9))
CONNECT_TIMEOUT_SEC = 5
READ_TIMEOUT_SEC = 10

FCHART_WORKERS = 6          # 정적 XML 수정주가 스크리닝 병렬 수
TREND_WORKERS = 4           # 네이버 수급 API 병렬 수 (호출 제한 고려)
FCHART_JITTER_RANGE = (0.01, 0.04)
TREND_PAGE_DELAY_SEC = 0.03 # 같은 종목의 연속 페이지 호출 간 최소 대기
THROTTLE_COOLDOWN_SEC = 1.8 # 429/403/5xx 감지 시 공통 쿨다운
MAX_THROTTLE_SLEEP_SEC = 4.0

FCHART_COUNT = 760          # ~3년 (52주 탐색 250일 + 시점 표본 구간 + 결과 65일)
LOOKBACK_52W = 250
PRE_BUF = 65                # T0 이전 최대 65거래일 저장
OUTCOME_HORIZON_DAYS = 60   # 진입(T0 다음 종가) 이후 60거래일
POST_BUF = 65               # T0+5 진입 청산 시뮬레이션의 60거래일까지 저장
TARGET_VERSION = "t0_pit_next_close_60d_v3"
ROUND_TRIP_COST_PCT = EXECUTION_POLICY["roundTripCostPct"]

MIN_T0_VAL_20D_KRW = 200_000_000            # T0 직전 20일 평균 거래대금 최소 2억 원
MAX_EVENTS = 500                            # 수급까지 수집할 사건 상한 (결과와 무관하게 선착순)
MIN_DATASET = 200                           # 미만이면 기존 스냅샷 보존
SCREEN_BATCH_SIZE = 60
MAX_TREND_PAGES = 14
HTML_FALLBACK_MAX_PAGES = 12
MIN_FLOW_COVERAGE_RATIO = 0.70

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
DATE_DOT_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")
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


def trigger_throttle(cooldown_sec=THROTTLE_COOLDOWN_SEC):
    global _THROTTLE_UNTIL, _THROTTLED_COUNT
    with _THROTTLE_LOCK:
        _THROTTLED_COUNT += 1
        target = time.monotonic() + cooldown_sec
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


def to_num(val, default=0.0):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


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
    if "charset=utf-8" in head or 'charset="utf-8"' in head or "charset='utf-8'" in head:
        enc = "utf-8"
    else:
        enc = default_enc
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


def load_cached_flows():
    """기존 raw_52w_daily.json.gz의 수급 구간 캐시 로드 (BP_FORCE_REFRESH=1이면 비활성)"""
    if os.environ.get("BP_FORCE_REFRESH", "").strip() == "1":
        return {}
    if not os.path.exists(OUT_RAW_GZ):
        return {}
    try:
        with gzip.open(OUT_RAW_GZ, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, EOFError, json.JSONDecodeError):
        return {}

    cache = {}
    for st in (raw.get("stocks") or []):
        code = str(st.get("code") or "").strip().zfill(6)
        t0_date = str(st.get("t0Date") or "").strip()
        t0_close = to_num(st.get("t0Close"), 0.0)
        cov = to_num(st.get("flowCoverage"), 0.0)
        rows = st.get("rows") or []
        if not code or not t0_date or t0_close <= 0 or cov < MIN_FLOW_COVERAGE_RATIO or not rows:
            continue
        by_date = {}
        for r in rows:
            d = r.get("d")
            if (
                d
                and r.get("fq") is not None
                and r.get("iq") is not None
                and r.get("fv") is not None
                and r.get("iv") is not None
                and r.get("tv") is not None
            ):
                by_date[d] = {
                    "fQty": r["fq"],
                    "iQty": r["iq"],
                    "fVal": r["fv"],
                    "iVal": r["iv"],
                    "tVal": r["tv"],
                }
        if by_date:
            cache[code] = (t0_date, t0_close, by_date)
    return cache


def fetch_text(url, referer="https://m.stock.naver.com/", encoding="utf-8", auto_html_charset=False):
    respect_throttle()
    sess = get_session()
    try:
        with sess.get(
            url,
            headers={"Referer": referer},
            timeout=(CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC),
        ) as resp:
            if resp.status_code in (403, 429) or resp.status_code >= 500:
                trigger_throttle()
                return "", f"http_{resp.status_code}"
            if resp.status_code != 200:
                return "", f"http_{resp.status_code}"
            raw = resp.content
        if auto_html_charset:
            return decode_html(raw, default_enc=encoding), ""
        return raw.decode(encoding, errors="replace"), ""
    except (requests.RequestException, OSError) as e:
        return "", str(e)


def fetch_json_api(url, referer="https://m.stock.naver.com/"):
    text, err = fetch_text(url, referer=referer, encoding="utf-8")
    if not text:
        return None, err
    try:
        return json.loads(text), ""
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


def fetch_fchart_ohlcv(symbol, count=FCHART_COUNT):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    xml_text, err = fetch_text(url, referer="https://finance.naver.com/", encoding="utf-8")
    if not xml_text:
        return [], err

    rows = []
    for m in FCHART_ROW_RE.finditer(xml_text):
        d8, o_s, h_s, l_s, c_s, v_s = m.groups()
        c_v = parse_float_or_none(c_s)
        if c_v is None or c_v <= 0:
            continue
        o_v = parse_float_or_none(o_s) or c_v
        h_v = parse_float_or_none(h_s) or c_v
        l_v = parse_float_or_none(l_s) or c_v
        v_i = parse_int(v_s)
        rows.append({
            "date": f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}",
            "open": round(o_v, 2),
            "high": round(h_v, 2),
            "low": round(l_v, 2),
            "close": round(c_v, 2),
            "volume": max(0, v_i),
        })
    rows.sort(key=lambda x: x["date"])
    return rows, ""


def load_latest_flow_list():
    for path in LATEST_FLOW_PATHS:
        data = load_json(path, None)
        if not data:
            continue
        rows = data if isinstance(data, list) else (data.get("stocks") or data.get("items") or data.get("data") or [])
        if isinstance(rows, list) and rows:
            return rows
    return []


def load_universe_seeds(flow_rows):
    """Every listed common stock. Current price, volume or 52-week highs must not decide who is sampled.
    # shortcut: delisted stocks are absent from Naver's list, upgrade when a delisting-inclusive source exists
    """
    seeds = {}
    for r in flow_rows:
        if not isinstance(r, dict):
            continue
        code = str(r.get("code") or r.get("itemCode") or r.get("ticker") or "").strip().zfill(6)
        name = str(r.get("name") or r.get("stockName") or "").strip()
        if name and not is_excluded_stock(code, name, r):
            seeds[code] = {
                "code": code,
                "name": name,
                "market": normalize_market(r.get("market") or r.get("marketName") or r.get("marketCode")),
                "source": "universe_pit",
            }
    return [seeds[c] for c in sorted(seeds)]


def find_pit_low(chron, code):
    """First new 52-week closing low on or after a start day fixed by the stock code.

    Whether a day is a new low uses only earlier closes, so later lows, rallies or crashes
    can neither move nor remove the event (the old rule kept only lows that were never broken).
    """
    first = LOOKBACK_52W - 1
    span = max(1, len(chron) - POST_BUF - first)
    start = first + int(hashlib.sha1(code.encode()).hexdigest(), 16) % span
    for i in range(start, len(chron)):
        if chron[i]["close"] < min(r["close"] for r in chron[i - first:i]):
            return i
    return None


def evaluate_ohlcv_event(seed, chron, idx_map):
    """Label the event by the after-cost, market-relative return of a next-close entry held 60 sessions."""
    n = len(chron)
    if n < LOOKBACK_52W:
        return None, "short_history"
    t0_idx = find_pit_low(chron, seed["code"])
    if t0_idx is None:
        return None, "no_new_low"
    if n - 1 - t0_idx < POST_BUF:
        return None, "t0_no_post"

    pre20 = chron[t0_idx - 20:t0_idx]
    avg_val_t0 = sum(r["close"] * r["volume"] for r in pre20) / len(pre20)
    if avg_val_t0 < MIN_T0_VAL_20D_KRW:
        return None, "low_liq_t0"
    if sum(1 for r in chron[t0_idx - 4:t0_idx + 1] if r["volume"] <= 0) >= 2:
        return None, "halted_t0"

    entry, outcome = chron[t0_idx + 1], chron[t0_idx + 1 + OUTCOME_HORIZON_DAYS]
    idx_in, idx_out = idx_map.get(entry["date"]), idx_map.get(outcome["date"])
    if not idx_in or not idx_out:
        return None, "no_index"
    held = chron[t0_idx + 2:t0_idx + 2 + OUTCOME_HORIZON_DAYS]
    net_ret = (outcome["close"] / entry["close"] - 1.0) * 100.0 - ROUND_TRIP_COST_PCT
    alpha = net_ret - (idx_out / idx_in - 1.0) * 100.0
    max_rally = (max(r["close"] for r in held) / entry["close"] - 1.0) * 100.0
    high52 = max(r["close"] for r in chron[:t0_idx + 2 + OUTCOME_HORIZON_DAYS][-LOOKBACK_52W:])

    return {
        "code": seed["code"],
        "name": seed["name"],
        "market": seed["market"],
        "source": seed["source"],
        "label": int(net_ret > 0 and alpha >= 0),
        "labelVersion": TARGET_VERSION,
        "labelHorizonDays": OUTCOME_HORIZON_DAYS,
        "t0Date": chron[t0_idx]["date"],
        "outcomeDate": outcome["date"],
        "t0Idx": t0_idx,
        "daysAfterT0": n - 1 - t0_idx,
        "t0Close": chron[t0_idx]["close"],
        "currClose": chron[-1]["close"],
        "outcomeClose": outcome["close"],
        "netRet60dPct": round(net_ret, 2),
        "alpha60dPct": round(alpha, 2),
        "maxRallyPct": round(max_rally, 2),
        "currFromT0Pct": round((outcome["close"] / chron[t0_idx]["close"] - 1.0) * 100.0, 2),
        "pctFromHigh52": round((outcome["close"] / high52 - 1.0) * 100.0, 2),
        "avgVal20dEok": round(sum(r["close"] * r["volume"] for r in chron[-20:]) / 20 / 1e8, 2),
        "avgValT0Eok": round(avg_val_t0 / 1e8, 2),
        "chron": chron,
    }, "ok"


def screen_seed_worker(args):
    seed, idx_maps = args
    time.sleep(random.uniform(*FCHART_JITTER_RANGE))
    chron, err = fetch_fchart_ohlcv(seed["code"], count=FCHART_COUNT)
    if not chron:
        return None, f"fetch_fail:{err[:24]}" if err else "fetch_empty"
    return evaluate_ohlcv_event(seed, chron, idx_maps[seed["market"]])


def fetch_flows_mobile_window(code, start_dot, end_dot):
    by_date = {}
    seen_dates = set()
    bizdate = end_dot.replace(".", "")
    start_d8 = start_dot.replace(".", "")
    end_d8 = end_dot.replace(".", "")
    last_err = ""
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"

    for attempt in range(MAX_TREND_PAGES):
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60&bizdate={bizdate}"
        data, err = fetch_json_api(url, referer=ref)
        if data is None and attempt == 0:
            url2 = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=60"
            data, err = fetch_json_api(url2, referer=ref)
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

            if start_d8 <= d8 <= end_d8:
                by_date[d_dot] = {
                    "tClose": close_p,
                    "tVol": max(0, vol),
                    "fQty": frgn_qty,
                    "iQty": inst_qty,
                    "fVal": frgn_qty * close_p,
                    "iVal": inst_qty * close_p,
                    "tVal": close_p * max(0, vol),
                }

        if not added_any or not oldest_d8 or oldest_d8 <= start_d8:
            break
        try:
            prev_day = datetime.strptime(oldest_d8, "%Y%m%d").date() - timedelta(days=1)
            bizdate = prev_day.strftime("%Y%m%d")
        except ValueError:
            break
        time.sleep(TREND_PAGE_DELAY_SEC + random.uniform(0.0, 0.03))

    return by_date, last_err


def fetch_flows_html_fallback(code, start_dot, end_dot, max_pages=HTML_FALLBACK_MAX_PAGES):
    by_date = {}
    seen_dates = set()
    start_d8 = start_dot.replace(".", "")
    end_d8 = end_dot.replace(".", "")
    last_err = ""

    for page in range(1, max_pages + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        html_txt, err = fetch_text(
            url,
            referer=f"https://finance.naver.com/item/frgn.naver?code={code}",
            encoding="cp949",
            auto_html_charset=True,
        )
        if err:
            last_err = err
        if not html_txt:
            break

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
            if start_d8 <= d8 <= end_d8:
                by_date[d_dot] = {
                    "tClose": close_p,
                    "tVol": max(0, vol),
                    "fQty": frgn_qty,
                    "iQty": inst_qty,
                    "fVal": frgn_qty * close_p,
                    "iVal": inst_qty * close_p,
                    "tVal": close_p * max(0, vol),
                }

        if not added_any or (oldest_d8 and oldest_d8 <= start_d8):
            break
        time.sleep(TREND_PAGE_DELAY_SEC + random.uniform(0.0, 0.03))

    return by_date, last_err


def build_stock_record(ev, slice_rows, flow_map, cov):
    aligned = []
    for r in slice_rows:
        fl = flow_map.get(r["date"])
        aligned.append({
            "d": r["date"],
            "o": r["open"],
            "h": r["high"],
            "l": r["low"],
            "c": r["close"],
            "v": r["volume"],
            "fq": fl["fQty"] if fl else None,
            "iq": fl["iQty"] if fl else None,
            "fv": fl["fVal"] if fl else None,
            "iv": fl["iVal"] if fl else None,
            "tv": fl["tVal"] if fl else None,
            "tvAdj": round(r["close"] * r["volume"], 0),
        })

    return {
        "code": ev["code"],
        "name": ev["name"],
        "market": ev["market"],
        "source": ev["source"],
        "label": ev["label"],
        "labelVersion": ev["labelVersion"],
        "labelHorizonDays": ev["labelHorizonDays"],
        "t0Date": ev["t0Date"],
        "outcomeDate": ev["outcomeDate"],
        "t0Pos": PRE_BUF,
        "daysAfterT0": ev["daysAfterT0"],
        "t0Close": ev["t0Close"],
        "currClose": ev["currClose"],
        "outcomeClose": ev["outcomeClose"],
        "netRet60dPct": ev["netRet60dPct"],
        "alpha60dPct": ev["alpha60dPct"],
        "maxRallyPct": ev["maxRallyPct"],
        "currFromT0Pct": ev["currFromT0Pct"],
        "pctFromHigh52": ev["pctFromHigh52"],
        "avgVal20dEok": ev["avgVal20dEok"],
        "avgValT0Eok": ev["avgValT0Eok"],
        "flowCoverage": round(cov, 3),
        "rows": aligned,
    }


def attach_flow_worker(args):
    ev, cached_flows = args
    chron = ev["chron"]
    t0_idx = ev["t0Idx"]
    slice_rows = chron[t0_idx - PRE_BUF:t0_idx + POST_BUF + 1]
    start_dot = slice_rows[0]["date"]
    end_dot = slice_rows[-1]["date"]

    cached = cached_flows.get(ev["code"])
    if cached is not None:
        c_t0_date, c_t0_close, c_flow_map = cached
        price_diff_ratio = abs(c_t0_close - ev["t0Close"]) / max(ev["t0Close"], 1e-6)
        if c_t0_date == ev["t0Date"] and price_diff_ratio < 0.005:
            cov_c = sum(1 for r in slice_rows if r["date"] in c_flow_map) / len(slice_rows)
            if cov_c >= MIN_FLOW_COVERAGE_RATIO:
                return build_stock_record(ev, slice_rows, c_flow_map, cov_c), "cache_hit", ""

    time.sleep(random.uniform(0.01, 0.04))
    flow_map, err1 = fetch_flows_mobile_window(ev["code"], start_dot, end_dot)
    cov_mob = sum(1 for r in slice_rows if r["date"] in flow_map) / len(slice_rows)
    if cov_mob >= MIN_FLOW_COVERAGE_RATIO:
        return build_stock_record(ev, slice_rows, flow_map, cov_mob), "mobile_api", ""

    fb_map, err2 = fetch_flows_html_fallback(ev["code"], start_dot, end_dot)
    fb_cov = sum(1 for r in slice_rows if r["date"] in fb_map) / len(slice_rows)
    if fb_cov > cov_mob:
        flow_map = fb_map
        cov_mob = fb_cov

    if cov_mob >= MIN_FLOW_COVERAGE_RATIO:
        return build_stock_record(ev, slice_rows, flow_map, cov_mob), "pc_html", ""
    if cov_mob < 0.50:
        return None, "failed", f"{ev['code']}:cov={cov_mob:.2f}|m={err1}|h={err2}"
    return None, "low_cov_drop", ""


def main():
    t_start = time.time()
    now_kst = datetime.now(KST)
    stats = {"mobile_api": 0, "pc_html": 0, "cache_hit": 0, "low_cov_drop": 0, "failed": 0, "throttled": 0, "first_err": ""}

    try:
        print("[1/4] Fetching KOSPI/KOSDAQ index series...")
        index_rows = {m: fetch_fchart_ohlcv(m, FCHART_COUNT)[0] for m in ("KOSPI", "KOSDAQ")}
        if not all(index_rows.values()):
            raise SystemExit("Index series unavailable. Previous snapshot retained.")
        idx_maps = {m: {r["date"]: r["close"] for r in rows} for m, rows in index_rows.items()}

        seeds = load_universe_seeds(load_latest_flow_list())
        random.Random(42).shuffle(seeds)
        print(f"[2/4] Screening point-in-time lows (universe={len(seeds)}, workers={FCHART_WORKERS})...")
        events, drops, screened = [], {}, 0
        with ThreadPoolExecutor(max_workers=FCHART_WORKERS) as ex:
            for start in range(0, len(seeds), SCREEN_BATCH_SIZE):
                if len(events) >= MAX_EVENTS:
                    break
                batch = seeds[start:start + SCREEN_BATCH_SIZE]
                screened += len(batch)
                for ev, reason in ex.map(screen_seed_worker, [(s, idx_maps) for s in batch]):
                    if ev is None:
                        key = reason.split(":")[0]
                        drops[key] = drops.get(key, 0) + 1
                    else:
                        events.append(ev)
        events = events[:MAX_EVENTS]
        print(f"      events={len(events)}/{screened} drops={drops}")

        cached_flows = load_cached_flows()
        print(f"[3/4] Collecting Naver daily investor flows (workers={TREND_WORKERS}, targets={len(events)})...")
        dataset = []
        with ThreadPoolExecutor(max_workers=TREND_WORKERS) as ex:
            for rec, tag, err_msg in ex.map(attach_flow_worker, [(ev, cached_flows) for ev in events]):
                stats[tag] = stats.get(tag, 0) + 1
                if err_msg and not stats["first_err"]:
                    stats["first_err"] = err_msg
                if rec is not None:
                    dataset.append(rec)
        stats["throttled"] = get_throttled_count()
        if len(dataset) < MIN_DATASET:
            raise SystemExit(f"Only {len(dataset)} usable events ({stats}). Previous snapshot retained.")

        positives = sum(x["label"] for x in dataset)
        payload = {
            "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
            "targetVersion": TARGET_VERSION,
            "config": {
                "fchartCount": FCHART_COUNT,
                "lookback52w": LOOKBACK_52W,
                "preBuf": PRE_BUF,
                "postBuf": POST_BUF,
                "outcomeHorizonDays": OUTCOME_HORIZON_DAYS,
                "minT0Val20dEok": MIN_T0_VAL_20D_KRW / 1e8,
                "roundTripCostPct": ROUND_TRIP_COST_PCT,
            },
            "counts": {
                "universe": len(seeds),
                "screened": screened,
                "drops": drops,
                "positiveFinal": positives,
                "negativeFinal": len(dataset) - positives,
                "fetchStats": stats,
            },
            "indexSeries": {m: [{"d": x["date"], "c": x["close"]} for x in rows] for m, rows in index_rows.items()},
            "stocks": dataset,
        }
        os.makedirs(os.path.dirname(OUT_RAW_GZ), exist_ok=True)
        with gzip.open(OUT_RAW_GZ + ".tmp", "wt", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(OUT_RAW_GZ + ".tmp", OUT_RAW_GZ)
        print(
            f"[4/4] Saved {OUT_RAW_GZ} ({os.path.getsize(OUT_RAW_GZ) / 1024:.1f} KB) in {time.time() - t_start:.1f}s | "
            f"positive={positives}/{len(dataset)} | fetch={stats}"
        )
    finally:
        close_all_sessions()


if __name__ == "__main__":
    main()
