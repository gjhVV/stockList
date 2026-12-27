import gzip
import html as html_lib
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HIGH52_BT_PATH = "data/high52_backtest.json"
HIGH52_SIG_PATH = "data/high52_signals.json"
HIGH52_LOG_PATH = "data/high52_history_log.json"
HIGH52_PB_PATH = "data/high52_pullback.json"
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

FCHART_COUNT = 380          # ~18개월 (52주 탐색 250일 + 사전 여유 130일)
LOOKBACK_52W = 250
PRE_BUF = 65                # T0 이전 최대 65거래일 저장
POST_BUF = 60               # 고정 60거래일 결과 구간 저장
MIN_PRE_REQUIRED = 65
MIN_POST_REQUIRED = 60
OUTCOME_HORIZON_DAYS = 60
TARGET_VERSION = "t0_forward_60d_v2"

MIN_RECENT_VAL_20D_KRW = 500_000_000        # 성공군 최근 20일 평균 거래대금 최소 5억 원
CTRL_MIN_RECENT_VAL_20D_KRW = 200_000_000   # 비교군 최근 20일 평균 거래대금 최소 2억 원
PRE_MIN_VAL_KRW = 150_000_000               # latest_flow.json 사전 컷오프 (정보 있을 때만)
MIN_T0_VAL_20D_KRW = 200_000_000            # 성공군 저점(T0) 전후 20일 평균 거래대금 최소 2억 원
CTRL_MIN_T0_VAL_20D_KRW = 100_000_000       # 비교군 저점(T0) 전후 20일 평균 거래대금 최소 1억 원

MIN_SUCCESS_RALLY_PCT = 40.0                # 성공군: T0 종가 대비 이후 최고 +40% 이상
MAX_SUCCESS_FROM_HIGH_PCT = -18.0           # 성공군: 현재가 52주 최고 종가 대비 -18% 이내
MAX_CTRL_RALLY_PCT = 35.0                   # 비교군: T0 종가 대비 이후 최고 +35% 미만
MAX_CTRL_CURR_PCT = 25.0                    # 비교군: 현재가 T0 종가 대비 +25% 미만

MAX_SUCCESS_STOCKS = 120
MAX_CONTROL_STOCKS = 150
MAX_CONTROL_SCREEN = 2200
MAX_CONTROL_RAW_POOL = 320
CTRL_POOL_MULT = 2.0
CTRL_BATCH_SIZE = 60
MAX_TREND_PAGES = 14
HTML_FALLBACK_MAX_PAGES = 12
MIN_FLOW_COVERAGE_RATIO = 0.70

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
NAVER_LINK_RE = re.compile(r'href="/item/main\.(?:naver|nhn)\?code=(\d{6})"[^>]*>([^<]+)</a>', re.IGNORECASE)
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


def scrape_naver_sise_high():
    url = "https://finance.naver.com/sise/sise_high.naver"
    html_txt, _ = fetch_text(
        url,
        referer="https://finance.naver.com/sise/",
        encoding="cp949",
        auto_html_charset=True,
    )
    if not html_txt:
        return []
    found = []
    seen = set()
    for code, raw_name in NAVER_LINK_RE.findall(html_txt):
        name = strip_html(raw_name)
        if code in seen or not name or is_excluded_stock(code, name):
            continue
        seen.add(code)
        found.append({"code": code, "name": name, "market": "", "source": "sise_high"})
    return found


def load_latest_flow_list():
    for path in LATEST_FLOW_PATHS:
        data = load_json(path, None)
        if not data:
            continue
        rows = data if isinstance(data, list) else (data.get("stocks") or data.get("items") or data.get("data") or [])
        if isinstance(rows, list) and rows:
            return rows
    return []


def load_high52_seeds(flow_mkt_map):
    seeds = {}
    src_counts = {"high52_bt": 0, "high52_sig": 0, "high52_log": 0, "high52_pb": 0, "sise_high": 0, "universe_high52": 0}

    def add_seed(raw, source_tag):
        code = str(raw.get("code") or raw.get("itemCode") or "").strip().zfill(6)
        name = str(raw.get("name") or raw.get("stockName") or "").strip()
        if not name or is_excluded_stock(code, name, raw):
            return
        mkt_raw = raw.get("market") or raw.get("marketName") or raw.get("marketCode") or flow_mkt_map.get(code, "")
        if code not in seeds:
            seeds[code] = {
                "code": code,
                "name": name,
                "market": normalize_market(mkt_raw),
                "source": source_tag,
            }
            src_counts[source_tag] = src_counts.get(source_tag, 0) + 1

    bt = load_json(HIGH52_BT_PATH, {})
    for r in (bt.get("items") or []):
        if isinstance(r, dict):
            add_seed(r, "high52_bt")

    sig = load_json(HIGH52_SIG_PATH, {})
    for key in ("items", "leaders", "breakouts", "candidates"):
        for r in (sig.get(key) or []):
            if isinstance(r, dict):
                add_seed(r, "high52_sig")

    hlog = load_json(HIGH52_LOG_PATH, {})
    for code, info in (hlog.get("stocks") or {}).items():
        if isinstance(info, dict):
            add_seed({
                "code": code,
                "name": info.get("name"),
                "market": info.get("market"),
            }, "high52_log")

    pb = load_json(HIGH52_PB_PATH, {})
    for r in (pb.get("items") or []):
        if not isinstance(r, dict):
            continue
        dd = to_num(r.get("drawdownFromHigh240Pct"), -999.0)
        if dd >= MAX_SUCCESS_FROM_HIGH_PCT:
            add_seed(r, "high52_pb")

    for r in scrape_naver_sise_high():
        add_seed(r, "sise_high")

    return list(seeds.values()), src_counts


def load_control_seeds(flow_rows, exclude_codes):
    out = []
    seen = set(exclude_codes)
    prefiltered = 0
    for r in flow_rows:
        if not isinstance(r, dict):
            continue
        code = str(r.get("code") or r.get("itemCode") or r.get("ticker") or "").strip().zfill(6)
        name = str(r.get("name") or r.get("stockName") or "").strip()
        if code in seen or not name or is_excluded_stock(code, name, r):
            continue
        price = to_num(r.get("price") or r.get("closePrice") or r.get("currentPrice") or r.get("close"), 0.0)
        if price < 1000:
            prefiltered += 1
            continue

        sp = [to_num(x, 0.0) for x in (r.get("sparkline") or []) if to_num(x, 0.0) > 0]
        if len(sp) >= 5 and min(sp) == max(sp):
            prefiltered += 1
            continue

        raw_vol = r.get("volume", r.get("vol", r.get("tradingVolume", r.get("accVolume", r.get("trdVol")))))
        has_vol = raw_vol is not None and str(raw_vol).strip() != ""
        vol = to_num(raw_vol, -1.0) if has_vol else -1.0
        if has_vol and vol == 0:
            prefiltered += 1
            continue

        raw_tval = r.get("tradingValue", r.get("trading_value", r.get("avgTradingValue")))
        if raw_tval is not None and to_num(raw_tval, 0.0) > 0:
            est_val = to_num(raw_tval, 0.0)
        elif has_vol and vol > 0 and price > 0:
            est_val = price * vol
        else:
            est_val = None
        if est_val is not None and est_val < PRE_MIN_VAL_KRW:
            prefiltered += 1
            continue

        seen.add(code)
        out.append({
            "code": code,
            "name": name,
            "market": normalize_market(r.get("market") or r.get("marketName") or r.get("marketCode")),
            "source": "latest_flow_ctrl",
        })
    return out, prefiltered


def evaluate_ohlcv_event(seed, chron, mode):
    n = len(chron)
    if n < LOOKBACK_52W + 10:
        return None, "short_history"

    zero_vol_5 = sum(1 for r in chron[-5:] if r["volume"] <= 0)
    if chron[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_recent"

    recent20 = chron[-20:]
    avg_val_20d = sum(r["close"] * r["volume"] for r in recent20) / len(recent20)
    min_recent_val = MIN_RECENT_VAL_20D_KRW if mode == "high52" else CTRL_MIN_RECENT_VAL_20D_KRW
    if avg_val_20d < min_recent_val:
        return None, "low_liq_recent"

    w_start = n - LOOKBACK_52W
    t0_idx = min(range(w_start, n), key=lambda i: chron[i]["close"])
    if t0_idx < MIN_PRE_REQUIRED:
        return None, "t0_no_pre"
    if (n - 1 - t0_idx) < MIN_POST_REQUIRED:
        return None, "t0_no_post"

    t0_slice_20 = chron[max(0, t0_idx - 20):t0_idx]
    avg_val_t0 = sum(r["close"] * r["volume"] for r in t0_slice_20) / max(1, len(t0_slice_20))
    min_t0_val = MIN_T0_VAL_20D_KRW if mode == "high52" else CTRL_MIN_T0_VAL_20D_KRW
    if avg_val_t0 < min_t0_val:
        return None, "low_liq_t0"

    t0_close = chron[t0_idx]["close"]
    if t0_close <= 0:
        return None, "bad_price"

    outcome_end_idx = t0_idx + OUTCOME_HORIZON_DAYS
    outcome_rows = chron[t0_idx + 1:outcome_end_idx + 1]
    if len(outcome_rows) != OUTCOME_HORIZON_DAYS:
        return None, "t0_no_post"
    max_post_close = max(r["close"] for r in outcome_rows)
    max_rally_pct = ((max_post_close - t0_close) / t0_close) * 100.0
    outcome_close = outcome_rows[-1]["close"]
    curr_from_t0_pct = ((outcome_close - t0_close) / t0_close) * 100.0
    outcome_w_start = max(0, outcome_end_idx - LOOKBACK_52W + 1)
    high52_close = max(r["close"] for r in chron[outcome_w_start:outcome_end_idx + 1])
    pct_from_high52 = ((outcome_close - high52_close) / high52_close) * 100.0 if high52_close > 0 else -100.0

    zero_vol_around_t0 = sum(1 for r in chron[t0_idx:min(n, t0_idx + 20)] if r["volume"] <= 0)
    if zero_vol_around_t0 >= 2:
        return None, "halted_t0"

    source_out = seed["source"]
    if mode == "high52":
        if max_rally_pct < MIN_SUCCESS_RALLY_PCT or pct_from_high52 < MAX_SUCCESS_FROM_HIGH_PCT:
            return None, "not_strong_winner"
        label = 1
        tag = "ok"
    elif mode == "both":
        is_success = (
            avg_val_t0 >= MIN_T0_VAL_20D_KRW
            and max_rally_pct >= MIN_SUCCESS_RALLY_PCT
            and pct_from_high52 >= MAX_SUCCESS_FROM_HIGH_PCT
        )
        is_control = (
            max_rally_pct < MAX_CTRL_RALLY_PCT
            and curr_from_t0_pct < MAX_CTRL_CURR_PCT
        )
        if is_success:
            label = 1
            tag = "ok_success"
            source_out = "universe_high52"
        elif is_control:
            label = 0
            tag = "ok_control"
        else:
            return None, "rallied_too_much"
    else:
        if max_rally_pct >= MAX_CTRL_RALLY_PCT or curr_from_t0_pct >= MAX_CTRL_CURR_PCT:
            return None, "rallied_too_much"
        label = 0
        tag = "ok"

    return {
        "code": seed["code"],
        "name": seed["name"],
        "market": seed["market"],
        "source": source_out,
        "label": label,
        "labelVersion": TARGET_VERSION,
        "labelHorizonDays": OUTCOME_HORIZON_DAYS,
        "t0Date": chron[t0_idx]["date"],
        "outcomeDate": chron[outcome_end_idx]["date"],
        "t0Idx": t0_idx,
        "daysAfterT0": n - 1 - t0_idx,
        "t0Close": t0_close,
        "currClose": chron[-1]["close"],
        "outcomeClose": outcome_close,
        "maxRallyPct": round(max_rally_pct, 2),
        "currFromT0Pct": round(curr_from_t0_pct, 2),
        "pctFromHigh52": round(pct_from_high52, 2),
        "avgVal20dEok": round(avg_val_20d / 1e8, 2),
        "avgValT0Eok": round(avg_val_t0 / 1e8, 2),
        "chron": chron,
    }, tag


def screen_seed_worker(args):
    seed, mode = args
    time.sleep(random.uniform(*FCHART_JITTER_RANGE))
    chron, err = fetch_fchart_ohlcv(seed["code"], count=FCHART_COUNT)
    if not chron:
        return None, f"fetch_fail:{err[:24]}" if err else "fetch_empty"
    return evaluate_ohlcv_event(seed, chron, mode=mode)


def match_controls_to_success(success_list, control_list, max_ctrl):
    if not control_list:
        return []
    target_n = min(len(control_list), max_ctrl, max(len(success_list), int(len(success_list) * 1.3)))
    if not success_list:
        return control_list[:target_n]

    used = set()
    picked = []
    while len(picked) < target_n and len(used) < len(control_list):
        added_round = 0
        for s in success_list:
            if len(picked) >= target_n:
                break
            s_log = math.log10(max(1.0, s["avgValT0Eok"]))
            s_age = s["daysAfterT0"]
            best_c = None
            best_dist = 1e9
            for c in control_list:
                if c["code"] in used:
                    continue
                c_log = math.log10(max(1.0, c["avgValT0Eok"]))
                dist = abs(c_log - s_log) * 0.7 + (abs(c["daysAfterT0"] - s_age) / 30.0) * 0.3
                if dist < best_dist:
                    best_dist = dist
                    best_c = c
            if best_c is not None:
                used.add(best_c["code"])
                picked.append(best_c)
                added_round += 1
        if added_round == 0:
            break
    return picked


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
    stats = {
        "mobile_api": 0,
        "pc_html": 0,
        "cache_hit": 0,
        "low_cov_drop": 0,
        "failed": 0,
        "throttled": 0,
        "ctrl_prefiltered": 0,
        "first_err": "",
    }

    try:
        print("[1/4] Fetching KOSPI/KOSDAQ index series (420d)...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_ks = ex.submit(fetch_fchart_ohlcv, "KOSPI", 420)
            f_kq = ex.submit(fetch_fchart_ohlcv, "KOSDAQ", 420)
            kospi, _ = f_ks.result()
            kosdaq, _ = f_kq.result()

        flow_rows = load_latest_flow_list()
        flow_mkt_map = {}
        for r in flow_rows:
            if isinstance(r, dict):
                c = str(r.get("code") or r.get("itemCode") or "").strip().zfill(6)
                if c:
                    flow_mkt_map[c] = r.get("market") or r.get("marketName") or r.get("marketCode") or ""

        high52_seeds, high52_src_counts = load_high52_seeds(flow_mkt_map)
        high52_codes = {s["code"] for s in high52_seeds}
        ctrl_seeds, ctrl_prefiltered = load_control_seeds(flow_rows, exclude_codes=high52_codes)
        stats["ctrl_prefiltered"] = ctrl_prefiltered
        random.Random(42).shuffle(ctrl_seeds)

        print(
            f"[2/4] Pre-screening OHLCV (workers={FCHART_WORKERS}, high52_seeds={len(high52_seeds)} "
            f"{high52_src_counts}, ctrl_pool={len(ctrl_seeds)}, ctrl_prefiltered={ctrl_prefiltered})..."
        )

        success_events = []
        success_codes = set()
        s_drops = {}
        with ThreadPoolExecutor(max_workers=FCHART_WORKERS) as ex:
            for ev, reason in ex.map(screen_seed_worker, [(s, "high52") for s in high52_seeds]):
                if ev is None:
                    key = reason.split(":")[0]
                    s_drops[key] = s_drops.get(key, 0) + 1
                elif ev["code"] not in success_codes:
                    success_codes.add(ev["code"])
                    success_events.append(ev)

        success_events = success_events[:MAX_SUCCESS_STOCKS]

        ctrl_candidates = ctrl_seeds[:MAX_CONTROL_SCREEN]
        control_events = []
        c_drops = {}
        ctrl_screened = 0
        target_ctrl_pool = MAX_CONTROL_RAW_POOL

        with ThreadPoolExecutor(max_workers=FCHART_WORKERS) as ex:
            for start_i in range(0, len(ctrl_candidates), CTRL_BATCH_SIZE):
                batch = ctrl_candidates[start_i:start_i + CTRL_BATCH_SIZE]
                ctrl_screened += len(batch)
                need_more_success = len(success_events) < MAX_SUCCESS_STOCKS
                batch_mode = "both" if need_more_success else "control"
                for ev, reason in ex.map(screen_seed_worker, [(s, batch_mode) for s in batch]):
                    if ev is None:
                        key = reason.split(":")[0]
                        c_drops[key] = c_drops.get(key, 0) + 1
                    elif reason == "ok_success":
                        if len(success_events) < MAX_SUCCESS_STOCKS and ev["code"] not in success_codes:
                            success_codes.add(ev["code"])
                            success_events.append(ev)
                            high52_src_counts["universe_high52"] = high52_src_counts.get("universe_high52", 0) + 1
                    else:
                        control_events.append(ev)

                target_match = min(MAX_CONTROL_STOCKS, max(len(success_events), int(len(success_events) * 1.3)))
                target_ctrl_pool = min(MAX_CONTROL_RAW_POOL, max(80, int(target_match * CTRL_POOL_MULT)))
                if len(success_events) >= MAX_SUCCESS_STOCKS and len(control_events) >= target_ctrl_pool:
                    break

        if not success_events:
            print(f"[ERROR] No valid success events after OHLCV screening (drops={s_drops}).")
            return

        control_events.sort(key=lambda x: x["code"])
        matched_controls = match_controls_to_success(success_events, control_events, MAX_CONTROL_STOCKS)
        print(
            f"      OHLCV screened | success={len(success_events)} (sources={high52_src_counts}, drops={s_drops}) | "
            f"control_valid={len(control_events)}/{ctrl_screened} (target_pool={target_ctrl_pool}) "
            f"-> matched={len(matched_controls)} (drops={c_drops})"
        )

        if not matched_controls:
            print("[ERROR] Insufficient matched control candidates after OHLCV screening.")
            return

        cached_flows = load_cached_flows()
        targets = success_events + matched_controls
        print(
            f"[3/4] Collecting Naver daily investor flows (workers={TREND_WORKERS}, "
            f"targets={len(targets)}, cache_entries={len(cached_flows)})..."
        )

        dataset = []
        with ThreadPoolExecutor(max_workers=TREND_WORKERS) as ex:
            for rec, tag, err_msg in ex.map(attach_flow_worker, [(ev, cached_flows) for ev in targets]):
                stats[tag] = stats.get(tag, 0) + 1
                if err_msg and not stats["first_err"]:
                    stats["first_err"] = err_msg
                if rec is not None:
                    dataset.append(rec)

        stats["throttled"] = get_throttled_count()
        s_final = sum(1 for x in dataset if x["label"] == 1)
        c_final = sum(1 for x in dataset if x["label"] == 0)

        payload = {
            "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
            "targetVersion": TARGET_VERSION,
            "config": {
                "fchartCount": FCHART_COUNT,
                "lookback52w": LOOKBACK_52W,
                "preBuf": PRE_BUF,
                "postBuf": POST_BUF,
                "outcomeHorizonDays": OUTCOME_HORIZON_DAYS,
                "minRecentVal20dEok": MIN_RECENT_VAL_20D_KRW / 1e8,
                "ctrlMinRecentVal20dEok": CTRL_MIN_RECENT_VAL_20D_KRW / 1e8,
                "minT0Val20dEok": MIN_T0_VAL_20D_KRW / 1e8,
                "ctrlMinT0Val20dEok": CTRL_MIN_T0_VAL_20D_KRW / 1e8,
                "minSuccessRallyPct": MIN_SUCCESS_RALLY_PCT,
                "maxCtrlRallyPct": MAX_CTRL_RALLY_PCT,
            },
            "counts": {
                "high52Seeds": len(high52_seeds),
                "high52Sources": high52_src_counts,
                "ctrlScreened": ctrl_screened,
                "successFinal": s_final,
                "controlFinal": c_final,
                "fetchStats": stats,
            },
            "indexSeries": {
                "KOSPI": [{"d": x["date"], "c": x["close"]} for x in kospi],
                "KOSDAQ": [{"d": x["date"], "c": x["close"]} for x in kosdaq],
            },
            "stocks": dataset,
        }

        os.makedirs(os.path.dirname(OUT_RAW_GZ), exist_ok=True)
        with gzip.open(OUT_RAW_GZ, "wt", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        elapsed = round(time.time() - t_start, 1)
        size_kb = round(os.path.getsize(OUT_RAW_GZ) / 1024.0, 1)
        print(
            f"[4/4] Saved {OUT_RAW_GZ} ({size_kb} KB) in {elapsed}s | "
            f"success={s_final}, control={c_final} | fetch={stats}"
        )
    finally:
        close_all_sessions()


if __name__ == "__main__":
    main()
