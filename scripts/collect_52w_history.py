import gzip
import html as html_lib
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

HIGH52_BT_PATH = "data/high52_backtest.json"
HIGH52_SIG_PATH = "data/high52_signals.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_RAW_GZ = "data/raw_52w_daily.json.gz"

KST = timezone(timedelta(hours=9))
REQUEST_TIMEOUT_SEC = 10
FCHART_DELAY_SEC = 0.06
TREND_DELAY_SEC = 0.08

FCHART_COUNT = 380          # ~18개월 (52주 탐색 250일 + 사전 여유 130일)
LOOKBACK_52W = 250
PRE_BUF = 65                # T0 이전 최대 65거래일 저장
POST_BUF = 35               # T0 이후 최대 35거래일 저장
MIN_PRE_REQUIRED = 65
MIN_POST_REQUIRED = 35

MIN_RECENT_VAL_20D_KRW = 500_000_000   # 최근 20일 평균 거래대금 최소 5억 원
MIN_T0_VAL_20D_KRW = 200_000_000       # 저점(T0) 전후 20일 평균 거래대금 최소 2억 원
MIN_SUCCESS_RALLY_PCT = 40.0           # 성공군: T0 종가 대비 이후 최고 +40% 이상
MAX_SUCCESS_FROM_HIGH_PCT = -18.0      # 성공군: 현재가 52주 최고 종가 대비 -18% 이내
MAX_CTRL_RALLY_PCT = 25.0              # 비교군: T0 종가 대비 이후 최고 +25% 미만
MAX_CTRL_CURR_PCT = 18.0               # 비교군: 현재가 T0 종가 대비 +18% 미만

MAX_SUCCESS_STOCKS = 120
MAX_CONTROL_STOCKS = 150
MAX_CONTROL_SCREEN = 650
MAX_TREND_PAGES = 14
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

STATS = {"mobile_api": 0, "pc_html": 0, "low_cov_drop": 0, "failed": 0, "first_err": ""}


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


def fetch_text(url, referer="https://m.stock.naver.com/", encoding="utf-8"):
    hdrs = dict(HEADERS)
    hdrs["Referer"] = referer
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            raw = resp.read()
        return raw.decode(encoding, errors="replace"), ""
    except (urllib.error.URLError, TimeoutError, OSError) as e:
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
    """네이버 증권 52주 신고가 페이지 보조 수집 (구조 변경/차단 시 빈 리스트 반환)"""
    url = "https://finance.naver.com/sise/sise_high.naver"
    html_txt, _ = fetch_text(url, referer="https://finance.naver.com/sise/", encoding="cp949")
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

    bt = load_json(HIGH52_BT_PATH, {})
    for r in (bt.get("items") or []):
        add_seed(r, "high52_bt")

    sig = load_json(HIGH52_SIG_PATH, {})
    for key in ("items", "leaders", "breakouts", "candidates"):
        for r in (sig.get(key) or []):
            add_seed(r, "high52_sig")

    for r in scrape_naver_sise_high():
        add_seed(r, "sise_high")

    return list(seeds.values())


def load_control_seeds(flow_rows, exclude_codes):
    out = []
    seen = set(exclude_codes)
    for r in flow_rows:
        if not isinstance(r, dict):
            continue
        code = str(r.get("code") or r.get("itemCode") or r.get("ticker") or "").strip().zfill(6)
        name = str(r.get("name") or r.get("stockName") or "").strip()
        if code in seen or not name or is_excluded_stock(code, name, r):
            continue
        price = to_num(r.get("price") or r.get("closePrice") or r.get("currentPrice") or r.get("close"), 0.0)
        if price < 1000:
            continue
        seen.add(code)
        out.append({
            "code": code,
            "name": name,
            "market": normalize_market(r.get("market") or r.get("marketName") or r.get("marketCode")),
            "source": "latest_flow_ctrl",
        })
    return out


def evaluate_ohlcv_event(seed, chron, mode):
    """수정주가 380일 시계열에서 52주 최저가(T0) 및 성공/비교군 라벨 검증"""
    n = len(chron)
    if n < LOOKBACK_52W + 10:
        return None, "short_history"

    zero_vol_5 = sum(1 for r in chron[-5:] if r["volume"] <= 0)
    if chron[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_recent"

    recent20 = chron[-20:]
    avg_val_20d = sum(r["close"] * r["volume"] for r in recent20) / len(recent20)
    if avg_val_20d < MIN_RECENT_VAL_20D_KRW:
        return None, "low_liq_recent"

    w_start = n - LOOKBACK_52W
    t0_idx = min(range(w_start, n), key=lambda i: chron[i]["close"])
    if t0_idx < MIN_PRE_REQUIRED:
        return None, "t0_no_pre"
    if (n - 1 - t0_idx) < MIN_POST_REQUIRED:
        return None, "t0_no_post"

    t0_slice_20 = chron[max(0, t0_idx - 10):min(n, t0_idx + 10)]
    avg_val_t0 = sum(r["close"] * r["volume"] for r in t0_slice_20) / max(1, len(t0_slice_20))
    if avg_val_t0 < MIN_T0_VAL_20D_KRW:
        return None, "low_liq_t0"

    t0_close = chron[t0_idx]["close"]
    if t0_close <= 0:
        return None, "bad_price"

    max_post_close = max(r["close"] for r in chron[t0_idx + 1:])
    max_rally_pct = ((max_post_close - t0_close) / t0_close) * 100.0
    curr_from_t0_pct = ((chron[-1]["close"] - t0_close) / t0_close) * 100.0
    high52_close = max(r["close"] for r in chron[w_start:])
    pct_from_high52 = ((chron[-1]["close"] - high52_close) / high52_close) * 100.0 if high52_close > 0 else -100.0

    # 저점 후 5거래일 이상 거래정지 종목 제외
    zero_vol_around_t0 = sum(1 for r in chron[t0_idx:min(n, t0_idx + 20)] if r["volume"] <= 0)
    if zero_vol_around_t0 >= 2:
        return None, "halted_t0"

    if mode == "high52":
        if max_rally_pct < MIN_SUCCESS_RALLY_PCT or pct_from_high52 < MAX_SUCCESS_FROM_HIGH_PCT:
            return None, "not_strong_winner"
        label = 1
    else:
        if max_rally_pct >= MAX_CTRL_RALLY_PCT or curr_from_t0_pct >= MAX_CTRL_CURR_PCT:
            return None, "rallied_too_much"
        label = 0

    return {
        "code": seed["code"],
        "name": seed["name"],
        "market": seed["market"],
        "source": seed["source"],
        "label": label,
        "t0Date": chron[t0_idx]["date"],
        "t0Idx": t0_idx,
        "daysAfterT0": n - 1 - t0_idx,
        "t0Close": t0_close,
        "currClose": chron[-1]["close"],
        "maxRallyPct": round(max_rally_pct, 2),
        "currFromT0Pct": round(curr_from_t0_pct, 2),
        "pctFromHigh52": round(pct_from_high52, 2),
        "avgVal20dEok": round(avg_val_20d / 1e8, 2),
        "avgValT0Eok": round(avg_val_t0 / 1e8, 2),
        "chron": chron,
    }, "ok"


def match_controls_to_success(success_list, control_list, max_ctrl):
    """성공군과 저점 거래대금·T0 시기가 가장 가까운 비교군을 라운드로빈 매칭"""
    if not control_list:
        return []
    target_n = min(len(control_list), max_ctrl, max(len(success_list), int(len(success_list) * 1.3)))
    if not success_list:
        return control_list[:target_n]

    used = set()
    picked = []
    # 라운드로빈으로 성공군별 가장 가까운 비교군 선택
    while len(picked) < target_n and len(used) < len(control_list):
        added_round = 0
        for s in success_list:
            if len(picked) >= target_n:
                break
            s_log = math.log10(max(1.0, s["avgValT0Eok"]))
            s_t0 = s["t0Idx"]
            best_c = None
            best_dist = 1e9
            for c in control_list:
                if c["code"] in used:
                    continue
                c_log = math.log10(max(1.0, c["avgValT0Eok"]))
                dist = abs(c_log - s_log) * 0.7 + (abs(c["t0Idx"] - s_t0) / 30.0) * 0.3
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
    bizdate = end_dot.replace(".", "")
    start_d8 = start_dot.replace(".", "")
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
            if d_dot in by_date:
                continue

            close_p = parse_int(row.get("closePrice"))
            vol = parse_int(row.get("accumulatedTradingVolume"))
            inst_qty = parse_int(row.get("organPureBuyQuant"))
            frgn_qty = parse_int(row.get("foreignerPureBuyQuant"))
            if close_p <= 0:
                continue

            by_date[d_dot] = {
                "tClose": close_p,
                "tVol": max(0, vol),
                "fQty": frgn_qty,
                "iQty": inst_qty,
                "fVal": frgn_qty * close_p,
                "iVal": inst_qty * close_p,
                "tVal": close_p * max(0, vol),
            }
            added += 1

        if added == 0 or not oldest_d8 or oldest_d8 <= start_d8:
            break
        try:
            prev_day = datetime.strptime(oldest_d8, "%Y%m%d").date() - timedelta(days=1)
            bizdate = prev_day.strftime("%Y%m%d")
        except ValueError:
            break
        time.sleep(TREND_DELAY_SEC)

    return by_date, last_err


def fetch_flows_html_fallback(code, start_dot, max_pages=10):
    by_date = {}
    start_d8 = start_dot.replace(".", "")
    last_err = ""
    for page in range(1, max_pages + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        html_txt, err = fetch_text(url, referer=f"https://finance.naver.com/item/frgn.naver?code={code}", encoding="cp949")
        if err:
            last_err = err
        if not html_txt:
            break

        added = 0
        oldest_d8 = None
        for tr_inner in TR_RE.findall(html_txt):
            tds = [strip_html(c) for c in TD_RE.findall(tr_inner)]
            if len(tds) < 7 or not DATE_DOT_RE.match(tds[0]):
                continue
            d_dot = tds[0]
            d8 = d_dot.replace(".", "")
            if oldest_d8 is None or d8 < oldest_d8:
                oldest_d8 = d8
            if d_dot in by_date:
                continue
            close_p = parse_int(tds[1])
            vol = parse_int(tds[4])
            inst_qty = parse_int(tds[5])
            frgn_qty = parse_int(tds[6])
            if close_p <= 0:
                continue
            by_date[d_dot] = {
                "tClose": close_p,
                "tVol": max(0, vol),
                "fQty": frgn_qty,
                "iQty": inst_qty,
                "fVal": frgn_qty * close_p,
                "iVal": inst_qty * close_p,
                "tVal": close_p * max(0, vol),
            }
            added += 1

        if added == 0 or (oldest_d8 and oldest_d8 <= start_d8):
            break
        time.sleep(TREND_DELAY_SEC)

    return by_date, last_err


def attach_flow_window(ev):
    chron = ev["chron"]
    t0_idx = ev["t0Idx"]
    win_start = t0_idx - PRE_BUF
    win_end = t0_idx + POST_BUF
    slice_rows = chron[win_start:win_end + 1]
    start_dot = slice_rows[0]["date"]
    end_dot = slice_rows[-1]["date"]

    flow_map, err1 = fetch_flows_mobile_window(ev["code"], start_dot, end_dot)
    cov_mob = sum(1 for r in slice_rows if r["date"] in flow_map) / len(slice_rows)
    if cov_mob >= MIN_FLOW_COVERAGE_RATIO:
        STATS["mobile_api"] += 1
    else:
        fb_map, err2 = fetch_flows_html_fallback(ev["code"], start_dot, max_pages=10)
        fb_cov = sum(1 for r in slice_rows if r["date"] in fb_map) / len(slice_rows)
        if fb_cov > cov_mob:
            flow_map = fb_map
            cov_mob = fb_cov
        if cov_mob >= MIN_FLOW_COVERAGE_RATIO:
            STATS["pc_html"] += 1
        elif cov_mob < 0.50:
            STATS["failed"] += 1
            if not STATS["first_err"]:
                STATS["first_err"] = f"{ev['code']}:cov={cov_mob:.2f}|m={err1}|h={err2}"
            return None
        else:
            STATS["low_cov_drop"] += 1
            return None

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
        "t0Date": ev["t0Date"],
        "t0Pos": PRE_BUF,
        "daysAfterT0": ev["daysAfterT0"],
        "t0Close": ev["t0Close"],
        "currClose": ev["currClose"],
        "maxRallyPct": ev["maxRallyPct"],
        "currFromT0Pct": ev["currFromT0Pct"],
        "pctFromHigh52": ev["pctFromHigh52"],
        "avgVal20dEok": ev["avgVal20dEok"],
        "avgValT0Eok": ev["avgValT0Eok"],
        "flowCoverage": round(cov_mob, 3),
        "rows": aligned,
    }


def main():
    t_start = time.time()
    now_kst = datetime.now(KST)

    print("[1/4] Fetching KOSPI/KOSDAQ index series (420d)...")
    kospi, _ = fetch_fchart_ohlcv("KOSPI", count=420)
    time.sleep(FCHART_DELAY_SEC)
    kosdaq, _ = fetch_fchart_ohlcv("KOSDAQ", count=420)

    flow_rows = load_latest_flow_list()
    flow_mkt_map = {}
    for r in flow_rows:
        if isinstance(r, dict):
            c = str(r.get("code") or r.get("itemCode") or "").strip().zfill(6)
            if c:
                flow_mkt_map[c] = r.get("market") or r.get("marketName") or r.get("marketCode") or ""

    high52_seeds = load_high52_seeds(flow_mkt_map)
    high52_codes = {s["code"] for s in high52_seeds}
    ctrl_seeds = load_control_seeds(flow_rows, exclude_codes=high52_codes)
    random.Random(42).shuffle(ctrl_seeds)

    print(f"[2/4] Pre-screening OHLCV (high52_seeds={len(high52_seeds)}, ctrl_pool={len(ctrl_seeds)})...")

    success_events = []
    s_drops = {}
    for seed in high52_seeds:
        chron, _ = fetch_fchart_ohlcv(seed["code"], count=FCHART_COUNT)
        ev, reason = evaluate_ohlcv_event(seed, chron, mode="high52")
        if ev is None:
            s_drops[reason] = s_drops.get(reason, 0) + 1
        else:
            success_events.append(ev)
        time.sleep(FCHART_DELAY_SEC)

    success_events.sort(key=lambda x: x["avgValT0Eok"], reverse=True)
    success_events = success_events[:MAX_SUCCESS_STOCKS]

    control_events = []
    c_drops = {}
    ctrl_screened = 0
    for seed in ctrl_seeds:
        if ctrl_screened >= MAX_CONTROL_SCREEN:
            break
        ctrl_screened += 1
        chron, _ = fetch_fchart_ohlcv(seed["code"], count=FCHART_COUNT)
        ev, reason = evaluate_ohlcv_event(seed, chron, mode="control")
        if ev is None:
            c_drops[reason] = c_drops.get(reason, 0) + 1
        else:
            control_events.append(ev)
        time.sleep(FCHART_DELAY_SEC)

    matched_controls = match_controls_to_success(success_events, control_events, MAX_CONTROL_STOCKS)
    print(
        f"      OHLCV screened | success={len(success_events)} (drops={s_drops}) | "
        f"control_valid={len(control_events)}/{ctrl_screened} -> matched={len(matched_controls)} (drops={c_drops})"
    )

    if not success_events or not matched_controls:
        print("[ERROR] Insufficient success or control candidates after OHLCV screening.")
        return

    print(f"[3/4] Collecting Naver daily investor flows around [T0-{PRE_BUF} .. T0+{POST_BUF}]...")
    dataset = []
    for ev in success_events + matched_controls:
        rec = attach_flow_window(ev)
        if rec is not None:
            dataset.append(rec)

    s_final = sum(1 for x in dataset if x["label"] == 1)
    c_final = sum(1 for x in dataset if x["label"] == 0)

    payload = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "config": {
            "fchartCount": FCHART_COUNT,
            "lookback52w": LOOKBACK_52W,
            "preBuf": PRE_BUF,
            "postBuf": POST_BUF,
            "minRecentVal20dEok": MIN_RECENT_VAL_20D_KRW / 1e8,
            "minT0Val20dEok": MIN_T0_VAL_20D_KRW / 1e8,
            "minSuccessRallyPct": MIN_SUCCESS_RALLY_PCT,
            "maxCtrlRallyPct": MAX_CTRL_RALLY_PCT,
        },
        "counts": {
            "high52Seeds": len(high52_seeds),
            "ctrlScreened": ctrl_screened,
            "successFinal": s_final,
            "controlFinal": c_final,
            "fetchStats": STATS,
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
        f"success={s_final}, control={c_final} | fetch={STATS}"
    )


if __name__ == "__main__":
    main()

