import html as html_lib
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

from quant_common import http_get, load_json, note_failure, save_json

HYPOTHESIS_REPORT_PATH = "data/low52_hypothesis_report.json"
LOW52_SIGNALS_PATH = "data/low52_signals.json"
HIGH52_BACKTEST_PATH = "data/high52_backtest.json"
HIGH52_SIGNALS_PATH = "data/high52_signals.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
LEDGER_PATH = "data/signal_ledger.json"
OUT_PATH = "data/deep_flow_picks.json"

KST = timezone(timedelta(hours=9))
MAX_CANDIDATES = 40
MAX_LEADERS = 24
MAX_PRECHECK_POOL = 180
TARGET_DAYS_CANDIDATE = 60
TARGET_DAYS_LEADER = 40
REQUEST_DELAY_SEC = 0.12
FETCH_WORKERS = 6  # same load as the liquidity precheck
REQUEST_TIMEOUT_SEC = 10

MIN_AVG_VALUE_20D_KRW = 500_000_000   # 최종 20일 평균 거래대금 최소 5억 원
PRE_MIN_VALUE_KRW = 500_000_000       # 사전 fchart 거래대금 컷오프 5억 원
MIN_REAL_BUY_KRW = 20_000_000         # 일 순매수 2,000만 원 이상
MIN_REAL_BUY_VOL_RATIO = 0.01         # 또는 당일 거래량 1% 이상
DISCLOSURE_LOOKBACK_DAYS = 30         # 최근 30일 위험공시 → hardDrop
OVERHANG_WARN_DAYS = 180              # 31~180일 오버행 공시 → softWarning(CAUTION)
LEADER_MIN_SURGE_5D_PCT = 8.0
CLOSED_LOOP_MIN_TRADES = 60

CODE_RE = re.compile(r"^[0-9A-Z]{6}$")
DATE_DOT_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")
FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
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
    "유상증자",
    "전환사채",
    "신주인수권부사채",
    "교환사채",
    "감자결정",
    "자본감소",
    "배임",
    "횡령",
    "불성실공시",
    "상장적격성",
    "회생절차",
    "매매거래정지",
    "관리종목지정",
    "공개매수",
    "주식교환",
    "간이주식교환",
    "상장폐지",
    "정리매매",
)
OVERHANG_KEYWORDS = ("유상증자", "전환사채", "신주인수권부사채", "교환사채", "감자결정", "자본감소")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}

FETCH_STATS = {"mobile_api": 0, "pc_html": 0, "failed": 0, "first_err": ""}
MINEFIELD_REASONS = {}
_stats_lock = threading.Lock()
EVENT_PINNED_COUNT = 0


def to_num(val, default=0.0):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def norm_code(raw):
    s = str(raw or "").strip().upper()
    if s.isdigit() and len(s) < 6:
        s = s.zfill(6)
    if CODE_RE.match(s) and sum(ch.isdigit() for ch in s) >= 4:
        return s
    return ""


def parse_int(text):
    if isinstance(text, (int, float)) and math.isfinite(text):
        return int(round(text))
    cleaned = re.sub(r"[^\d.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return 0
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return 0


def parse_float_or_none(text):
    if isinstance(text, (int, float)) and math.isfinite(text):
        return float(text)
    cleaned = re.sub(r"[^\d.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return None
    try:
        n = float(cleaned)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def normalize_date_dot(raw):
    m = DATE_ANY_RE.search(str(raw or ""))
    if not m:
        return ""
    return f"{m.group(1)}.{m.group(2)}.{m.group(3)}"


def strip_html(raw):
    return " ".join(html_lib.unescape(TAG_RE.sub(" ", raw or "")).split())


def load_latest_flow_map():
    for path in LATEST_FLOW_PATHS:
        data = load_json(path, None)
        if not data:
            continue
        rows = data if isinstance(data, list) else (data.get("stocks") or data.get("items") or data.get("data") or [])
        if not isinstance(rows, list) or not rows:
            continue
        updated_at = str(data.get("updatedAt") or "") if isinstance(data, dict) else ""
        raw_count = int(data.get("count") or len(rows)) if isinstance(data, dict) else len(rows)

        flow_map = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            code = norm_code(r.get("code") or r.get("itemCode") or r.get("ticker"))
            if not code:
                continue
            name = str(r.get("name") or r.get("stockName") or "").strip()
            if not name:
                continue

            price = to_num(r.get("price") or r.get("closePrice") or r.get("currentPrice") or r.get("close"), 0.0)
            raw_vol = r.get("volume", r.get("vol", r.get("tradingVolume", r.get("accVolume", r.get("trdVol")))))
            has_vol = raw_vol is not None and str(raw_vol).strip() != ""
            vol = to_num(raw_vol, -1.0) if has_vol else -1.0
            raw_tval = r.get("tradingValue", r.get("trading_value", r.get("avgTradingValue")))
            if raw_tval is not None and to_num(raw_tval, 0.0) > 0:
                est_val = to_num(raw_tval, 0.0)
            elif has_vol and vol >= 0 and price > 0:
                est_val = price * vol
            else:
                est_val = None

            raw_f5 = r.get("foreign5d")
            raw_i5 = r.get("inst5d")
            raw_p5 = r.get("indiv5d")
            f_5d = to_num(raw_f5 if raw_f5 is not None else r.get("foreignNet", r.get("foreign_net", 0.0)), 0.0)
            i_5d = to_num(raw_i5 if raw_i5 is not None else r.get("instNet", r.get("inst_net", 0.0)), 0.0)
            p_5d = to_num(raw_p5 if raw_p5 is not None else r.get("indivNet", 0.0), 0.0)

            f_streak = to_num(r.get("foreignStreak", r.get("foreign_streak", 0.0)), 0.0)
            i_streak = to_num(r.get("instStreak", r.get("inst_streak", 0.0)), 0.0)
            p_streak = to_num(r.get("indivStreak", r.get("indiv_streak", 0.0)), 0.0)
            mval_eok = to_num(r.get("marketValue"), 0.0)

            sp = [to_num(x, 0.0) for x in (r.get("sparkline") or []) if to_num(x, 0.0) > 0]
            ret1m = ((sp[-1] - sp[0]) / sp[0]) * 100.0 if len(sp) >= 5 and sp[0] > 0 else None

            mkt = str(r.get("marketCode") or r.get("market") or r.get("marketName") or "")
            if "KOSDAQ" in mkt.upper() or "닥" in mkt:
                mkt = "코스닥"
            elif mkt:
                mkt = "코스피"

            flow_map[code] = {
                "code": code,
                "name": name,
                "market": mkt,
                "price": price,
                "marketValueEok": mval_eok,
                "vol": vol,
                "hasVol": has_vol,
                "estTradingValue": est_val,
                "foreign5d": f_5d,
                "inst5d": i_5d,
                "indiv5d": p_5d,
                "dual5dValEst": (f_5d + i_5d) * price if price > 0 else 0.0,
                "foreignStreak": f_streak,
                "instStreak": i_streak,
                "indivStreak": p_streak,
                "ret1m": ret1m,
                "sparkline": sp,
                "raw": r,
            }
        return flow_map, updated_at, raw_count, path
    return {}, "", 0, ""


def fetch_text(url, referer="https://m.stock.naver.com/", encoding="utf-8"):
    hdrs = dict(HEADERS)
    hdrs["Referer"] = referer
    try:
        raw = http_get(url, headers=hdrs, timeout=REQUEST_TIMEOUT_SEC).content
        return raw.decode(encoding, errors="replace"), ""
    except requests.RequestException as exc:
        note_failure("naver page", exc)
        return "", type(exc).__name__


def fetch_json_api(url, referer="https://m.stock.naver.com/"):
    text, err = fetch_text(url, referer=referer, encoding="utf-8")
    if not text:
        return None, err
    try:
        return json.loads(text), ""
    except json.JSONDecodeError as e:
        return None, f"json_err:{e}"


def fetch_avg_val_20d_fchart(code):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=25&requestType=0"
    xml_text, _ = fetch_text(url, referer="https://finance.naver.com/", encoding="utf-8")
    if not xml_text:
        return None
    vals = []
    last_v = -1.0
    for m in FCHART_ROW_RE.finditer(xml_text):
        _, _, _, _, close_s, vol_s = m.groups()
        c = parse_float_or_none(close_s)
        v = parse_float_or_none(vol_s)
        if c is None or c <= 0 or v is None or v < 0:
            continue
        vals.append(c * v)
        last_v = v
    if len(vals) < 10:
        return None
    if last_v == 0:
        return 0.0
    recent = vals[-20:]
    return sum(recent) / len(recent)


def is_excluded_or_flat(raw, code_override=""):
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
    sp = [to_num(x, 0.0) for x in (raw.get("sparkline") or []) if to_num(x, 0.0) > 0]
    if len(sp) >= 5 and min(sp) == max(sp):
        return True
    return False


def is_event_pinned_series(rows):
    """공개매수·주식교환 등으로 최근 15거래일 종가 변동폭이 극단적으로 고정된 패턴 감지"""
    if len(rows) < 15:
        return False
    closes = [float(r["close"]) for r in rows[-15:] if r.get("close", 0) > 0]
    if len(closes) < 15:
        return False
    min_c, max_c = min(closes), max(closes)
    if min_c <= 0:
        return False
    band_pct = ((max_c - min_c) / min_c) * 100.0
    distinct_ratio = len({round(c, 1) for c in closes}) / len(closes)
    return band_pct <= 2.2 and distinct_ratio <= 0.6


def estimate_candidate_liquidity(raw, flow_info):
    if flow_info:
        if flow_info["hasVol"] and flow_info["vol"] == 0:
            return 0.0
        if flow_info["estTradingValue"] is not None:
            return flow_info["estTradingValue"]
    raw_tval = raw.get("avgTradingValue", raw.get("tradingValue", raw.get("avgValue20d")))
    if raw_tval is not None and to_num(raw_tval, 0.0) > 0:
        return to_num(raw_tval, 0.0)
    price = to_num(raw.get("price") or raw.get("close"), 0.0)
    vol = raw.get("volume", raw.get("vol"))
    if vol is not None and price > 0:
        return price * to_num(vol, 0.0)
    return None


def build_candidate_pool(report, low52, flow_map, max_candidates=MAX_CANDIDATES):
    low52_live = []
    low52_rest = []
    for c in (low52.get("candidates") or []):
        code = norm_code(c.get("code"))
        if not code or is_excluded_or_flat(c, code):
            continue
        pct_low = to_num(c.get("pctFromLow"), 999.0)
        if pct_low > 35.0:
            continue

        fi = flow_map.get(code)
        if fi and is_excluded_or_flat(fi["raw"], code):
            continue

        f_streak = fi["foreignStreak"] if fi else 0.0
        i_streak = fi["instStreak"] if fi else 0.0
        dual_val = fi["dual5dValEst"] if fi else 0.0
        live_buy = (dual_val > 0) or (f_streak >= 2) or (i_streak >= 2) or (f_streak >= 1 and i_streak >= 1 and dual_val >= 0)

        ew = c.get("eventWindow") or {}
        base_score = to_num(c.get("score"), 0.0)
        item = {
            "code": code,
            "name": str(c.get("name") or (fi["name"] if fi else "")),
            "market": str(c.get("market") or (fi["market"] if fi else "")),
            "pctFromLow": pct_low,
            "poolSource": "low52_live_flow" if live_buy else "low52_rest",
            "localLiq": estimate_candidate_liquidity(c, fi),
        }
        rank_tuple = (
            1 if (fi and fi["foreign5d"] > 0 and fi["inst5d"] > 0) else 0,
            f_streak + i_streak,
            dual_val / 1e8,
            to_num(ew.get("postDualIntensity"), 0.0),
            base_score,
            item,
        )
        if live_buy:
            low52_live.append(rank_tuple)
        else:
            low52_rest.append(rank_tuple)

    low52_live.sort(key=lambda x: x[:5], reverse=True)
    low52_rest.sort(key=lambda x: x[:5], reverse=True)

    pullbacks = []
    for code, fi in flow_map.items():
        if is_excluded_or_flat(fi["raw"], code):
            continue
        if fi["price"] < 1000:
            continue
        ret1m = fi["ret1m"]
        if ret1m is None or not (-20.0 <= ret1m <= 5.0):
            continue

        f_s, i_s = fi["foreignStreak"], fi["instStreak"]
        dual_val = fi["dual5dValEst"]
        both_buy = (fi["foreign5d"] > 0 and fi["inst5d"] > 0)
        strong_streak = (f_s >= 2 or i_s >= 2 or (f_s >= 1 and i_s >= 1))
        if not ((both_buy or strong_streak) and dual_val >= MIN_REAL_BUY_KRW):
            continue

        pullbacks.append((
            1 if both_buy else 0,
            f_s + i_s,
            dual_val / 1e8,
            -abs(ret1m + 3.0),
            {
                "code": code,
                "name": fi["name"],
                "market": fi["market"],
                "pctFromLow": None,
                "poolSource": "pullback_flow",
                "localLiq": fi["estTradingValue"],
            },
        ))
    pullbacks.sort(key=lambda x: x[:4], reverse=True)

    hyp_items = []
    for c in (report.get("matchedCandidates") or []):
        code = norm_code(c.get("code"))
        if not code or is_excluded_or_flat(c, code):
            continue
        fi = flow_map.get(code)
        hyp_items.append({
            "code": code,
            "name": str(c.get("name") or (fi["name"] if fi else "")),
            "market": str(c.get("market") or (fi["market"] if fi else "")),
            "pctFromLow": to_num(c.get("pctFromLow"), 0.0),
            "poolSource": "hypothesis",
            "localLiq": estimate_candidate_liquidity(c, fi),
        })

    to_check = []
    check_seen = set()
    for bucket, limit in (
        ([x[5] for x in low52_live], 70),
        ([x[4] for x in pullbacks], 60),
        (hyp_items, 30),
        ([x[5] for x in low52_rest], 20),
    ):
        cnt = 0
        for item in bucket:
            if cnt >= limit or len(to_check) >= MAX_PRECHECK_POOL:
                break
            code = item["code"]
            if code in check_seen:
                continue
            if item["localLiq"] is not None and item["localLiq"] < PRE_MIN_VALUE_KRW:
                continue
            check_seen.add(code)
            to_check.append(code)
            cnt += 1

    liq_cache = {}
    if to_check:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for code, avg_v in zip(to_check, ex.map(fetch_avg_val_20d_fchart, to_check)):
                liq_cache[code] = avg_v

    precheck_dropped = 0

    def is_liq_ok(item):
        nonlocal precheck_dropped
        if item["localLiq"] is not None and item["localLiq"] < PRE_MIN_VALUE_KRW:
            precheck_dropped += 1
            return False
        code = item["code"]
        if code in liq_cache and liq_cache[code] is not None:
            if liq_cache[code] < PRE_MIN_VALUE_KRW:
                precheck_dropped += 1
                return False
            return True
        return item["localLiq"] is None or item["localLiq"] >= PRE_MIN_VALUE_KRW

    pool = []
    seen = set()
    meta = {"low52_live_flow": 0, "pullback_flow": 0, "hypothesis": 0, "low52_rest": 0}

    for rec in low52_live:
        if meta["low52_live_flow"] >= 22 or len(pool) >= max_candidates:
            break
        item = rec[5]
        if item["code"] not in seen and item["code"] in liq_cache and is_liq_ok(item):
            seen.add(item["code"])
            pool.append({k: v for k, v in item.items() if k != "localLiq"})
            meta["low52_live_flow"] += 1

    pb_quota = 10 if meta["low52_live_flow"] >= 15 else 18
    for rec in pullbacks:
        if meta["pullback_flow"] >= pb_quota or len(pool) >= max_candidates:
            break
        item = rec[4]
        if item["code"] not in seen and item["code"] in liq_cache and is_liq_ok(item):
            seen.add(item["code"])
            pool.append({k: v for k, v in item.items() if k != "localLiq"})
            meta["pullback_flow"] += 1

    for item in hyp_items:
        if len(pool) >= max_candidates:
            break
        if item["code"] not in seen and item["code"] in liq_cache and is_liq_ok(item):
            seen.add(item["code"])
            pool.append({k: v for k, v in item.items() if k != "localLiq"})
            meta["hypothesis"] += 1

    if len(pool) < max_candidates:
        for rec in low52_rest:
            if len(pool) >= max_candidates:
                break
            item = rec[5]
            if item["code"] not in seen and item["code"] in liq_cache and is_liq_ok(item):
                seen.add(item["code"])
                pool.append({k: v for k, v in item.items() if k != "localLiq"})
                meta["low52_rest"] += 1

    precheck_stats = {"checked": len(to_check), "droppedLowLiq": precheck_dropped, "selected": len(pool)}
    return pool, meta, precheck_stats


def fetch_index_series(symbol="KOSPI", count=90):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    xml_text, _ = fetch_text(url, referer="https://finance.naver.com/", encoding="utf-8")
    series = []
    for m in FCHART_ROW_RE.finditer(xml_text):
        d8, _, _, _, close_s, _ = m.groups()
        close_v = parse_float_or_none(close_s)
        if close_v is None or close_v <= 0:
            continue
        series.append({"date": f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}", "close": round(close_v, 2)})

    series.sort(key=lambda x: x["date"])
    for i, item in enumerate(series):
        if i > 0 and series[i - 1]["close"] > 0:
            item["changePct"] = round(((item["close"] - series[i - 1]["close"]) / series[i - 1]["close"]) * 100.0, 2)
        else:
            item["changePct"] = 0.0
    return series


def build_market_context():
    kospi = fetch_index_series("KOSPI", count=90)
    time.sleep(REQUEST_DELAY_SEC)
    kosdaq = fetch_index_series("KOSDAQ", count=90)

    def summarize_idx(series):
        if len(series) < 20:
            return {"latestDate": "", "close": 0.0, "ma20": 0.0, "aboveMa20": True, "ret5d": 0.0, "ret20d": 0.0}
        latest = series[-1]
        ma20 = sum(x["close"] for x in series[-20:]) / 20.0
        ret5d = ((latest["close"] - series[-6]["close"]) / series[-6]["close"]) * 100.0 if len(series) >= 6 else 0.0
        ret20d = ((latest["close"] - series[-20]["close"]) / series[-20]["close"]) * 100.0
        return {
            "latestDate": latest["date"],
            "close": round(latest["close"], 2),
            "ma20": round(ma20, 2),
            "aboveMa20": latest["close"] >= ma20,
            "ret5d": round(ret5d, 2),
            "ret20d": round(ret20d, 2),
        }

    ks_sum = summarize_idx(kospi)
    kq_sum = summarize_idx(kosdaq)

    if ks_sum["aboveMa20"] and kq_sum["aboveMa20"]:
        regime, max_new_entries = "BULLISH", 5
    elif not ks_sum["aboveMa20"] and not kq_sum["aboveMa20"]:
        regime, max_new_entries = "DEFENSIVE", 3
    else:
        regime, max_new_entries = "NEUTRAL", 4

    return {
        "regime": regime,
        "recommendedMaxNewEntries": max_new_entries,
        "KOSPI": ks_sum,
        "KOSDAQ": kq_sum,
        "series": {"KOSPI": kospi[-60:], "KOSDAQ": kosdaq[-60:]},
        "fullSeries": {"KOSPI": kospi, "KOSDAQ": kosdaq},
        "byDate": {
            "KOSPI": {x["date"]: x for x in kospi},
            "KOSDAQ": {x["date"]: x for x in kosdaq},
        },
    }


def aligned_index_ret(idx_series, start_date, end_date):
    if not idx_series:
        return None
    end_c = None
    start_c = None
    for row in idx_series:
        d = row["date"]
        if d <= end_date:
            end_c = row["close"]
        if d <= start_date:
            start_c = row["close"]
    if start_c is None or end_c is None or start_c <= 0:
        return None
    return ((end_c - start_c) / start_c) * 100.0


def count_lag_trading_days(idx_series, stock_latest_date):
    if not idx_series or not stock_latest_date:
        return 0
    return sum(1 for r in idx_series if r["date"] > stock_latest_date)


def fetch_stock_daily_flows_mobile(code, target_days, now_kst):
    by_date = {}
    bizdate = now_kst.strftime("%Y%m%d")
    last_err = ""

    for attempt in range(4):
        if len(by_date) >= target_days:
            break
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={target_days}&bizdate={bizdate}"
        data, err = fetch_json_api(url, referer=f"https://m.stock.naver.com/domestic/stock/{code}/total")
        if data is None and attempt == 0:
            url2 = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={target_days}"
            data, err = fetch_json_api(url2, referer=f"https://m.stock.naver.com/domestic/stock/{code}/total")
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

            close_p = parse_int(row.get("closePrice"))
            vol = parse_int(row.get("accumulatedTradingVolume"))
            inst_qty = parse_int(row.get("organPureBuyQuant"))
            frgn_qty = parse_int(row.get("foreignerPureBuyQuant"))
            if close_p <= 0 or d_dot in by_date:
                continue

            chg_pct = parse_float_or_none(row.get("fluctuationsRatio"))
            by_date[d_dot] = {
                "date": d_dot,
                "close": close_p,
                "changePct": chg_pct,
                "volume": vol,
                "tradingValue": close_p * vol,
                "instQty": inst_qty,
                "foreignQty": frgn_qty,
                "instValue": inst_qty * close_p,
                "foreignValue": frgn_qty * close_p,
            }
            added += 1

        if added == 0 or not oldest_d8 or len(by_date) >= target_days:
            break
        try:
            prev_day = datetime.strptime(oldest_d8, "%Y%m%d").date() - timedelta(days=1)
            bizdate = prev_day.strftime("%Y%m%d")
        except ValueError:
            break
        time.sleep(REQUEST_DELAY_SEC)

    chron = sorted(by_date.values(), key=lambda x: x["date"])
    for i, r in enumerate(chron):
        if r["changePct"] is None:
            if i > 0 and chron[i - 1]["close"] > 0:
                r["changePct"] = round(((r["close"] - chron[i - 1]["close"]) / chron[i - 1]["close"]) * 100.0, 2)
            else:
                r["changePct"] = 0.0
    return chron, last_err


def fetch_stock_daily_flows_html_fallback(code, max_pages=3):
    by_date = {}
    last_err = ""
    for page in range(1, max_pages + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        html, err = fetch_text(url, referer=f"https://finance.naver.com/item/frgn.naver?code={code}", encoding="cp949")
        if err:
            last_err = err
        if not html:
            break

        added = 0
        for tr_inner in TR_RE.findall(html):
            tds = [strip_html(c) for c in TD_RE.findall(tr_inner)]
            if len(tds) < 7 or not DATE_DOT_RE.match(tds[0]):
                continue
            d_dot = tds[0]
            close_p = parse_int(tds[1])
            vol = parse_int(tds[4])
            inst_qty = parse_int(tds[5])
            frgn_qty = parse_int(tds[6])
            if close_p <= 0 or d_dot in by_date:
                continue
            by_date[d_dot] = {
                "date": d_dot,
                "close": close_p,
                "changePct": parse_float_or_none(tds[3]) or 0.0,
                "volume": vol,
                "tradingValue": close_p * vol,
                "instQty": inst_qty,
                "foreignQty": frgn_qty,
                "instValue": inst_qty * close_p,
                "foreignValue": frgn_qty * close_p,
            }
            added += 1
        if added == 0:
            break
        time.sleep(REQUEST_DELAY_SEC)

    return sorted(by_date.values(), key=lambda x: x["date"]), last_err


def fetch_stock_daily_flows(code, target_days, now_kst):
    chron, err1 = fetch_stock_daily_flows_mobile(code, target_days, now_kst)
    if len(chron) >= 15:
        with _stats_lock:
            FETCH_STATS["mobile_api"] += 1
        return chron

    max_pages = max(2, math.ceil(target_days / 20))
    chron_fb, err2 = fetch_stock_daily_flows_html_fallback(code, max_pages=max_pages)
    if len(chron_fb) >= 15:
        with _stats_lock:
            FETCH_STATS["pc_html"] += 1
        return chron_fb

    with _stats_lock:
        FETCH_STATS["failed"] += 1
        if not FETCH_STATS["first_err"]:
            FETCH_STATS["first_err"] = f"{code}:mobile({len(chron)},{err1})|html({len(chron_fb)},{err2})"
    return chron if len(chron) >= len(chron_fb) else chron_fb


def extract_finance_values(fin_json, keyword, exclude_consensus=True):
    if not isinstance(fin_json, dict):
        return []
    info = fin_json.get("financeInfo") or fin_json
    titles = info.get("trTitleList") or []
    rows = info.get("rowList") or []
    valid_keys = [
        t.get("key") for t in titles
        if t.get("key") and (not exclude_consensus or str(t.get("isConsensus", "N")).upper() != "Y")
    ]
    if not valid_keys:
        valid_keys = [t.get("key") for t in titles if t.get("key")]

    for row in rows:
        if keyword in str(row.get("title") or ""):
            cols = row.get("columns") or {}
            vals = []
            for k in valid_keys:
                cell = cols.get(k)
                raw_v = cell.get("value") if isinstance(cell, dict) else cell
                v = parse_float_or_none(raw_v)
                if v is not None:
                    vals.append(v)
            return vals
    return []


def check_financial_and_disclosure_safety(code, now_kst):
    hard_reasons = []
    soft_warnings = []
    penalty = 0.0
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"

    basic, _ = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/basic", referer=ref)
    if isinstance(basic, dict):
        stop_info = basic.get("tradeStopType")
        if isinstance(stop_info, dict):
            stop_name = str(stop_info.get("name") or "").upper()
            stop_text = str(stop_info.get("text") or "")
            is_normal_trading = ("TRADING" in stop_name) or ("운영" in stop_text)
            is_explicit_stop = (
                ("정지" in stop_text)
                or any(k in stop_name for k in ("STOP", "HALT", "SUSPEND"))
            )
            if is_explicit_stop and not is_normal_trading:
                hard_reasons.append(f"시장경보:{stop_text or stop_name}")

        for fld in ("stockStatus", "marketWarning", "investmentCaution", "warningText"):
            txt = str(basic.get(fld) or "")
            for tag in ("관리종목", "투자경고", "투자위험", "거래정지"):
                if tag in txt and f"시장경보:{tag}" not in hard_reasons:
                    hard_reasons.append(f"시장경보:{tag}")

    time.sleep(REQUEST_DELAY_SEC)

    annual, _ = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/finance/annual", referer=ref)
    if isinstance(annual, dict):
        op_annual = extract_finance_values(annual, "영업이익", exclude_consensus=True)
        debt_annual = extract_finance_values(annual, "부채비율", exclude_consensus=True)
        roe_annual = extract_finance_values(annual, "ROE", exclude_consensus=True)
        pbr_annual = extract_finance_values(annual, "PBR", exclude_consensus=True)

        if len(op_annual) >= 3 and all(x < 0 for x in op_annual[-3:]):
            hard_reasons.append("3년연속영업적자")

        if debt_annual:
            latest_debt = debt_annual[-1]
            if latest_debt < 0:
                hard_reasons.append("자본잠식(부채비율음수)")
            elif latest_debt >= 400.0 and op_annual and op_annual[-1] < 0:
                hard_reasons.append(f"고부채적자(부채{latest_debt:.0f}%)")

        if pbr_annual and roe_annual and 0 < pbr_annual[-1] < 0.3 and roe_annual[-1] < 0:
            soft_warnings.append("가치함정주의(저PBR적자)")
            penalty += 5.0

    quarter, _ = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/finance/quarter", referer=ref)
    if isinstance(quarter, dict):
        op_q = extract_finance_values(quarter, "영업이익", exclude_consensus=True)
        if op_q and op_q[-1] < 0:
            soft_warnings.append("최근분기적자")
            penalty += 8.0

    time.sleep(REQUEST_DELAY_SEC)

    hard_cutoff = now_kst.date() - timedelta(days=DISCLOSURE_LOOKBACK_DAYS)
    warn_cutoff = now_kst.date() - timedelta(days=OVERHANG_WARN_DAYS)
    disc_data, _ = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/disclosure?pageSize=40&page=1", referer=ref)
    notices = []
    if isinstance(disc_data, list):
        raw_list = disc_data
    elif isinstance(disc_data, dict):
        raw_list = disc_data.get("disclosures") or disc_data.get("items") or disc_data.get("result") or []
    else:
        raw_list = []

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("tit") or "").strip()
        d_dot = normalize_date_dot(item.get("datetime") or item.get("date") or item.get("regDate") or item.get("dt"))
        if title and d_dot:
            notices.append({"date": d_dot, "title": title})

    if not notices:
        n_html, _ = fetch_text(
            f"https://finance.naver.com/item/news_notice.naver?code={code}&page=1",
            referer=f"https://finance.naver.com/item/news.naver?code={code}",
            encoding="cp949",
        )
        for tr_inner in TR_RE.findall(n_html):
            tds = [strip_html(c) for c in TD_RE.findall(tr_inner)]
            if len(tds) >= 3:
                d_dot = normalize_date_dot(tds[-1])
                if d_dot and tds[0]:
                    notices.append({"date": d_dot, "title": tds[0]})

    seen_overhang = set()
    overhang_pen_added = False
    for item in notices[:40]:
        try:
            nd = datetime.strptime(item["date"], "%Y.%m.%d").date()
        except ValueError:
            continue
        if nd < warn_cutoff:
            continue
        if nd >= hard_cutoff:
            for kw in DANGER_DISCLOSURE_KEYWORDS:
                if kw in item["title"]:
                    hard_reasons.append(f"최근공시:{kw}({item['date'][5:]})")
                    break
        else:
            for kw in OVERHANG_KEYWORDS:
                if kw in item["title"] and kw not in seen_overhang:
                    seen_overhang.add(kw)
                    soft_warnings.append(f"오버행주의:{kw}({item['date'][5:]})")
                    if not overhang_pen_added:
                        penalty += 10.0
                        overhang_pen_added = True
                    break
        if len(hard_reasons) >= 3:
            break

    if hard_reasons:
        key = hard_reasons[0].split("(")[0]
        with _stats_lock:
            MINEFIELD_REASONS[key] = MINEFIELD_REASONS.get(key, 0) + 1

    return {
        "hardDrop": len(hard_reasons) > 0,
        "hardReasons": hard_reasons,
        "softWarnings": soft_warnings,
        "penalty": penalty,
        "grade": "DROP" if hard_reasons else ("CAUTION" if soft_warnings else "SAFE"),
    }


def is_real_buy_day(net_qty, net_val, volume):
    if net_qty <= 0 or volume <= 0:
        return False
    return (net_val >= MIN_REAL_BUY_KRW) or ((net_qty / volume) >= MIN_REAL_BUY_VOL_RATIO)


def detect_rebalance_spikes(rows, avg_val_20d):
    if avg_val_20d <= 0:
        return []
    spikes = []
    for r in rows:
        fv = r["foreignValue"]
        iv = r["instValue"]
        opp_cross = (fv * iv < 0) and (abs(fv) >= avg_val_20d * 0.75) and (abs(iv) >= avg_val_20d * 0.75)
        huge_gap = abs(fv - iv) >= avg_val_20d * 2.5
        if opp_cross or huge_gap:
            spikes.append(r["date"])
    return spikes


def summarize_window(window_rows):
    if not window_rows:
        return {
            "days": 0,
            "foreignRate": 0.0,
            "instRate": 0.0,
            "combinedRate": 0.0,
            "dualIntensity": 0.0,
            "foreignValEok": 0.0,
            "instValEok": 0.0,
            "realForeignDays": 0,
            "realInstDays": 0,
        }
    n = len(window_rows)
    real_f = sum(1 for r in window_rows if is_real_buy_day(r["foreignQty"], r["foreignValue"], r["volume"]))
    real_i = sum(1 for r in window_rows if is_real_buy_day(r["instQty"], r["instValue"], r["volume"]))
    f_val = sum(r["foreignValue"] for r in window_rows)
    i_val = sum(r["instValue"] for r in window_rows)
    tot_val = sum(r["tradingValue"] for r in window_rows)

    f_rate = (real_f / n) * 100.0
    i_rate = (real_i / n) * 100.0
    dual_int = ((f_val + i_val) / tot_val) * 100.0 if tot_val > 0 else 0.0

    return {
        "days": n,
        "foreignRate": round(f_rate, 2),
        "instRate": round(i_rate, 2),
        "combinedRate": round((f_rate + i_rate) / 2.0, 2),
        "dualIntensity": round(dual_int, 2),
        "foreignValEok": round(f_val / 1e8, 2),
        "instValEok": round(i_val / 1e8, 2),
        "realForeignDays": real_f,
        "realInstDays": real_i,
    }


def extract_10d_profile(slice10):
    if len(slice10) < 10:
        return None
    first5 = slice10[:5]
    last5 = slice10[5:]

    s10 = summarize_window(slice10)
    s_first5 = summarize_window(first5)
    s_last5 = summarize_window(last5)

    avg_v1 = sum(r["tradingValue"] for r in first5) / 5.0
    avg_v2 = sum(r["tradingValue"] for r in last5) / 5.0
    vol_ratio = clamp(avg_v2 / avg_v1, 0.3, 4.0) if avg_v1 > 0 else 1.0

    p0, p1 = slice10[0]["close"], slice10[-1]["close"]
    ret10 = clamp(((p1 - p0) / p0) * 100.0, -15.0, 25.0) if p0 > 0 else 0.0
    delta_int = clamp(s_last5["dualIntensity"] - s_first5["dualIntensity"], -25.0, 25.0)
    dual_int = clamp(s10["dualIntensity"], -20.0, 20.0)

    return {
        "vector": [
            s10["foreignRate"],
            s10["instRate"],
            dual_int,
            delta_int,
            vol_ratio,
            ret10,
        ],
        "realForeignDays10d": s10["realForeignDays"],
        "realInstDays10d": s10["realInstDays"],
        "foreignRate10d": s10["foreignRate"],
        "instRate10d": s10["instRate"],
        "dualIntensity10d": round(s10["dualIntensity"], 2),
        "last5DualIntensity": round(s_last5["dualIntensity"], 2),
        "deltaIntensity5v5": round(s_last5["dualIntensity"] - s_first5["dualIntensity"], 2),
        "volRatio5v5": round(vol_ratio, 2),
        "ret10d": round(ret10, 2),
    }


def build_leader_seed_list(high52_bt, high52_sig, low52, exclude_codes):
    pool = {}

    def add_item(raw, source_tag, priority):
        code = norm_code(raw.get("code"))
        if not code or code in exclude_codes or is_excluded_or_flat(raw, code):
            return
        sp = [to_num(x, 0.0) for x in (raw.get("sparkline") or []) if to_num(x, 0.0) > 0]
        ret20 = ((sp[-1] - sp[0]) / sp[0] * 100.0) if len(sp) >= 5 and sp[0] > 0 else to_num(raw.get("ret5d"), 0.0)
        score = priority + clamp(ret20, -20.0, 100.0) * 0.6 + clamp(to_num(raw.get("rallyPct"), 0.0), 0.0, 300.0) * 0.05
        prev = pool.get(code)
        if prev is None or score > prev["rankScore"]:
            pool[code] = {
                "code": code,
                "name": str(raw.get("name") or ""),
                "market": str(raw.get("market") or ""),
                "sourceTag": source_tag,
                "rankScore": round(score, 2),
            }

    for raw in (high52_bt.get("items") or []):
        add_item(raw, "high52", 40.0)
    for key in ("items", "leaders", "breakouts", "candidates"):
        for raw in (high52_sig.get(key) or []):
            add_item(raw, "high52", 35.0)
    for raw in (low52.get("upperLimitSamples") or []):
        add_item(raw, "upper1m", 28.0)
    for raw in (low52.get("candidates") or []):
        if to_num(raw.get("ret5d"), 0.0) >= 10.0:
            add_item(raw, "surge1m", 15.0)

    ranked = sorted(pool.values(), key=lambda x: x["rankScore"], reverse=True)
    return ranked[:MAX_LEADERS]


def analyze_leader_pre_breakout(seed, chron):
    if len(chron) < 18:
        return None, "insufficient_days"

    recent20 = chron[-20:]
    zero_vol_5 = sum(1 for r in chron[-5:] if r["volume"] <= 0)
    if chron[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_or_low_liq"

    avg_val_20d = sum(r["tradingValue"] for r in recent20) / len(recent20)
    if avg_val_20d < MIN_AVG_VALUE_20D_KRW:
        return None, "halted_or_low_liq"

    start_i = max(10, len(chron) - 22)
    end_i = len(chron) - 3
    if start_i > end_i:
        return None, "insufficient_days"

    best_t0 = -1
    best_surge = -999.0
    for idx in range(start_i, end_i + 1):
        h_end = min(len(chron) - 1, idx + 5)
        p0, p1 = chron[idx]["close"], chron[h_end]["close"]
        if p0 <= 0:
            continue
        surge = ((p1 - p0) / p0) * 100.0
        if surge > best_surge:
            best_surge = surge
            best_t0 = idx

    if best_t0 < 10 or best_surge < LEADER_MIN_SURGE_5D_PCT:
        return None, "no_breakout_surge"

    pre10 = chron[best_t0 - 10:best_t0]
    profile = extract_10d_profile(pre10)
    if not profile:
        return None, "insufficient_days"

    has_flow_backing = (
        (profile["dualIntensity10d"] > 0.0 or profile["last5DualIntensity"] > 0.0)
        and (profile["realForeignDays10d"] + profile["realInstDays10d"] >= 3)
    )
    if not has_flow_backing:
        return None, "no_flow_spike"

    return {
        "code": seed["code"],
        "name": seed["name"],
        "sourceTag": seed["sourceTag"],
        "breakoutDate": chron[best_t0]["date"],
        "surge5dPct": round(best_surge, 1),
        "avgValue20dEok": round(avg_val_20d / 1e8, 1),
        "profile": profile,
    }, "ok"


def compute_roc_auc(pos_scores, neg_scores):
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def apply_launch_fingerprint_scoring(leaders, picks, leader_drop_counts, crawled_leaders):
    feat_weights = [1.0, 1.0, 1.4, 1.3, 0.9, 0.8]
    w_total = sum(feat_weights)

    if len(leaders) < 3:
        for p in picks:
            p["launchSimPct"] = None
            p["baseDeepScore"] = p["deepScore"]
        return {
            "status": "INSUFFICIENT",
            "verdict": "REJECT",
            "blendWeightPct": 0,
            "looAuc": None,
            "counts": {
                "crawled": crawled_leaders,
                "qualified": len(leaders),
                **leader_drop_counts,
            },
            "avgProfile": None,
            "sampleLeaders": [],
        }

    leader_vecs = [l["profile"]["vector"] for l in leaders]
    cand_vecs = [p["launchProfile"]["vector"] for p in picks if p.get("launchProfile")]
    all_vecs = leader_vecs + cand_vecs
    dim = len(feat_weights)

    means = [sum(v[i] for v in all_vecs) / len(all_vecs) for i in range(dim)]
    stds = []
    for i in range(dim):
        var = sum((v[i] - means[i]) ** 2 for v in all_vecs) / max(1, len(all_vecs) - 1)
        sd = math.sqrt(var)
        stds.append(sd if sd > 1e-6 else 1.0)

    def std_vec(v):
        return [(v[i] - means[i]) / stds[i] for i in range(dim)]

    z_leaders = [std_vec(v) for v in leader_vecs]
    cent_all = [sum(z[i] for z in z_leaders) / len(z_leaders) for i in range(dim)]

    def sim_to_cent(z, cent):
        w_sq = sum(feat_weights[i] * ((z[i] - cent[i]) ** 2) for i in range(dim)) / w_total
        return round(100.0 * math.exp(-0.42 * math.sqrt(w_sq)), 1)

    leader_loo_sims = []
    for idx, z in enumerate(z_leaders):
        others = [z_leaders[j] for j in range(len(z_leaders)) if j != idx]
        cent_loo = [sum(o[i] for o in others) / len(others) for i in range(dim)]
        leader_loo_sims.append(sim_to_cent(z, cent_loo))

    cand_sims = []
    for p in picks:
        lp = p.get("launchProfile")
        if not lp:
            p["launchSimPct"] = None
            p["baseDeepScore"] = p["deepScore"]
            continue
        sim = sim_to_cent(std_vec(lp["vector"]), cent_all)
        p["launchSimPct"] = sim
        p["baseDeepScore"] = p["deepScore"]
        cand_sims.append(sim)

    loo_auc = round(compute_roc_auc(leader_loo_sims, cand_sims), 3) if len(cand_sims) >= 3 else 0.5
    if loo_auc >= 0.65 and len(leaders) >= 5:
        verdict, blend_w = "ADOPT", 0.20
    elif loo_auc >= 0.58 and len(leaders) >= 3:
        verdict, blend_w = "SUB", 0.10
    else:
        verdict, blend_w = "REJECT", 0.0

    for p in picks:
        if p.get("launchSimPct") is not None and blend_w > 0.0:
            p["deepScore"] = round(p["baseDeepScore"] * (1.0 - blend_w) + p["launchSimPct"] * blend_w, 1)

    n_l = len(leaders)
    avg_profile = {
        "realForeignDays10d": round(sum(l["profile"]["realForeignDays10d"] for l in leaders) / n_l, 1),
        "realInstDays10d": round(sum(l["profile"]["realInstDays10d"] for l in leaders) / n_l, 1),
        "dualIntensity10d": round(sum(l["profile"]["dualIntensity10d"] for l in leaders) / n_l, 2),
        "deltaIntensity5v5": round(sum(l["profile"]["deltaIntensity5v5"] for l in leaders) / n_l, 2),
        "volRatio5v5": round(sum(l["profile"]["volRatio5v5"] for l in leaders) / n_l, 2),
        "ret10d": round(sum(l["profile"]["ret10d"] for l in leaders) / n_l, 1),
    }

    sample_leaders = [
        {
            "code": l["code"],
            "name": l["name"],
            "breakoutDate": l["breakoutDate"],
            "surge5dPct": l["surge5dPct"],
            "preDualIntensity10d": l["profile"]["dualIntensity10d"],
            "preDelta5v5": l["profile"]["deltaIntensity5v5"],
        }
        for l in sorted(leaders, key=lambda x: x["surge5dPct"], reverse=True)[:8]
    ]

    return {
        "status": "READY",
        "verdict": verdict,
        "blendWeightPct": int(round(blend_w * 100)),
        "looAuc": loo_auc,
        "counts": {
            "crawled": crawled_leaders,
            "qualified": len(leaders),
            **leader_drop_counts,
        },
        "avgProfile": avg_profile,
        "sampleLeaders": sample_leaders,
    }


def load_closed_loop_weights():
    default_w = {"rule": 34.0, "flow": 28.0, "rs": 16.0, "volSurge": 12.0, "downDay": 10.0}
    ledger = load_json(LEDGER_PATH, {})
    trades = [t for t in (ledger.get("trades") or []) if t.get("status") == "CLOSED" and t.get("alphaPct") is not None]
    if len(trades) < CLOSED_LOOP_MIN_TRADES:
        return default_w, f"HEURISTIC_WAIT({len(trades)}/{CLOSED_LOOP_MIN_TRADES}_closed)"

    def mean_alpha_edge(metric_key):
        vals = [(to_num((t.get("entryMetrics") or {}).get(metric_key), 0.0), to_num(t.get("alphaPct"), 0.0)) for t in trades]
        vals.sort(key=lambda x: x[0])
        mid = len(vals) // 2
        low_avg = sum(a for _, a in vals[:mid]) / max(1, mid)
        high_avg = sum(a for _, a in vals[mid:]) / max(1, len(vals) - mid)
        return clamp((high_avg - low_avg) / 20.0, -0.25, 0.25)

    raw = {
        "rule": default_w["rule"] * (1.0 + mean_alpha_edge("deltaDualIntensity")),
        "flow": default_w["flow"] * (1.0 + mean_alpha_edge("recent5dDualIntensity")),
        "rs": default_w["rs"] * (1.0 + mean_alpha_edge("rs20d")),
        "volSurge": default_w["volSurge"] * (1.0 + mean_alpha_edge("volSurgeRatio")),
        "downDay": default_w["downDay"],
    }
    scale = 100.0 / max(1.0, sum(raw.values()))
    return {k: round(v * scale, 1) for k, v in raw.items()}, f"CLOSED_LOOP_ACTIVE({len(trades)}_closed)"


def analyze_stock_deep(cand, chron, active_rules, market_ctx, weights, now_kst):
    global EVENT_PINNED_COUNT
    if len(chron) < 15:
        return None, "insufficient_days"

    recent5 = chron[-5:]
    recent10 = chron[-10:]
    recent20 = chron[-20:]
    win60 = chron[-60:]

    zero_vol_5 = sum(1 for r in recent5 if r["volume"] <= 0)
    if recent5[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_or_zero_vol"

    avg_val_5d = sum(r["tradingValue"] for r in recent5) / len(recent5)
    avg_val_20d = sum(r["tradingValue"] for r in recent20) / len(recent20)
    if avg_val_20d < MIN_AVG_VALUE_20D_KRW:
        return None, "low_liquidity"
    vol_surge_ratio = round(avg_val_5d / avg_val_20d, 2) if avg_val_20d > 0 else 1.0

    event_pinned = is_event_pinned_series(chron)
    if event_pinned:
        with _stats_lock:
            EVENT_PINNED_COUNT += 1
            MINEFIELD_REASONS["이벤트가격고정"] = MINEFIELD_REASONS.get("이벤트가격고정", 0) + 1
        return None, "minefield_drop"

    safety = check_financial_and_disclosure_safety(cand["code"], now_kst)
    if safety["hardDrop"]:
        return None, "minefield_drop"

    mkt_str = str(cand.get("market") or "")
    idx_key = "KOSDAQ" if ("닥" in mkt_str or "KOSDAQ" in mkt_str.upper()) else "KOSPI"
    idx_by_date = market_ctx["byDate"].get(idx_key) or {}
    idx_series = market_ctx["fullSeries"].get(idx_key) or []
    idx_sum = market_ctx.get(idx_key) or {}

    latest = chron[-1]
    flow_latest_date = latest["date"]
    flow_lag_td = count_lag_trading_days(idx_series, flow_latest_date)

    ret5d = round(((latest["close"] - chron[-6]["close"]) / chron[-6]["close"]) * 100.0, 2) if len(chron) >= 6 and chron[-6]["close"] > 0 else 0.0
    ret20d = round(((latest["close"] - recent20[0]["close"]) / recent20[0]["close"]) * 100.0, 2) if recent20[0]["close"] > 0 else 0.0

    idx_ret5d = aligned_index_ret(idx_series, chron[-6]["date"], flow_latest_date) if len(chron) >= 6 else None
    idx_ret20d = aligned_index_ret(idx_series, recent20[0]["date"], flow_latest_date)
    if idx_ret5d is None:
        idx_ret5d = to_num(idx_sum.get("ret5d"), 0.0)
    if idx_ret20d is None:
        idx_ret20d = to_num(idx_sum.get("ret20d"), 0.0)

    rs5d = round(ret5d - idx_ret5d, 2)
    rs20d = round(ret20d - idx_ret20d, 2)

    down_days_10 = 0
    down_day_buy_hits = 0
    for r in recent10:
        idx_day = idx_by_date.get(r["date"])
        if idx_day and to_num(idx_day.get("changePct"), 0.0) <= -1.0:
            down_days_10 += 1
            if (r["foreignValue"] + r["instValue"]) >= MIN_REAL_BUY_KRW:
                down_day_buy_hits += 1

    rebalance_spikes = detect_rebalance_spikes(recent10, avg_val_20d)

    low_idx_60 = min(range(len(win60)), key=lambda i: win60[i]["close"])
    low_60d = win60[low_idx_60]["close"]
    low_60d_date = win60[low_idx_60]["date"]
    pct_from_low60 = round(((latest["close"] - low_60d) / low_60d) * 100.0, 2) if low_60d > 0 else 0.0

    if low_idx_60 >= 5 and (len(win60) - 1 - low_idx_60) >= 3:
        pre_slice = win60[low_idx_60 - 5:low_idx_60]
        post_slice = win60[low_idx_60 + 1:min(len(win60), low_idx_60 + 7)]
        window_type = "low_turn"
    else:
        pre_slice = chron[-10:-5]
        post_slice = chron[-5:]
        window_type = "recent_turn"

    pre_stat = summarize_window(pre_slice)
    post_stat = summarize_window(post_slice)
    rec5_stat = summarize_window(recent5)
    rec20_stat = summarize_window(recent20)
    launch_profile = extract_10d_profile(recent10)

    metrics = {
        "preForeignRate": pre_stat["foreignRate"],
        "preInstRate": pre_stat["instRate"],
        "preCombinedRate": pre_stat["combinedRate"],
        "preDualIntensity": pre_stat["dualIntensity"],
        "postForeignRate": post_stat["foreignRate"],
        "postInstRate": post_stat["instRate"],
        "postCombinedRate": post_stat["combinedRate"],
        "postDualIntensity": post_stat["dualIntensity"],
        "deltaForeignRate": round(post_stat["foreignRate"] - pre_stat["foreignRate"], 2),
        "deltaInstRate": round(post_stat["instRate"] - pre_stat["instRate"], 2),
        "deltaDualIntensity": round(post_stat["dualIntensity"] - pre_stat["dualIntensity"], 2),
    }

    matched_rules = []
    w_sum = 0.0
    total_w = sum(max(0.05, to_num(r.get("auc"), 0.55) - 0.5) for r in active_rules) or 1.0
    for rule in active_rules:
        key = rule.get("key")
        if key not in metrics or rule.get("threshold") is None:
            continue
        thr = to_num(rule.get("threshold"), 0.0)
        val = metrics[key]
        if val >= thr:
            matched_rules.append(f"{rule.get('label', key)} ≥ {thr}")
            w_sum += max(0.05, to_num(rule.get("auc"), 0.55) - 0.5)

    rule_part = (w_sum / total_w) * weights["rule"] if active_rules else weights["rule"] * 0.5
    blended_flow_int = rec5_stat["dualIntensity"] * 0.65 + rec20_stat["dualIntensity"] * 0.35
    flow_part = clamp((blended_flow_int + 1.5) / 8.5, 0.0, 1.0) * weights["flow"]
    rs_part = clamp(((rs5d * 0.6 + rs20d * 0.4) + 6.0) / 16.0, 0.0, 1.0) * weights["rs"]
    vol_part = clamp((vol_surge_ratio - 0.7) / 1.3, 0.0, 1.0) * weights["volSurge"]

    if down_days_10 > 0:
        down_norm = down_day_buy_hits / down_days_10
    else:
        down_norm = clamp((rec5_stat["realForeignDays"] + rec5_stat["realInstDays"]) / 8.0, 0.0, 1.0)
    down_part = down_norm * weights["downDay"]

    divergence = ret5d < 0 and (rec5_stat["foreignValEok"] + rec5_stat["instValEok"]) > 0
    div_bonus = 6.0 if divergence else 0.0
    chase_penalty = max(0.0, (ret5d - 20.0) * 0.8) + max(0.0, (pct_from_low60 - 25.0) * 0.4)
    flow_dump_penalty = 0.0
    if rec5_stat["dualIntensity"] < -5.0:
        flow_dump_penalty += min(15.0, abs(rec5_stat["dualIntensity"] + 5.0) * 0.8)
    if ret5d <= -12.0 and (rec5_stat["foreignValEok"] + rec5_stat["instValEok"]) < 0:
        flow_dump_penalty += 8.0

    deep_score = round(
        clamp(
            rule_part + flow_part + rs_part + vol_part + down_part + div_bonus
            - chase_penalty - flow_dump_penalty - safety["penalty"],
            0.0,
            100.0,
        ),
        1,
    )

    return {
        "code": cand["code"],
        "name": cand["name"],
        "market": cand.get("market", ""),
        "poolSource": cand.get("poolSource", "hypothesis"),
        "indexKey": idx_key,
        "price": latest["close"],
        "flowLatestDate": flow_latest_date,
        "flowLagTradingDays": flow_lag_td,
        "rebalanceSpikeDates": rebalance_spikes,
        "rebalanceFlag": bool(rebalance_spikes),
        "eventPinned": event_pinned,
        "changePct": latest["changePct"],
        "ret5d": ret5d,
        "ret20d": ret20d,
        "rs5d": rs5d,
        "rs20d": rs20d,
        "downDayBuyHits": down_day_buy_hits,
        "downDays10": down_days_10,
        "pctFromLow": cand.get("pctFromLow"),
        "pctFromLow60d": pct_from_low60,
        "low60dPrice": low_60d,
        "low60dDate": low_60d_date,
        "windowType": window_type,
        "avgTradingValue20dEok": round(avg_val_20d / 1e8, 1),
        "volSurgeRatio": vol_surge_ratio,
        "recent5dForeignEok": rec5_stat["foreignValEok"],
        "recent5dInstEok": rec5_stat["instValEok"],
        "recent5dDualIntensity": rec5_stat["dualIntensity"],
        "recent20dDualIntensity": rec20_stat["dualIntensity"],
        "recent5dRealBuyDays": {
            "foreign": rec5_stat["realForeignDays"],
            "inst": rec5_stat["realInstDays"],
        },
        "verifiedMetrics": metrics,
        "launchProfile": launch_profile,
        "safety": safety,
        "isDivergence": divergence,
        "flowDumpPenalty": round(flow_dump_penalty, 1),
        "passCount": len(matched_rules),
        "ruleCount": len(active_rules),
        "matchedActiveRules": matched_rules,
        "deepScore": deep_score,
        "sparkline": [r["close"] for r in recent20],
        "recentDailyFlows": [
            {
                "date": r["date"],
                "close": r["close"],
                "foreignEok": round(r["foreignValue"] / 1e8, 2),
                "instEok": round(r["instValue"] / 1e8, 2),
            }
            for r in recent10
        ],
    }, "ok"


def main():
    now_kst = datetime.now(KST)
    report = load_json(HYPOTHESIS_REPORT_PATH, {})
    low52 = load_json(LOW52_SIGNALS_PATH, {})
    high52_bt = load_json(HIGH52_BACKTEST_PATH, {})
    high52_sig = load_json(HIGH52_SIGNALS_PATH, {})
    flow_map, latest_flow_updated_at, latest_flow_raw_count, latest_flow_path = load_latest_flow_map()

    market_ctx = build_market_context()
    weights, tuning_status = load_closed_loop_weights()

    raw_active = [
        r for r in (report.get("activeRules") or [])
        if r.get("verdict") in ("ADOPT", "SUB") and r.get("threshold") is not None
    ]
    active_rules = [r for r in raw_active if r.get("direction", "higher") == "higher"]
    ignored_lower_rules = len(raw_active) - len(active_rules)

    candidates, pool_meta, precheck_stats = build_candidate_pool(report, low52, flow_map, max_candidates=MAX_CANDIDATES)
    source_mode = "latest_flow_joined_hybrid" if flow_map else "hybrid_low52_and_report"

    if not candidates:
        print("[SKIP] No candidates available for Naver deep flow crawling.")
        return

    drop_counts = {
        "insufficient_days": 0,
        "halted_or_zero_vol": 0,
        "low_liquidity": 0,
        "minefield_drop": 0,
    }
    picks = []
    cand_codes = set()

    def analyze_candidate(cand):
        chron = fetch_stock_daily_flows(cand["code"], TARGET_DAYS_CANDIDATE, now_kst)
        return analyze_stock_deep(cand, chron, active_rules, market_ctx, weights, now_kst)

    # map() keeps the input order, so ties sort the same way as in a serial run.
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
        for cand, (result, reason) in zip(candidates, ex.map(analyze_candidate, candidates)):
            cand_codes.add(cand["code"])
            if result is None:
                drop_counts[reason] = drop_counts.get(reason, 0) + 1
            else:
                picks.append(result)

    leader_seeds = build_leader_seed_list(high52_bt, high52_sig, low52, exclude_codes=cand_codes)
    leader_drops = {
        "insufficient_days": 0,
        "halted_or_low_liq": 0,
        "no_breakout_surge": 0,
        "no_flow_spike": 0,
    }
    qualified_leaders = []
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as ex:
        leader_flows = list(ex.map(lambda s: fetch_stock_daily_flows(s["code"], TARGET_DAYS_LEADER, now_kst), leader_seeds))
    for seed, chron in zip(leader_seeds, leader_flows):
        l_rec, reason = analyze_leader_pre_breakout(seed, chron)
        if l_rec is None:
            leader_drops[reason] = leader_drops.get(reason, 0) + 1
        else:
            qualified_leaders.append(l_rec)

    launch_benchmark = apply_launch_fingerprint_scoring(
        qualified_leaders, picks, leader_drops, len(leader_seeds)
    )

    for p in picks:
        if isinstance(p.get("launchProfile"), dict):
            p["launchProfile"].pop("vector", None)

    picks.sort(
        key=lambda x: (x["deepScore"], to_num(x.get("launchSimPct"), 0.0), x["recent5dDualIntensity"], x["rs5d"]),
        reverse=True,
    )

    flow_max_date = max((p.get("flowLatestDate") or "" for p in picks), default="")
    payload = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "sourceMode": source_mode,
        "latestFlowSource": latest_flow_path,
        "latestFlowUpdatedAt": latest_flow_updated_at,
        "latestFlowRawCount": latest_flow_raw_count,
        "latestFlowCount": len(flow_map),
        "flowAlignedMaxDate": flow_max_date,
        "indexLatestDate": market_ctx["KOSPI"].get("latestDate", ""),
        "eventPinnedDroppedCount": EVENT_PINNED_COUNT,
        "precheck": precheck_stats,
        "poolMeta": pool_meta,
        "signalGrade": report.get("signalGrade", "UNKNOWN"),
        "tuningStatus": tuning_status,
        "weights": weights,
        "marketContext": {
            "regime": market_ctx["regime"],
            "recommendedMaxNewEntries": market_ctx["recommendedMaxNewEntries"],
            "KOSPI": market_ctx["KOSPI"],
            "KOSDAQ": market_ctx["KOSDAQ"],
            "series": market_ctx["series"],
        },
        "launchBenchmark": launch_benchmark,
        "filters": {
            "maxCandidates": MAX_CANDIDATES,
            "maxLeaders": MAX_LEADERS,
            "targetDays": TARGET_DAYS_CANDIDATE,
            "minAvgValue20dEok": round(MIN_AVG_VALUE_20D_KRW / 1e8, 1),
            "preMinValueEok": round(PRE_MIN_VALUE_KRW / 1e8, 1),
            "minRealBuyMan": round(MIN_REAL_BUY_KRW / 1e4, 0),
            "minRealBuyVolRatioPct": round(MIN_REAL_BUY_VOL_RATIO * 100.0, 1),
            "disclosureLookbackDays": DISCLOSURE_LOOKBACK_DAYS,
            "overhangWarnDays": OVERHANG_WARN_DAYS,
            "ignoredLowerRules": ignored_lower_rules,
        },
        "validatedRulesUsed": [
            {
                "key": r.get("key"),
                "label": r.get("label"),
                "direction": r.get("direction"),
                "threshold": r.get("threshold"),
                "auc": r.get("auc"),
                "verdict": r.get("verdict"),
            }
            for r in active_rules
        ],
        "counts": {
            "crawled": len(candidates),
            "passed": len(picks),
            **drop_counts,
        },
        "minefieldReasons": MINEFIELD_REASONS,
        "picks": picks[:30],
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    save_json(OUT_PATH, payload)

    print(
        f"[OK] {OUT_PATH} saved | regime={market_ctx['regime']} | flowMap={len(flow_map)}/{latest_flow_raw_count} | "
        f"precheck={precheck_stats} | pool={pool_meta} | eventPinnedDrop={EVENT_PINNED_COUNT} | "
        f"flowDate={flow_max_date} | idxDate={payload['indexLatestDate']} | "
        f"launchBench={launch_benchmark['verdict']}(AUC={launch_benchmark['looAuc']}, "
        f"qual={len(qualified_leaders)}/{len(leader_seeds)}) | "
        f"passed={len(picks)}/{len(candidates)}, dropped={drop_counts}, minefields={MINEFIELD_REASONS}"
    )


if __name__ == "__main__":
    main()
