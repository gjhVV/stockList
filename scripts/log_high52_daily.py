import html as html_lib
import json
import os
import re
from datetime import datetime, timedelta, timezone

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HIGH52_BT_PATH = "data/high52_backtest.json"
HIGH52_SIG_PATH = "data/high52_signals.json"
HIGH52_PB_PATH = "data/high52_pullback.json"
LATEST_FLOW_PATHS = ("data/latest_flow.json", "data/flow_latest.json", "data/stocks_flow.json")
OUT_LOG_PATH = "data/high52_history_log.json"

KST = timezone(timedelta(hours=9))
MAX_LOG_TRADING_DAYS = 300
MAX_STOCK_RETENTION_DAYS = 400
CONNECT_TIMEOUT_SEC = 5
READ_TIMEOUT_SEC = 10

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|')
NAVER_LINK_RE = re.compile(r'href="/item/main\.(?:naver|nhn)\?code=(\d{6})"[^>]*>([^<]+)</a>', re.IGNORECASE)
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


def build_session():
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
    adapter = HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=retry)
    sess = requests.Session()
    sess.headers.update(HEADERS)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def decode_html(raw_bytes, default_enc="cp949"):
    head = raw_bytes[:1024].decode("ascii", errors="ignore").lower()
    enc = "utf-8" if "charset=utf-8" in head or 'charset="utf-8"' in head else default_enc
    return raw_bytes.decode(enc, errors="replace")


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


def fetch_latest_trading_date(sess, fallback_date):
    url = "https://fchart.stock.naver.com/sise.nhn?symbol=KOSPI&timeframe=day&count=5&requestType=0"
    try:
        with sess.get(url, headers={"Referer": "https://finance.naver.com/"}, timeout=(CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC)) as resp:
            if resp.status_code != 200:
                return fallback_date
            dates = FCHART_ROW_RE.findall(resp.content.decode("utf-8", errors="replace"))
            if dates:
                d8 = max(dates)
                return f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
    except (requests.RequestException, OSError):
        pass
    return fallback_date


def scrape_sise_high(sess):
    url = "https://finance.naver.com/sise/sise_high.naver"
    try:
        with sess.get(url, headers={"Referer": "https://finance.naver.com/sise/"}, timeout=(CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC)) as resp:
            if resp.status_code != 200:
                return []
            html_txt = decode_html(resp.content, default_enc="cp949")
    except (requests.RequestException, OSError):
        return []

    found = []
    seen = set()
    for code, raw_name in NAVER_LINK_RE.findall(html_txt):
        name = strip_html(raw_name)
        if code in seen or not name or is_excluded_stock(code, name):
            continue
        seen.add(code)
        found.append({"code": code, "name": name, "market": "", "src": "sise_high"})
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


def main():
    now_kst = datetime.now(KST)
    fallback_date = now_kst.strftime("%Y-%m-%d")
    mkt_map = load_market_map()

    with build_session() as sess:
        trading_date = fetch_latest_trading_date(sess, fallback_date)
        sise_rows = scrape_sise_high(sess)

    today_map = {}

    def add_item(raw, src_tag):
        code = str(raw.get("code") or raw.get("itemCode") or "").strip().zfill(6)
        name = str(raw.get("name") or raw.get("stockName") or "").strip()
        if not name or is_excluded_stock(code, name, raw):
            return
        mkt_raw = raw.get("market") or raw.get("marketName") or raw.get("marketCode") or mkt_map.get(code, "")
        market = normalize_market(mkt_raw)
        if code not in today_map:
            today_map[code] = {"code": code, "name": name, "market": market, "src": src_tag}
        elif not today_map[code]["market"] and market:
            today_map[code]["market"] = market

    for r in sise_rows:
        add_item(r, "sise_high")

    sig = load_json(HIGH52_SIG_PATH, {})
    for key in ("items", "leaders", "breakouts", "candidates"):
        for r in (sig.get(key) or []):
            if isinstance(r, dict):
                add_item(r, "high52_sig")

    bt = load_json(HIGH52_BT_PATH, {})
    for r in (bt.get("items") or []):
        if isinstance(r, dict):
            add_item(r, "high52_bt")

    pb = load_json(HIGH52_PB_PATH, {})
    for r in (pb.get("items") or []):
        if not isinstance(r, dict):
            continue
        dd = r.get("drawdownFromHigh240Pct")
        try:
            dd_val = float(dd) if dd is not None else -999.0
        except (TypeError, ValueError):
            dd_val = -999.0
        if dd_val >= -2.0:
            add_item(r, "high52_pb")

    log = load_json(OUT_LOG_PATH, {"byDate": {}, "stocks": {}})
    by_date = log.get("byDate") if isinstance(log.get("byDate"), dict) else {}
    stocks = log.get("stocks") if isinstance(log.get("stocks"), dict) else {}

    today_items = sorted(today_map.values(), key=lambda x: (x["src"], x["code"]))
    prev_entry = by_date.get(trading_date)
    prev_codes = {x.get("code") for x in (prev_entry or {}).get("items", []) if isinstance(x, dict)}

    by_date[trading_date] = {
        "siseHighCount": len(sise_rows),
        "totalUnique": len(today_items),
        "items": today_items,
    }

    # 날짜 키 상한 유지
    if len(by_date) > MAX_LOG_TRADING_DAYS:
        for old_d in sorted(by_date.keys())[:-MAX_LOG_TRADING_DAYS]:
            by_date.pop(old_d, None)

    for it in today_items:
        code = it["code"]
        cur = stocks.get(code)
        if not isinstance(cur, dict):
            stocks[code] = {
                "name": it["name"],
                "market": it["market"],
                "firstSeen": trading_date,
                "lastSeen": trading_date,
                "seenDays": 1,
                "sources": [it["src"]],
            }
        else:
            cur["name"] = it["name"] or cur.get("name", "")
            cur["market"] = it["market"] or cur.get("market", "KOSPI")
            cur["lastSeen"] = max(str(cur.get("lastSeen") or ""), trading_date)
            if trading_date not in (str(cur.get("firstSeen") or ""),) and code not in prev_codes:
                cur["seenDays"] = int(cur.get("seenDays", 0)) + 1
            srcs = set(cur.get("sources") or [])
            srcs.add(it["src"])
            cur["sources"] = sorted(srcs)

    # 오래된 미관측 종목 정리
    cutoff_str = (datetime.strptime(trading_date, "%Y-%m-%d").date() - timedelta(days=MAX_STOCK_RETENTION_DAYS)).strftime("%Y-%m-%d")
    stocks = {
        c: info for c, info in stocks.items()
        if isinstance(info, dict) and str(info.get("lastSeen") or "") >= cutoff_str
    }

    out = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "latestTradingDate": trading_date,
        "retentionTradingDays": MAX_LOG_TRADING_DAYS,
        "datesCount": len(by_date),
        "uniqueCodesCount": len(stocks),
        "byDate": dict(sorted(by_date.items())),
        "stocks": dict(sorted(stocks.items())),
    }

    os.makedirs(os.path.dirname(OUT_LOG_PATH), exist_ok=True)
    with open(OUT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = round(os.path.getsize(OUT_LOG_PATH) / 1024.0, 1)
    print(
        f"[HIGH52 LOG] date={trading_date} | sise_high={len(sise_rows)}, today_unique={len(today_items)} | "
        f"dates={len(by_date)}, total_codes={len(stocks)} | saved {OUT_LOG_PATH} ({size_kb} KB)"
    )


if __name__ == "__main__":
    main()
