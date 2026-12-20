import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

HYPOTHESIS_REPORT_PATH = "data/low52_hypothesis_report.json"
LOW52_SIGNALS_PATH = "data/low52_signals.json"
LEDGER_PATH = "data/signal_ledger.json"
OUT_PATH = "data/deep_flow_picks.json"

KST = timezone(timedelta(hours=9))
MAX_CANDIDATES = 40
PAGES_PER_STOCK = 3                   # 1페이지=20거래일 -> 3페이지=약 60거래일
REQUEST_DELAY_SEC = 0.18
REQUEST_TIMEOUT_SEC = 10

MIN_AVG_VALUE_20D_KRW = 500_000_000   # 20일 평균 거래대금 최소 5억 원
MIN_REAL_BUY_KRW = 20_000_000         # 먼지 수급 제외: 일 순매수 2,000만 원 이상
MIN_REAL_BUY_VOL_RATIO = 0.01         # 또는 당일 거래량 1% 이상
DISCLOSURE_LOOKBACK_DAYS = 30
CLOSED_LOOP_MIN_TRADES = 60

DATE_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')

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
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}


def to_num(val, default=0.0):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def parse_int(text):
    cleaned = re.sub(r"[^\d\-]", "", str(text or ""))
    if not cleaned or cleaned == "-":
        return 0
    try:
        return int(cleaned)
    except ValueError:
        return 0


def parse_float_or_none(text):
    cleaned = re.sub(r"[^\d.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return None
    try:
        n = float(cleaned)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return json.loads(raw) if raw else default
    except (OSError, json.JSONDecodeError):
        return default


def fetch_url(url, referer="https://finance.naver.com/", encoding="cp949"):
    hdrs = dict(HEADERS)
    hdrs["Referer"] = referer
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            raw = resp.read()
        return raw.decode(encoding, errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return ""


class NaverFrgnTableParser(HTMLParser):
    """네이버 투자자별 매매동향(frgn.naver) table.type2 파서"""

    def __init__(self):
        super().__init__()
        self.table_depth = 0
        self.in_target_table = False
        self.in_tr = False
        self.in_td = False
        self.cur_cell = []
        self.cur_row = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "table":
            cls = attr_map.get("class", "")
            if not self.in_target_table and "type2" in cls.split():
                self.in_target_table = True
                self.table_depth = 1
            elif self.in_target_table:
                self.table_depth += 1
        elif self.in_target_table and tag == "tr":
            self.in_tr = True
            self.cur_row = []
        elif self.in_target_table and self.in_tr and tag == "td":
            self.in_td = True
            self.cur_cell = []

    def handle_endtag(self, tag):
        if not self.in_target_table:
            return
        if tag == "td" and self.in_td:
            self.in_td = False
            self.cur_row.append("".join(self.cur_cell).strip())
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if len(self.cur_row) == 9 and DATE_RE.match(self.cur_row[0]):
                self.rows.append(self.cur_row)
        elif tag == "table":
            self.table_depth -= 1
            if self.table_depth <= 0:
                self.in_target_table = False

    def handle_data(self, data):
        if self.in_td:
            self.cur_cell.append(data)


class NaverMainFinanceParser(HTMLParser):
    """네이버 main.naver의 wrap_company 배지 및 cop_analysis 재무표 파서"""

    def __init__(self):
        super().__init__()
        self.wrap_depth = 0
        self.company_texts = []

        self.cop_depth = 0
        self.in_tbody = False
        self.in_tr = False
        self.cell_tag = None
        self.cur_cell = []
        self.cur_th = ""
        self.cur_tds = []
        self.finance_rows = {}

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        cls_list = attr_map.get("class", "").split()

        if tag == "div":
            if self.wrap_depth > 0:
                self.wrap_depth += 1
            elif "wrap_company" in cls_list:
                self.wrap_depth = 1

            if self.cop_depth > 0:
                self.cop_depth += 1
            elif "cop_analysis" in cls_list:
                self.cop_depth = 1

        if self.wrap_depth > 0 and tag == "img":
            alt = attr_map.get("alt", "").strip()
            if alt:
                self.company_texts.append(alt)

        if self.cop_depth > 0:
            if tag == "tbody":
                self.in_tbody = True
            elif self.in_tbody and tag == "tr":
                self.in_tr = True
                self.cur_th = ""
                self.cur_tds = []
            elif self.in_tr and tag in ("th", "td"):
                self.cell_tag = tag
                self.cur_cell = []

    def handle_endtag(self, tag):
        if tag == "div":
            if self.wrap_depth > 0:
                self.wrap_depth -= 1
            if self.cop_depth > 0:
                self.cop_depth -= 1

        if self.cop_depth > 0:
            if tag == "tbody":
                self.in_tbody = False
            elif tag in ("th", "td") and self.cell_tag == tag:
                text = " ".join("".join(self.cur_cell).split())
                if tag == "th":
                    self.cur_th = text
                else:
                    self.cur_tds.append(text)
                self.cell_tag = None
            elif tag == "tr" and self.in_tr:
                self.in_tr = False
                if self.cur_th and self.cur_tds:
                    self.finance_rows[self.cur_th] = self.cur_tds

    def handle_data(self, data):
        if self.wrap_depth > 0:
            t = data.strip()
            if t:
                self.company_texts.append(t)
        if self.cell_tag:
            self.cur_cell.append(data)


class NaverNoticeParser(HTMLParser):
    """네이버 item/news_notice.naver 공시 목록 파서"""

    def __init__(self):
        super().__init__()
        self.in_tr = False
        self.cur_td_class = ""
        self.cur_cell = []
        self.cur_title = ""
        self.cur_date = ""
        self.notices = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "tr":
            self.in_tr = True
            self.cur_title = ""
            self.cur_date = ""
        elif self.in_tr and tag == "td":
            self.cur_td_class = attr_map.get("class", "")
            self.cur_cell = []

    def handle_endtag(self, tag):
        if tag == "td" and self.cur_td_class:
            txt = " ".join("".join(self.cur_cell).split())
            if "title" in self.cur_td_class:
                self.cur_title = txt
            elif "date" in self.cur_td_class:
                self.cur_date = txt
            self.cur_td_class = ""
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if self.cur_title and DATE_RE.match(self.cur_date):
                self.notices.append({"date": self.cur_date, "title": self.cur_title})

    def handle_data(self, data):
        if self.cur_td_class:
            self.cur_cell.append(data)


def fetch_index_series(symbol="KOSPI", count=70):
    """fchart XML에서 지수 일봉 수집 (1회 요청)"""
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    xml_text = fetch_url(url, encoding="utf-8")
    series = []
    for m in FCHART_ROW_RE.finditer(xml_text):
        d8, _, _, _, close_s, _ = m.groups()
        close_v = parse_float_or_none(close_s)
        if close_v is None or close_v <= 0:
            continue
        date_dot = f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}"
        series.append({"date": date_dot, "close": round(close_v, 2)})

    series.sort(key=lambda x: x["date"])
    for i, item in enumerate(series):
        if i > 0 and series[i - 1]["close"] > 0:
            item["changePct"] = round(((item["close"] - series[i - 1]["close"]) / series[i - 1]["close"]) * 100.0, 2)
        else:
            item["changePct"] = 0.0
    return series


def build_market_context():
    kospi = fetch_index_series("KOSPI", count=70)
    time.sleep(REQUEST_DELAY_SEC)
    kosdaq = fetch_index_series("KOSDAQ", count=70)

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
        regime = "BULLISH"
        max_new_entries = 5
    elif not ks_sum["aboveMa20"] and not kq_sum["aboveMa20"]:
        regime = "DEFENSIVE"
        max_new_entries = 3
    else:
        regime = "NEUTRAL"
        max_new_entries = 4

    return {
        "regime": regime,
        "recommendedMaxNewEntries": max_new_entries,
        "KOSPI": ks_sum,
        "KOSDAQ": kq_sum,
        "series": {
            "KOSPI": kospi[-60:],
            "KOSDAQ": kosdaq[-60:],
        },
        "byDate": {
            "KOSPI": {x["date"]: x for x in kospi},
            "KOSDAQ": {x["date"]: x for x in kosdaq},
        },
    }


def fetch_stock_daily_flows(code, max_pages=PAGES_PER_STOCK):
    by_date = {}
    for page in range(1, max_pages + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        html = fetch_url(url, referer=f"https://finance.naver.com/item/frgn.naver?code={code}")
        if not html:
            break
        parser = NaverFrgnTableParser()
        parser.feed(html)
        if not parser.rows:
            break
        added = 0
        for cells in parser.rows:
            close_p = parse_int(cells[1])
            vol = parse_int(cells[4])
            inst_qty = parse_int(cells[5])
            frgn_qty = parse_int(cells[6])
            if close_p <= 0 or cells[0] in by_date:
                continue
            by_date[cells[0]] = {
                "date": cells[0],
                "close": close_p,
                "changePct": parse_float_or_none(cells[3]) or 0.0,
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

    return sorted(by_date.values(), key=lambda x: x["date"])


def check_financial_and_disclosure_safety(code, now_kst):
    """네이버 main.naver 재무요약 + news_notice.naver 최근 30일 공시 지뢰 검사"""
    hard_reasons = []
    soft_warnings = []
    penalty = 0.0

    main_html = fetch_url(
        f"https://finance.naver.com/item/main.naver?code={code}",
        referer=f"https://finance.naver.com/item/main.naver?code={code}",
    )
    if main_html:
        mp = NaverMainFinanceParser()
        mp.feed(main_html)
        header_blob = " ".join(mp.company_texts)
        for tag in ("관리종목", "투자경고", "투자위험", "매매거래정지", "거래정지"):
            if tag in header_blob:
                hard_reasons.append(f"시장경보:{tag}")

        # cop_analysis: 보통 앞 4열이 연간 실적(최근 3개 확정 + 1개 추정), 뒤 6열이 분기 실적
        def find_row(keyword):
            for k, v in mp.finance_rows.items():
                if keyword in k:
                    return v
            return []

        op_row = find_row("영업이익")
        debt_row = find_row("부채비율")
        roe_row = find_row("ROE")
        pbr_row = find_row("PBR")

        # 연간 영업이익 3년 연속 적자 검사
        annual_ops = [parse_float_or_none(x) for x in op_row[:4]]
        valid_annual_ops = [x for x in annual_ops if x is not None]
        if len(valid_annual_ops) >= 3 and all(x < 0 for x in valid_annual_ops[-3:]):
            hard_reasons.append("3년연속영업적자")

        # 최근 분기 영업적자 (Soft)
        q_ops = [parse_float_or_none(x) for x in op_row[4:]]
        valid_q_ops = [x for x in q_ops if x is not None]
        if valid_q_ops and valid_q_ops[-1] < 0:
            soft_warnings.append("최근분기적자")
            penalty += 8.0

        # 자본잠식 / 고부채 적자 위험 검사
        debt_vals = [parse_float_or_none(x) for x in debt_row]
        valid_debts = [x for x in debt_vals if x is not None]
        if valid_debts:
            latest_debt = valid_debts[-1]
            if latest_debt < 0:
                hard_reasons.append("자본잠식(부채비율음수)")
            elif latest_debt >= 400.0 and valid_annual_ops and valid_annual_ops[-1] < 0:
                hard_reasons.append(f"고부채적자(부채{latest_debt:.0f}%)")

        # 저PBR + 마이너스 ROE 가치함정 주의 (Soft)
        valid_pbr = [parse_float_or_none(x) for x in pbr_row if parse_float_or_none(x) is not None]
        valid_roe = [parse_float_or_none(x) for x in roe_row if parse_float_or_none(x) is not None]
        if valid_pbr and valid_roe and 0 < valid_pbr[-1] < 0.3 and valid_roe[-1] < 0:
            soft_warnings.append("가치함정주의(저PBR적자)")
            penalty += 5.0

    time.sleep(REQUEST_DELAY_SEC)

    notice_html = fetch_url(
        f"https://finance.naver.com/item/news_notice.naver?code={code}&page=1",
        referer=f"https://finance.naver.com/item/news.naver?code={code}",
    )
    if notice_html:
        np = NaverNoticeParser()
        np.feed(notice_html)
        cutoff = now_kst.date() - timedelta(days=DISCLOSURE_LOOKBACK_DAYS)
        for item in np.notices[:15]:
            try:
                nd = datetime.strptime(item["date"], "%Y.%m.%d").date()
            except ValueError:
                continue
            if nd < cutoff:
                continue
            title = item["title"]
            for kw in DANGER_DISCLOSURE_KEYWORDS:
                if kw in title:
                    hard_reasons.append(f"최근공시:{kw}({item['date'][5:]})")
                    break
            if len(hard_reasons) >= 3:
                break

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


def load_closed_loop_weights():
    """Stage 4: 원장 CLOSED 거래 60건 이상 시 알파 기여도 기반 가중치 자동 조정"""
    default_w = {"rule": 42.0, "flow": 22.0, "rs": 16.0, "volSurge": 10.0, "downDay": 10.0}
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
        return max(-0.25, min(0.25, (high_avg - low_avg) / 20.0))

    raw = {
        "rule": default_w["rule"] * (1.0 + mean_alpha_edge("deltaDualIntensity")),
        "flow": default_w["flow"] * (1.0 + mean_alpha_edge("recent5dDualIntensity")),
        "rs": default_w["rs"] * (1.0 + mean_alpha_edge("rs20d")),
        "volSurge": default_w["volSurge"] * (1.0 + mean_alpha_edge("volSurgeRatio")),
        "downDay": default_w["downDay"],
    }
    scale = 100.0 / max(1.0, sum(raw.values()))
    tuned = {k: round(v * scale, 1) for k, v in raw.items()}
    return tuned, f"CLOSED_LOOP_ACTIVE({len(trades)}_closed)"


def analyze_stock_deep(cand, chron, active_rules, market_ctx, weights, now_kst):
    if len(chron) < 15:
        return None, "insufficient_days"

    recent5 = chron[-5:]
    recent10 = chron[-10:]
    recent20 = chron[-20:]

    zero_vol_5 = sum(1 for r in recent5 if r["volume"] <= 0)
    if recent5[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_or_zero_vol"

    avg_val_5d = sum(r["tradingValue"] for r in recent5) / len(recent5)
    avg_val_20d = sum(r["tradingValue"] for r in recent20) / len(recent20)
    if avg_val_20d < MIN_AVG_VALUE_20D_KRW:
        return None, "low_liquidity"
    vol_surge_ratio = round(avg_val_5d / avg_val_20d, 2) if avg_val_20d > 0 else 1.0

    # Stage 2: 유동성 통과 종목에 대해서만 재무·공시 지뢰 검사
    safety = check_financial_and_disclosure_safety(cand["code"], now_kst)
    if safety["hardDrop"]:
        return None, "minefield_drop"

    # 소속 시장 기준선 매칭 (RS 및 지수 하락일 버팀 수급)
    mkt_str = str(cand.get("market") or "")
    idx_key = "KOSDAQ" if ("닥" in mkt_str or "KOSDAQ" in mkt_str.upper()) else "KOSPI"
    idx_by_date = market_ctx["byDate"].get(idx_key) or {}
    idx_sum = market_ctx.get(idx_key) or {}

    latest = chron[-1]
    ret5d = round(((latest["close"] - chron[-6]["close"]) / chron[-6]["close"]) * 100.0, 2) if len(chron) >= 6 and chron[-6]["close"] > 0 else 0.0
    ret20d = round(((latest["close"] - recent20[0]["close"]) / recent20[0]["close"]) * 100.0, 2) if recent20[0]["close"] > 0 else 0.0

    rs5d = round(ret5d - to_num(idx_sum.get("ret5d"), 0.0), 2)
    rs20d = round(ret20d - to_num(idx_sum.get("ret20d"), 0.0), 2)

    down_days_10 = 0
    down_day_buy_hits = 0
    for r in recent10:
        idx_day = idx_by_date.get(r["date"])
        if idx_day and to_num(idx_day.get("changePct"), 0.0) <= -1.0:
            down_days_10 += 1
            if (r["foreignValue"] + r["instValue"]) >= MIN_REAL_BUY_KRW:
                down_day_buy_hits += 1

    # 60거래일 내 저점 기준 전/후 변곡 구간 설정
    low_idx = min(range(len(chron)), key=lambda i: chron[i]["close"])
    if low_idx >= 5 and (len(chron) - 1 - low_idx) >= 3:
        pre_slice = chron[low_idx - 5:low_idx]
        post_slice = chron[low_idx + 1:min(len(chron), low_idx + 7)]
        window_type = "low_turn"
    else:
        pre_slice = chron[-10:-5]
        post_slice = chron[-5:]
        window_type = "recent_turn"

    pre_stat = summarize_window(pre_slice)
    post_stat = summarize_window(post_slice)
    rec5_stat = summarize_window(recent5)
    rec20_stat = summarize_window(recent20)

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

    low_60d = chron[low_idx]["close"]
    pct_from_low60 = round(((latest["close"] - low_60d) / low_60d) * 100.0, 2) if low_60d > 0 else 0.0

    matched_rules = []
    w_sum = 0.0
    total_w = sum(max(0.05, to_num(r.get("auc"), 0.55) - 0.5) for r in active_rules) or 1.0
    for rule in active_rules:
        key = rule.get("key")
        if key not in metrics or rule.get("threshold") is None:
            continue
        thr = to_num(rule.get("threshold"), 0.0)
        direction = rule.get("direction", "higher")
        val = metrics[key]
        ok = (val >= thr) if direction == "higher" else (val <= thr)
        if ok:
            matched_rules.append(f"{rule.get('label', key)} {'≥' if direction == 'higher' else '≤'} {thr}")
            w_sum += max(0.05, to_num(rule.get("auc"), 0.55) - 0.5)

    # 종합 점수 산출 (가중치 합 100 + 역행 가점 - 과열/재무 감점)
    rule_part = (w_sum / total_w) * weights["rule"] if active_rules else weights["rule"] * 0.5
    flow_norm = max(0.0, min(1.0, (rec5_stat["dualIntensity"] + 1.0) / 8.0))
    flow_part = flow_norm * weights["flow"]

    rs_norm = max(0.0, min(1.0, ((rs5d * 0.6 + rs20d * 0.4) + 3.0) / 15.0))
    rs_part = rs_norm * weights["rs"]

    vol_norm = max(0.0, min(1.0, (vol_surge_ratio - 0.8) / 1.2))
    vol_part = vol_norm * weights["volSurge"]

    down_norm = (down_day_buy_hits / down_days_10) if down_days_10 > 0 else 0.35
    down_part = down_norm * weights["downDay"]

    divergence = ret5d < 0 and (rec5_stat["foreignValEok"] + rec5_stat["instValEok"]) > 0
    div_bonus = 6.0 if divergence else 0.0
    chase_penalty = max(0.0, (ret5d - 20.0) * 0.8) + max(0.0, (pct_from_low60 - 25.0) * 0.4)

    deep_score = round(
        max(0.0, min(100.0, rule_part + flow_part + rs_part + vol_part + down_part + div_bonus - chase_penalty - safety["penalty"])),
        1,
    )

    return {
        "code": cand["code"],
        "name": cand["name"],
        "market": cand.get("market", ""),
        "indexKey": idx_key,
        "price": latest["close"],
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
        "low60dDate": chron[low_idx]["date"],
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
        "safety": safety,
        "isDivergence": divergence,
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

    market_ctx = build_market_context()
    weights, tuning_status = load_closed_loop_weights()

    active_rules = [
        r for r in (report.get("activeRules") or [])
        if r.get("verdict") in ("ADOPT", "SUB") and r.get("threshold") is not None
    ]
    candidates = (report.get("matchedCandidates") or [])[:MAX_CANDIDATES]

    source_mode = "hypothesis_report"
    if not candidates:
        source_mode = "low52_fallback"
        raw_cands = [
            c for c in (low52.get("candidates") or [])
            if to_num(c.get("pctFromLow"), 999.0) <= 25.0
        ]
        raw_cands.sort(key=lambda x: to_num(x.get("score"), 0.0), reverse=True)
        candidates = [
            {
                "code": str(c.get("code") or "").zfill(6),
                "name": str(c.get("name") or ""),
                "market": str(c.get("market") or ""),
                "pctFromLow": to_num(c.get("pctFromLow"), 0.0),
            }
            for c in raw_cands[:MAX_CANDIDATES]
            if str(c.get("code") or "").zfill(6).isdigit()
        ]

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

    for cand in candidates:
        code = str(cand.get("code") or "").zfill(6)
        if not code.isdigit():
            continue
        chron = fetch_stock_daily_flows(code, max_pages=PAGES_PER_STOCK)
        result, reason = analyze_stock_deep(cand, chron, active_rules, market_ctx, weights, now_kst)
        if result is None:
            drop_counts[reason] = drop_counts.get(reason, 0) + 1
        else:
            picks.append(result)

    picks.sort(
        key=lambda x: (x["passCount"], x["deepScore"], x["rs5d"], x["recent5dDualIntensity"]),
        reverse=True,
    )

    payload = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "sourceMode": source_mode,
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
        "filters": {
            "maxCandidates": MAX_CANDIDATES,
            "pagesPerStock": PAGES_PER_STOCK,
            "minAvgValue20dEok": round(MIN_AVG_VALUE_20D_KRW / 1e8, 1),
            "minRealBuyMan": round(MIN_REAL_BUY_KRW / 1e4, 0),
            "minRealBuyVolRatioPct": round(MIN_REAL_BUY_VOL_RATIO * 100.0, 1),
            "disclosureLookbackDays": DISCLOSURE_LOOKBACK_DAYS,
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
        "picks": picks[:30],
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] {OUT_PATH} saved | regime={market_ctx['regime']} | tuning={tuning_status} | "
        f"crawled={len(candidates)}, passed={len(picks)}, dropped={drop_counts}"
    )


if __name__ == "__main__":
    main()
