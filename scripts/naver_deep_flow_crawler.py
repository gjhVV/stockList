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
OUT_PATH = "data/deep_flow_picks.json"

KST = timezone(timedelta(hours=9))
MAX_CANDIDATES = 40
PAGES_PER_STOCK = 3          # 1페이지=20거래일 -> 3페이지=약 60거래일(3개월)
REQUEST_DELAY_SEC = 0.22
REQUEST_TIMEOUT_SEC = 10

MIN_AVG_VALUE_20D_KRW = 500_000_000   # 20일 평균 거래대금 최소 5억 원
MIN_REAL_BUY_KRW = 20_000_000         # '먼지 수급' 제외: 일 순매수 2,000만 원 이상
MIN_REAL_BUY_VOL_RATIO = 0.01         # 또는 당일 거래량의 1% 이상

DATE_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")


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


def parse_pct(text):
    cleaned = re.sub(r"[^\d.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", "."):
        return 0.0
    return to_num(cleaned, 0.0)


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return json.loads(raw) if raw else default
    except (OSError, json.JSONDecodeError):
        return default


class NaverFrgnTableParser(HTMLParser):
    """네이버 금융 투자자별 매매동향(frgn.naver) table.type2 파서"""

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


def fetch_naver_frgn_page(code, page):
    url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://finance.naver.com/item/frgn.naver?code={code}",
        "Accept-Language": "ko-KR,ko;q=0.9",
    }
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            raw = resp.read()
        html = raw.decode("cp949", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return []

    parser = NaverFrgnTableParser()
    parser.feed(html)
    parsed = []
    for cells in parser.rows:
        close_p = parse_int(cells[1])
        vol = parse_int(cells[4])
        inst_qty = parse_int(cells[5])
        frgn_qty = parse_int(cells[6])
        if close_p <= 0:
            continue
        parsed.append({
            "date": cells[0],
            "close": close_p,
            "changePct": parse_pct(cells[3]),
            "volume": vol,
            "tradingValue": close_p * vol,
            "instQty": inst_qty,
            "foreignQty": frgn_qty,
            "instValue": inst_qty * close_p,
            "foreignValue": frgn_qty * close_p,
        })
    return parsed


def fetch_stock_daily_flows(code, max_pages=PAGES_PER_STOCK):
    by_date = {}
    for page in range(1, max_pages + 1):
        rows = fetch_naver_frgn_page(code, page)
        if not rows:
            break
        added = 0
        for r in rows:
            if r["date"] not in by_date:
                by_date[r["date"]] = r
                added += 1
        if added == 0:
            break
        time.sleep(REQUEST_DELAY_SEC)

    chron = sorted(by_date.values(), key=lambda x: x["date"])
    return chron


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


def analyze_stock_deep(cand, chron, active_rules):
    if len(chron) < 15:
        return None, "insufficient_days"

    recent5 = chron[-5:]
    recent10 = chron[-10:]
    recent20 = chron[-20:]

    # 거래정지·유동성 극저 종목 차단
    zero_vol_5 = sum(1 for r in recent5 if r["volume"] <= 0)
    if recent5[-1]["volume"] <= 0 or zero_vol_5 >= 2:
        return None, "halted_or_zero_vol"

    avg_val_20d = sum(r["tradingValue"] for r in recent20) / len(recent20)
    if avg_val_20d < MIN_AVG_VALUE_20D_KRW:
        return None, "low_liquidity"

    # 60거래일 내 저점 기준 전/후 변곡 구간 설정 (저점 후 3일 미만이면 최근 5일 vs 직전 5일 전환으로 대체)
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

    latest = chron[-1]
    low_60d = chron[low_idx]["close"]
    pct_from_low60 = round(((latest["close"] - low_60d) / low_60d) * 100.0, 2) if low_60d > 0 else 0.0
    ret5d = round(((latest["close"] - chron[-6]["close"]) / chron[-6]["close"]) * 100.0, 2) if len(chron) >= 6 and chron[-6]["close"] > 0 else 0.0

    # 1단계 가설 검증에서 유효 판정된 규칙만 네이버 실데이터로 재채점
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

    rule_score = (w_sum / total_w) * 55.0 if active_rules else 30.0
    rec_flow_score = max(0.0, min(25.0, (rec5_stat["dualIntensity"] + 1.0) * 3.0))
    liq_bonus = 8.0 if avg_val_20d >= 2_000_000_000 else 3.0
    divergence = ret5d < 0 and (rec5_stat["foreignValEok"] + rec5_stat["instValEok"]) > 0
    div_bonus = 8.0 if divergence else 0.0
    chase_penalty = max(0.0, (ret5d - 20.0) * 0.8) + max(0.0, (pct_from_low60 - 25.0) * 0.4)

    deep_score = round(max(0.0, min(100.0, rule_score + rec_flow_score + liq_bonus + div_bonus - chase_penalty)), 1)

    return {
        "code": cand["code"],
        "name": cand["name"],
        "market": cand.get("market", ""),
        "price": latest["close"],
        "changePct": latest["changePct"],
        "ret5d": ret5d,
        "pctFromLow": cand.get("pctFromLow"),
        "pctFromLow60d": pct_from_low60,
        "low60dDate": chron[low_idx]["date"],
        "windowType": window_type,
        "avgTradingValue20dEok": round(avg_val_20d / 1e8, 1),
        "recent5dForeignEok": rec5_stat["foreignValEok"],
        "recent5dInstEok": rec5_stat["instValEok"],
        "recent5dDualIntensity": rec5_stat["dualIntensity"],
        "recent20dDualIntensity": rec20_stat["dualIntensity"],
        "recent5dRealBuyDays": {
            "foreign": rec5_stat["realForeignDays"],
            "inst": rec5_stat["realInstDays"],
        },
        "verifiedMetrics": metrics,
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

    active_rules = [
        r for r in (report.get("activeRules") or [])
        if r.get("verdict") in ("ADOPT", "SUB") and r.get("threshold") is not None
    ]
    candidates = (report.get("matchedCandidates") or [])[:MAX_CANDIDATES]

    # 가설 리포트가 아직 없거나 비어 있으면 low52_signals 상위 저점 후보로 안전 폴백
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

    drop_counts = {"insufficient_days": 0, "halted_or_zero_vol": 0, "low_liquidity": 0}
    picks = []

    for idx, cand in enumerate(candidates, 1):
        code = str(cand.get("code") or "").zfill(6)
        if not code.isdigit():
            continue
        chron = fetch_stock_daily_flows(code, max_pages=PAGES_PER_STOCK)
        result, reason = analyze_stock_deep(cand, chron, active_rules)
        if result is None:
            drop_counts[reason] = drop_counts.get(reason, 0) + 1
        else:
            picks.append(result)

    picks.sort(
        key=lambda x: (x["passCount"], x["deepScore"], x["recent5dDualIntensity"]),
        reverse=True,
    )

    payload = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "sourceMode": source_mode,
        "signalGrade": report.get("signalGrade", "UNKNOWN"),
        "filters": {
            "maxCandidates": MAX_CANDIDATES,
            "pagesPerStock": PAGES_PER_STOCK,
            "minAvgValue20dEok": round(MIN_AVG_VALUE_20D_KRW / 1e8, 1),
            "minRealBuyMan": round(MIN_REAL_BUY_KRW / 1e4, 0),
            "minRealBuyVolRatioPct": round(MIN_REAL_BUY_VOL_RATIO * 100.0, 1),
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
        f"[OK] {OUT_PATH} saved | crawled={len(candidates)}, passed={len(picks)}, "
        f"dropped={drop_counts}, rules={len(active_rules)}"
    )


if __name__ == "__main__":
    main()

