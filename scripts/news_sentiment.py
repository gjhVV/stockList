"""
Free Naver Finance Stock News Sentiment & Event-Risk Filter
(Adapted from ZhuLinsen/daily_stock_analysis scheduled multi-signal briefing pattern).

Fetches recent Korean stock news headlines from Naver Finance's public mobile JSON API
for actionable candidates (A/B/top-C tiers) and live KIS holdings, classifies hard risk
events (capital increase, CB/BW, embezzlement, trading halt, earnings shock) vs positive
catalysts (major orders, turnaround, share buyback/cancellation) with negation guards,
and annotates data/low52_t0_similarity.json + data/news_sentiment_snapshot.json.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import html
import json
import os
import re

import requests

KST = timezone(timedelta(hours=9))

SIM_JSON = "data/low52_t0_similarity.json"
KIS_LEDGER_JSON = "data/kis_trade_ledger.json"
OUT_NEWS_JSON = "data/news_sentiment_snapshot.json"

NAVER_NEWS_URL = "https://m.stock.naver.com/api/news/stock/{code}?pageSize=8&page=1"

# Hard event-risk terms (pre-disclosure / sudden crash catalysts)
CRITICAL_RISK_TERMS = [
    "유상증자", "주주배정", "전환사채", "신주인수권부사채", "무상감자", "자본잠식",
    "상장폐지", "거래정지", "감사의견 거절", "감사의견 한정", "횡령", "배임",
    "압수수색", "불성실공시", "관리종목 지정", "어닝쇼크", "영업적자 전환",
    "적자전환", "적자 전환", "부도", "회생절차", "파산", "분식회계",
]

NEGATIVE_TERMS = [
    "실적 부진", "영업이익 급감", "적자 지속", "적자 확대", "목표가 하향",
    "블록딜", "오버행", "공매도 급증", "수주 취소", "리콜", "과징금",
    "소송 패소", "신용등급 하향", "하한가", "주가 급락", "우려 확산",
]

POSITIVE_CATALYST_TERMS = [
    "대형 수주", "공급계약", "공급 계약", "어닝서프라이즈", "흑자전환", "흑자 전환",
    "자사주 매입", "자사주 소각", "사상 최대", "최대 실적", "목표가 상향",
    "FDA 승인", "임상 성공", "신공장 증설", "배당 확대", "턴어라운드",
    "수주 잔고", "수주잔고", "호실적", "실적 개선", "신고가", "특허 취득",
]

# Relief/negation phrases that neutralize false-positive risk matches
RISK_RELIEF_TERMS = [
    "해소", "해제", "탈출", "무혐의", "철회", "반박", "사실무근", "축소", "완화", "벗어나",
]


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def parse_naver_datetime(raw_dt):
    s = re.sub(r"\D", "", str(raw_dt or ""))
    if len(s) >= 8:
        try:
            dt = datetime.strptime(s[:8], "%Y%m%d").replace(tzinfo=KST)
            return dt, dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None, ""


def classify_headlines(articles, now_kst=None, fresh_days=14):
    """Deterministically score a stock's recent headlines with negation and recency guards."""
    now = now_kst or datetime.now(KST)
    raw_score = 0.0
    critical_hits = []
    neg_hits = []
    pos_hits = []
    scored_headlines = []
    seen_titles = set()

    for art in (articles or []):
        title = html.unescape(str(art.get("title") or "")).strip()
        title = re.sub(r"\s+", " ", title)
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)

        dt_obj, dt_str = parse_naver_datetime(art.get("datetime"))
        age_days = (now.date() - dt_obj.date()).days if dt_obj else 0
        is_fresh = age_days <= fresh_days
        decay = 1.0 if is_fresh else 0.5

        has_relief = any(r in title for r in RISK_RELIEF_TERMS)
        crit_matched = [t for t in CRITICAL_RISK_TERMS if t in title]
        neg_matched = [t for t in NEGATIVE_TERMS if t in title]
        pos_matched = [t for t in POSITIVE_CATALYST_TERMS if t in title]

        polarity = "NEUTRAL"
        delta = 0.0
        if crit_matched and not has_relief:
            delta -= 45.0 * decay
            polarity = "CRITICAL_RISK" if is_fresh else "NEGATIVE"
            if is_fresh:
                critical_hits.append(crit_matched[0])
            else:
                neg_hits.append(crit_matched[0])
        elif neg_matched and not has_relief:
            delta -= 18.0 * decay
            polarity = "NEGATIVE"
            neg_hits.append(neg_matched[0])

        if pos_matched:
            delta += 22.0 * decay
            if polarity == "NEUTRAL":
                polarity = "POSITIVE"
            pos_hits.append(pos_matched[0])

        raw_score += delta
        scored_headlines.append({
            "title": title[:90],
            "date": dt_str,
            "office": str(art.get("officeName") or "")[:20],
            "polarity": polarity,
        })

    score = int(round(max(-100.0, min(100.0, raw_score))))
    risk_blocked = len(critical_hits) > 0
    if risk_blocked:
        grade = "CRITICAL_RISK"
    elif score <= -20:
        grade = "CAUTION"
    elif score >= 22 and len(pos_hits) >= 1:
        grade = "CATALYST"
    elif score >= 10:
        grade = "POSITIVE"
    else:
        grade = "NEUTRAL"

    # Prioritize critical/catalyst headlines first when displaying top 3
    prio = {"CRITICAL_RISK": 0, "POSITIVE": 1, "NEGATIVE": 2, "NEUTRAL": 3}
    scored_headlines.sort(key=lambda h: (prio.get(h["polarity"], 9), h["date"] == ""))

    return {
        "score": score,
        "grade": grade,
        "riskBlocked": risk_blocked,
        "criticalKeywords": sorted(set(critical_hits))[:3],
        "catalystKeywords": sorted(set(pos_hits))[:3],
        "articleCount": len(scored_headlines),
        "catalystCount": len(pos_hits),
        "riskCount": len(critical_hits) + len(neg_hits),
        "headlines": scored_headlines[:3],
    }


def fetch_stock_news(code, timeout=8):
    url = NAVER_NEWS_URL.format(code=code)
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        if not res.ok:
            return []
        data = res.json()
        if not isinstance(data, list):
            return []
        articles = []
        for cluster in data:
            if isinstance(cluster, dict):
                for it in (cluster.get("items") or []):
                    if isinstance(it, dict):
                        articles.append(it)
        return articles
    except Exception:
        return []


def select_target_codes(sim_data, kis_ledger):
    """Scan actionable A/B tiers, top 15 C_WATCH, and all live KIS holdings."""
    # shortcut: scans actionable/held subset (~35-50 stocks) rather than all 200 to keep CI under 5s; expand if full-universe news archive is needed.
    codes = []
    seen = set()

    def add(c):
        s = str(c or "").strip().upper()
        if s and s not in seen:
            seen.add(s)
            codes.append(s)

    for h in (kis_ledger or {}).get("liveHoldings") or []:
        add(h.get("code"))

    c_watch_added = 0
    for it in (sim_data or {}).get("items") or []:
        tier = str(it.get("tier") or "")
        if tier in ("A_DOUBLE_PASS", "B_PRICE_READY", "B_WAIT_PULLBACK"):
            add(it.get("code"))
        elif tier == "C_WATCH" and c_watch_added < 15:
            add(it.get("code"))
            c_watch_added += 1

    return codes


def main():
    now_kst = datetime.now(KST)
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    sim_data = load_json(SIM_JSON, {})
    kis_ledger = load_json(KIS_LEDGER_JSON, {})
    prev_snap = load_json(OUT_NEWS_JSON, {})

    codes = select_target_codes(sim_data, kis_ledger)
    if not codes:
        print("[NEWS SENTIMENT] No target codes to scan.")
        return

    by_code = {}
    fetched_ok = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_stock_news, c): c for c in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                arts = fut.result()
                if arts:
                    fetched_ok += 1
                by_code[code] = classify_headlines(arts, now_kst=now_kst)
            except Exception:
                by_code[code] = classify_headlines([], now_kst=now_kst)

    if fetched_ok == 0 and prev_snap.get("byCode"):
        print("[NEWS SENTIMENT] Remote news fetch unavailable; preserving previous snapshot.")
        return

    risk_blocked_cnt = sum(1 for v in by_code.values() if v.get("riskBlocked"))
    catalyst_cnt = sum(1 for v in by_code.values() if v.get("grade") == "CATALYST")

    payload = {
        "updatedAt": now_str,
        "source": "m.stock.naver.com/api/news/stock",
        "scannedCount": len(by_code),
        "fetchedWithNews": fetched_ok,
        "riskBlockedCount": risk_blocked_cnt,
        "catalystCount": catalyst_cnt,
        "byCode": by_code,
    }
    os.makedirs(os.path.dirname(OUT_NEWS_JSON), exist_ok=True)
    with open(OUT_NEWS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Non-destructively annotate Track A items
    if isinstance(sim_data.get("items"), list):
        for it in sim_data["items"]:
            code = str(it.get("code") or "").strip().upper()
            if code in by_code:
                it["newsSentiment"] = by_code[code]
        with open(SIM_JSON, "w", encoding="utf-8") as f:
            json.dump(sim_data, f, ensure_ascii=False, indent=2)

    print(
        f"[NEWS SENTIMENT] scanned={len(by_code)} withNews={fetched_ok} | "
        f"CRITICAL_RISK={risk_blocked_cnt} | CATALYST={catalyst_cnt}"
    )
    for code, ns in by_code.items():
        if ns.get("riskBlocked") or ns.get("grade") == "CATALYST":
            tag = "🚨RISK" if ns.get("riskBlocked") else "📰CATALYST"
            kws = ns.get("criticalKeywords") if ns.get("riskBlocked") else ns.get("catalystKeywords")
            print(f"  {tag} {code} score={ns['score']:+d} kw={','.join(kws)}")


if __name__ == "__main__":
    main()
