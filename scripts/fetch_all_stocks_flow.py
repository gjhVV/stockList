import json
import os
import re
import time
from typing import Dict, List, Tuple

import pandas as pd
import requests

OUTPUT_PATH = os.path.join("data", "latest_flow.json")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://finance.naver.com/",
}


def _to_float(text: str, default: float = 0.0) -> float:
    cleaned = re.sub(r"[^0-9.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", "."):
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def _load_existing_enrichment() -> Dict[str, dict]:
    enrich: Dict[str, dict] = {}
    for path in ("data/low52_signals.json", "data/high52_backtest.json"):
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for key in ("candidates", "upperLimitSamples", "items", "similarStocks"):
            rows = data.get(key)
            if not isinstance(rows, list):
                continue
            for item in rows:
                if not isinstance(item, dict):
                    continue
                code = str(item.get("code", "")).strip().zfill(6)
                if not code or code == "000000":
                    continue
                ew = item.get("eventWindow") or {}
                cur = enrich.setdefault(code, {})
                cur["foreignStreak"] = max(
                    int(cur.get("foreignStreak", 0) or 0),
                    int(_to_float(item.get("foreignStreak", ew.get("preForeignBuyDays", 0)))),
                )
                cur["instStreak"] = max(
                    int(cur.get("instStreak", 0) or 0),
                    int(_to_float(item.get("instStreak", ew.get("preInstBuyDays", 0)))),
                )
                if not cur.get("sparkline") and isinstance(item.get("sparkline"), list):
                    cur["sparkline"] = item["sparkline"]
    return enrich


def _fetch_market_pages(sosok: int, market_label: str, market_code: str) -> List[dict]:
    session = requests.Session()
    session.headers.update(HEADERS)
    rows: List[dict] = []
    seen_codes = set()
    page = 1
    max_pages = 60

    while page <= max_pages:
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
        res = session.get(url, timeout=15)
        res.raise_for_status()
        res.encoding = "euc-kr"

        tables = pd.read_html(res.text)
        target = None
        for df in tables:
            if "종목명" in df.columns and "현재가" in df.columns:
                target = df
                break
        if target is None or target.empty:
            break

        page_added = 0
        for _, r in target.iterrows():
            name = str(r.get("종목명", "") or "").strip()
            if not name or name == "nan":
                continue

            # HTML에서 종목코드 추출
            code = ""
            m_iter = re.finditer(r'href="/item/main\.naver\?code=([0-9A-Za-z]{6})"', res.text)
            codes_in_page = [m.group(1) for m in m_iter]
            if page_added < len(codes_in_page):
                pass
            rows.append(
                {
                    "name": name,
                    "market": market_label,
                    "marketCode": market_code,
                    "price": _to_float(r.get("현재가", 0)),
                    "diff": _to_float(r.get("전일비", 0)),
                    "changePct": _to_float(r.get("등락률", 0)),
                    "marketValue": _to_float(r.get("시가총액", 0)),
                    "_raw_row": r,
                }
            )
            page_added += 1

        # 실제 링크 순서대로 코드 매핑
        ordered_codes: List[str] = []
        for c in re.findall(r'href="/item/main\.naver\?code=([0-9A-Za-z]{6})"', res.text):
            if c not in ordered_codes:
                ordered_codes.append(c)

        start_idx = len(rows) - page_added
        valid_page_rows = []
        for i in range(page_added):
            item = rows[start_idx + i]
            code = ordered_codes[i] if i < len(ordered_codes) else ""
            if not code or code in seen_codes:
                continue
            seen_codes.add(code)
            item.pop("_raw_row", None)
            item["code"] = code
            valid_page_rows.append(item)

        rows = rows[:start_idx] + valid_page_rows
        if len(valid_page_rows) == 0:
            break

        # 마지막 페이지 감지
        last_page_match = re.search(r'class="pgRR"[\s\S]*?page=(\d+)', res.text)
        if last_page_match:
            max_pages = min(max_pages, int(last_page_match.group(1)))

        page += 1
        time.sleep(0.15)

    return rows


def main() -> None:
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
    enrich = _load_existing_enrichment()

    kospi = _fetch_market_pages(0, "코스피", "KOSPI")
    kosdaq = _fetch_market_pages(1, "코스닥", "KOSDAQ")
    combined = kospi + kosdaq

    stocks = []
    for idx, item in enumerate(combined, start=1):
        code = item["code"]
        extra = enrich.get(code, {})
        stocks.append(
            {
                "rank": idx,
                "code": code,
                "name": item["name"],
                "market": item["market"],
                "marketCode": item["marketCode"],
                "price": item["price"],
                "diff": item["diff"],
                "changePct": item["changePct"],
                "marketValue": item["marketValue"],
                "foreignStreak": int(extra.get("foreignStreak", 0) or 0),
                "instStreak": int(extra.get("instStreak", 0) or 0),
                "indivStreak": 0,
                "foreign5d": 0.0,
                "inst5d": 0.0,
                "indiv5d": 0.0,
                "foreignNet": 0.0,
                "instNet": 0.0,
                "indivNet": 0.0,
                "sparkline": extra.get("sparkline", []),
                "scanned": True,
            }
        )

    payload = {
        "updatedAt": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S KST"),
        "count": len(stocks),
        "stocks": stocks,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    print(f"Saved {len(stocks)} stocks -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

