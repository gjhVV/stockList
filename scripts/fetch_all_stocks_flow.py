import json
import os
import re
import time
from typing import Dict, List

import pandas as pd
import requests

OUTPUT_PATH = os.path.join("data", "latest_flow.json")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Referer": "https://m.stock.naver.com/",
    "Accept": "application/json, text/plain, */*",
}


def _to_float(value, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return default if pd.isna(value) else float(value)
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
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
                cur = enrich.setdefault(
                    code,
                    {
                        "name": str(item.get("name", "")).strip(),
                        "market": str(item.get("market", "KOSPI")).strip(),
                        "price": _to_float(item.get("price", 0)),
                        "changePct": _to_float(item.get("changePct", 0)),
                        "foreignStreak": 0,
                        "instStreak": 0,
                        "sparkline": [],
                    },
                )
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


def _fetch_market_json(market_code: str, market_label: str) -> List[dict]:
    session = requests.Session()
    session.headers.update(HEADERS)
    rows: List[dict] = []
    seen = set()
    page = 1
    page_size = 100
    max_pages = 40

    while page <= max_pages:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market_code}?page={page}&pageSize={page_size}"
        try:
            res = session.get(url, timeout=15)
            res.raise_for_status()
            text = res.text.lstrip()
            if text.startswith("<"):
                print(f"[WARN] {market_code} page={page}: HTML response received, stop API loop.")
                break
            payload = res.json()
        except Exception as exc:
            print(f"[WARN] {market_code} page={page} fetch failed: {exc}")
            break

        items = []
        if isinstance(payload, dict):
            for key in ("stocks", "items", "result"):
                val = payload.get(key)
                if isinstance(val, list):
                    items = val
                    break
                if isinstance(val, dict) and isinstance(val.get("stocks"), list):
                    items = val["stocks"]
                    break
        elif isinstance(payload, list):
            items = payload

        if not items:
            break

        added = 0
        for raw in items:
            if not isinstance(raw, dict):
                continue
            code = str(raw.get("itemCode") or raw.get("code") or raw.get("ticker") or "").strip().zfill(6)
            name = str(raw.get("stockName") or raw.get("name") or "").strip()
            if not code or not name or code in seen:
                continue
            seen.add(code)
            rows.append(
                {
                    "code": code,
                    "name": name,
                    "market": market_label,
                    "marketCode": market_code,
                    "price": _to_float(raw.get("closePrice") or raw.get("price") or raw.get("currentPrice")),
                    "diff": _to_float(raw.get("compareToPreviousClosePrice") or raw.get("diff")),
                    "changePct": _to_float(raw.get("fluctuationsRatio") or raw.get("changePct")),
                    "marketValue": _to_float(raw.get("marketValue")),
                }
            )
            added += 1

        if added < page_size:
            break
        page += 1
        time.sleep(0.15)

    return rows


def main() -> None:
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
    enrich = _load_existing_enrichment()

    kospi = _fetch_market_json("KOSPI", "코스피")
    kosdaq = _fetch_market_json("KOSDAQ", "코스닥")
    combined = kospi + kosdaq

    stocks = []
    if combined:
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
    else:
        for idx, (code, extra) in enumerate(enrich.items(), start=1):
            mkt_raw = str(extra.get("market", "KOSPI")).upper()
            is_kq = "KQ" in mkt_raw or "코스닥" in mkt_raw or "KOSDAQ" in mkt_raw
            stocks.append(
                {
                    "rank": idx,
                    "code": code,
                    "name": extra.get("name", ""),
                    "market": "코스닥" if is_kq else "코스피",
                    "marketCode": "KOSDAQ" if is_kq else "KOSPI",
                    "price": extra.get("price", 0.0),
                    "diff": 0.0,
                    "changePct": extra.get("changePct", 0.0),
                    "marketValue": 0.0,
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
