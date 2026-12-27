import concurrent.futures
import json
import os
import re
import time
from typing import Dict, List, Tuple

import pandas as pd
import requests

OUTPUT_PATH = os.path.join("data", "latest_flow.json")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Referer": "https://m.stock.naver.com/",
    "Accept": "application/json, text/plain, */*",
}

MAX_WORKERS = 12
TREND_PAGE_SIZE = 20  # 최근 20거래일(약 1개월)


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
            if res.text.lstrip().startswith("<"):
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
        time.sleep(0.1)

    return rows


def _calc_streak_and_net(values: List[float]) -> Tuple[int, float]:
    """
    values: 최신 거래일이 인덱스 0인 순매수 수량 리스트.
    반환: (연속 순매수 일수, 연속 구간 누적 수량)
    """
    streak = 0
    net_sum = 0.0
    for v in values:
        if v > 0:
            streak += 1
            net_sum += v
        else:
            break
    if streak == 0:
        # 연속 매수가 아니면 최근 5거래일 합계로 방향 표시
        net_sum = sum(values[:5])
    return streak, net_sum


def _fetch_stock_trend(code: str) -> dict:
    """
    네이버 모바일 수급/시세 API에서 최근 20거래일 종가(sparkline)와
    외국인/기관/개인 순매수 수량·연속일수를 가져옵니다.
    """
    url = f"https://m.stock.naver.com/api/stock/{code}/trend?page=1&pageSize={TREND_PAGE_SIZE}"
    try:
        res = requests.get(url, headers=HEADERS, timeout=10)
        if res.status_code != 200 or res.text.lstrip().startswith("<"):
            return {}
        data = res.json()
    except Exception:
        return {}

    if not isinstance(data, list) or not data:
        return {}

    closes: List[float] = []
    f_vals: List[float] = []
    i_vals: List[float] = []
    p_vals: List[float] = []

    dates = []
    for row in data:
        if not isinstance(row, dict):
            continue
        close_p = _to_float(row.get("closePrice") or row.get("close"))
        if close_p > 0:
            closes.append(close_p)
            dates.append(re.sub(r"\D", "", str(row.get("bizdate") or row.get("localTradedAt") or row.get("date") or ""))[:8])
        f_vals.append(_to_float(row.get("foreignerPureBuyQuant") or row.get("foreignNet")))
        i_vals.append(_to_float(row.get("organPureBuyQuant") or row.get("instNet")))
        p_vals.append(_to_float(row.get("individualPureBuyQuant") or row.get("indivNet")))

    closes.reverse()  # 과거 -> 최신 순으로 정렬

    f_streak, f_net = _calc_streak_and_net(f_vals)
    i_streak, i_net = _calc_streak_and_net(i_vals)
    p_streak, p_net = _calc_streak_and_net(p_vals)

    return {
        "priceDate": dates[0] if dates else None,
        "startDate": dates[-1] if dates else None,
        "sparkline": closes,
        "foreignStreak": f_streak,
        "instStreak": i_streak,
        "indivStreak": p_streak,
        "foreign5d": sum(f_vals[:5]),
        "inst5d": sum(i_vals[:5]),
        "indiv5d": sum(p_vals[:5]),
        "foreignNet": f_net,
        "instNet": i_net,
        "indivNet": p_net,
    }


def main() -> None:
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
    enrich = _load_existing_enrichment()

    kospi = _fetch_market_json("KOSPI", "코스피")
    kosdaq = _fetch_market_json("KOSDAQ", "코스닥")
    combined = kospi + kosdaq

    if not combined:
        print("[WARN] marketValue API empty; falling back to existing 52W JSONs.")
        for code, extra in enrich.items():
            mkt_raw = str(extra.get("market", "KOSPI")).upper()
            is_kq = "KQ" in mkt_raw or "코스닥" in mkt_raw or "KOSDAQ" in mkt_raw
            combined.append(
                {
                    "code": code,
                    "name": extra.get("name", ""),
                    "market": "코스닥" if is_kq else "코스피",
                    "marketCode": "KOSDAQ" if is_kq else "KOSPI",
                    "price": extra.get("price", 0.0),
                    "diff": 0.0,
                    "changePct": extra.get("changePct", 0.0),
                    "marketValue": 0.0,
                }
            )

    print(f"Fetching trend (sparkline + investor flow) for {len(combined)} stocks...")
    trend_map: Dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_code = {executor.submit(_fetch_stock_trend, item["code"]): item["code"] for item in combined}
        done_cnt = 0
        for future in concurrent.futures.as_completed(future_to_code):
            code = future_to_code[future]
            done_cnt += 1
            try:
                trend_map[code] = future.result() or {}
            except Exception:
                trend_map[code] = {}
            if done_cnt % 500 == 0:
                print(f"  progress: {done_cnt}/{len(combined)}")

    stocks = []
    for idx, item in enumerate(combined, start=1):
        code = item["code"]
        extra = enrich.get(code, {})
        tr = trend_map.get(code, {})

        sparkline = tr.get("sparkline") or extra.get("sparkline") or []
        f_streak = int(tr.get("foreignStreak", extra.get("foreignStreak", 0)) or 0)
        i_streak = int(tr.get("instStreak", extra.get("instStreak", 0)) or 0)
        p_streak = int(tr.get("indivStreak", 0) or 0)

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
                "foreignStreak": f_streak,
                "instStreak": i_streak,
                "indivStreak": p_streak,
                "foreign5d": float(tr.get("foreign5d", 0.0) or 0.0),
                "inst5d": float(tr.get("inst5d", 0.0) or 0.0),
                "indiv5d": float(tr.get("indiv5d", 0.0) or 0.0),
                "foreignNet": float(tr.get("foreignNet", 0.0) or 0.0),
                "instNet": float(tr.get("instNet", 0.0) or 0.0),
                "indivNet": float(tr.get("indivNet", 0.0) or 0.0),
                "priceDate": tr.get("priceDate"),
                "startDate": tr.get("startDate"),
                "sparkline": sparkline,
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

    has_chart = sum(1 for s in stocks if len(s["sparkline"]) >= 2)
    has_flow = sum(1 for s in stocks if s["foreignNet"] != 0 or s["instNet"] != 0)
    print(f"Saved {len(stocks)} stocks (charts: {has_chart}, flow: {has_flow}) -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
