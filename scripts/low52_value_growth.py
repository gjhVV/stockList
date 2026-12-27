"""DART-backed quality/value/growth scoring for Korean low-52-week candidates.

Scores are deliberately unavailable when required fundamentals are missing; a
missing filing must never be interpreted as a cheap, fast-growing company.
"""
import datetime
import json
import os
import time
import zipfile
from collections import defaultdict
from xml.etree import ElementTree
from io import BytesIO
import requests


def _num(value):
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def score_fundamentals(financials, market_cap_krw):
    """Score annual DART metrics (latest and prior year, KRW) from 0 to 100."""
    if not isinstance(financials, dict):
        return {"valueGrowthScore": None, "valueGrowthStatus": "재무자료 없음", "valueGrowthParts": {}}
    sales, sales_prev = _num(financials.get("revenue")), _num(financials.get("revenuePrev"))
    op, op_prev = _num(financials.get("operatingIncome")), _num(financials.get("operatingIncomePrev"))
    equity, debt = _num(financials.get("equity")), _num(financials.get("liabilities"))
    cap = _num(market_cap_krw)
    if not all(v is not None for v in (sales, sales_prev, op, op_prev, equity, debt, cap)) or min(sales, sales_prev, equity, cap) <= 0:
        return {"valueGrowthScore": None, "valueGrowthStatus": "필수 지표 부족", "valueGrowthParts": {}}

    sales_growth = (sales / sales_prev - 1) * 100
    op_growth = (op / op_prev - 1) * 100 if op_prev > 0 else (100.0 if op > 0 else -100.0)
    op_margin = op / sales * 100
    pe = cap / (op * 0.75) if op > 0 else None  # rough normalized earnings proxy, not reported PER
    pb = cap / equity
    debt_equity = debt / equity * 100

    def ramp(x, low, high):
        return max(0.0, min(100.0, (x - low) * 100 / (high - low)))

    growth = (ramp(sales_growth, -10, 30) * .55 + ramp(op_growth, -20, 40) * .45)
    value = (max(0, 100 - max(0, pb - 0.5) * 35) * .55 + (max(0, 100 - max(0, pe - 5) * 4) if pe else 0) * .45)
    quality = (ramp(op_margin, -5, 20) * .55 + max(0, 100 - max(0, debt_equity - 30) * .7) * .45)
    score = round(growth * .45 + value * .30 + quality * .25, 1)
    return {
        "valueGrowthScore": score,
        "valueGrowthStatus": "추정치 포함" if pe else "영업적자·가치점수 제한",
        "valueGrowthParts": {"growth": round(growth, 1), "value": round(value, 1), "quality": round(quality, 1),
                             "salesGrowthPct": round(sales_growth, 1), "operatingGrowthPct": round(op_growth, 1),
                             "operatingMarginPct": round(op_margin, 1), "pbApprox": round(pb, 2),
                             "evToOperatingIncomeApprox": round(pe, 2) if pe else None,
                             "debtToEquityPct": round(debt_equity, 1)},
    }


BASE = "https://opendart.fss.or.kr/api/"
BATCH_SIZE = 100  # OpenDART 다중회사 주요계정 API limit


def _corporations(session, key):
    response = session.get(BASE + "corpCode.xml", params={"crtfc_key": key}, timeout=30)
    response.raise_for_status()
    codes = {}
    with zipfile.ZipFile(BytesIO(response.content)) as archive, archive.open(archive.namelist()[0]) as stream:
        for _, node in ElementTree.iterparse(stream):
            if node.tag == "list":
                stock = node.findtext("stock_code", "").strip()
                if stock:
                    codes[stock] = node.findtext("corp_code", "").strip()
                node.clear()
    return codes


def _accounts(rows):
    values = {}
    for row in rows:
        name = (row.get("account_nm") or "").replace(" ", "")
        amount = _num(row.get("thstrm_amount"))
        if amount is None or row.get("currency") not in (None, "", "KRW"):
            continue
        if "매출액" in name or name == "영업수익":
            field = "revenue"
        elif name in ("영업이익", "영업손실", "영업이익(손실)"):
            field = "operatingIncome"
        elif name in ("자본총계", "자본총계(합계)"):
            field = "equity"
        elif name in ("부채총계", "부채총계(합계)"):
            field = "liabilities"
        else:
            continue
        values.setdefault(field, amount)
        if field in ("revenue", "operatingIncome"):
            values.setdefault(field + "Prev", _num(row.get("frmtrm_amount")))
    return values


def _statements(session, params, **query):
    endpoint = "fnlttSinglAcntAll.json" if "fs_div" in query else "fnlttMultiAcnt.json"
    for attempt in range(2):
        try:
            response = session.get(BASE + endpoint, params={**params, **query}, timeout=25)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException:
            if attempt:
                raise RuntimeError("DART request failed") from None
            time.sleep(1)
            continue
        if data.get("status") == "013" or (data.get("status") == "021" and "fs_div" not in query):
            return []
        if data.get("status") != "000":
            # Never log request URLs or server messages containing the key.
            raise RuntimeError("DART error " + str(data.get("status")))
        return data.get("list") or []


def collect_dart_scores(candidates, api_key):
    """Batch annual statements, keeping consolidated and separate accounts isolated."""
    if not api_key:
        return {"provider": "DART", "status": "api_key_missing", "items": {}}
    year = datetime.date.today().year - 1
    params = {"crtfc_key": api_key, "bsns_year": year, "reprt_code": "11011"}
    items = {}
    batches = singles = 0
    with requests.Session() as session:
        corp = _corporations(session, api_key)
        stocks = {str(s["code"]).zfill(6): s for s in candidates}
        codes = [code for code in stocks if corp.get(code)]
        for start in range(0, len(codes), BATCH_SIZE):
            batch = codes[start:start + BATCH_SIZE]
            groups = defaultdict(list)
            if len(batch) > 1:
                batches += 1
                rows = _statements(session, params, corp_code=",".join(corp[c] for c in batch))
                for row in rows:
                    code = str(row.get("stock_code", "")).strip().zfill(6)
                    groups[code, row.get("fs_div")].append(row)
            for code in batch:
                cap = (_num(stocks[code].get("marketValue")) or 0) * 100_000_000
                rows = groups.get((code, "CFS")) or groups.get((code, "OFS"))
                fields = _accounts(rows or [])
                if cap > 0 and (len(fields) < 6 or None in fields.values()):
                    for scope in ("CFS", "OFS"):
                        singles += 1
                        detail = _statements(session, params, corp_code=corp[code], fs_div=scope)
                        if detail:
                            fields = _accounts(detail)
                            break
                score = score_fundamentals(fields, cap)
                score.update(financialYear=year, source="DART",
                             fetchedAt=datetime.datetime.now(datetime.timezone.utc).isoformat())
                items[code] = score
    return {"provider": "DART", "status": "ok", "financialYear": year, "items": items,
            "batchRequests": batches, "singleRequests": singles}


def main():
    started = time.monotonic()
    source = "data/low52_signals.json"
    target = "data/low52_value_growth.json"
    with open(source, encoding="utf-8") as f:
        data = json.load(f)
    try:
        result = collect_dart_scores(data["candidates"], os.environ.get("OPENDART_API_KEY", ""))
    except (requests.RequestException, zipfile.BadZipFile, ElementTree.ParseError, KeyError):
        raise SystemExit("DART download or format error. Previous snapshot retained.") from None
    scored = sum(x["valueGrowthScore"] is not None for x in result["items"].values())
    if not scored:
        raise SystemExit(f"DART: no valid scores ({result['status']}). Previous snapshot retained.")
    result["updatedAt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(target + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(target + ".tmp", target)
    print(f"[DART] scored={scored}/{len(data['candidates'])} batches={result['batchRequests']} "
          f"singles={result['singleRequests']} elapsed={time.monotonic()-started:.1f}s")


if __name__ == "__main__":
    main()
