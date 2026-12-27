"""DART-backed quality/value/growth scoring for Korean low-52-week candidates.

Scores are deliberately unavailable when required fundamentals are missing; a
missing filing must never be interpreted as a cheap, fast-growing company.
"""
import datetime
import json
import os
import time
import zipfile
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


def _get_json(url, params=None):
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def collect_dart_scores(candidates, api_key):
    """Fetch annual DART statements for the low52 candidate set."""
    if not api_key:
        return {"provider": "DART", "status": "api_key_missing", "items": {}}
    resp = requests.get("https://opendart.fss.or.kr/api/corpCode.xml", params={"crtfc_key": api_key}, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(BytesIO(resp.content)) as zf:
        root = __import__("xml.etree.ElementTree", fromlist=["ElementTree"]).fromstring(zf.read(zf.namelist()[0]))
    corp = {node.findtext("stock_code", "").strip(): node.findtext("corp_code", "").strip()
            for node in root.findall("list") if node.findtext("stock_code", "").strip()}
    year = datetime.date.today().year - 1
    report = "11011"
    items = {}
    for stock in candidates:
        code = str(stock.get("code", "")).zfill(6)
        corp_code = corp.get(code)
        if not corp_code:
            continue
        payload = None
        for fs_div in ("CFS", "OFS"):
            try:
                d = _get_json("https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json", {
                    "crtfc_key": api_key, "corp_code": corp_code, "bsns_year": year,
                    "reprt_code": report, "fs_div": fs_div})
                if d.get("status") == "000":
                    payload = d.get("list", [])
                    break
            except requests.RequestException:
                pass
        if payload:
            accounts = {}
            for row in payload:
                name = (row.get("account_nm") or "").replace(" ", "")
                amount = _num(row.get("thstrm_amount"))
                prev = _num(row.get("frmtrm_amount"))
                if amount is None: continue
                if "매출액" in name or name in ("수익(매출액)", "영업수익"):
                    accounts.setdefault("revenue", (amount, prev))
                elif name in ("영업이익", "영업손실", "영업이익(손실)"):
                    accounts.setdefault("operatingIncome", (amount, prev))
                elif name in ("자본총계", "자본총계(합계)"):
                    accounts.setdefault("equity", (amount, prev))
                elif name in ("부채총계", "부채총계(합계)"):
                    accounts.setdefault("liabilities", (amount, prev))
            f = {k: v[0] for k, v in accounts.items()}
            for k in ("revenue", "operatingIncome"):
                if k in accounts: f[k + "Prev"] = accounts[k][1]
            market_cap = _num(stock.get("marketValue"))
            # Naver's marketValue field is commonly expressed in 억원.
            if market_cap is not None and 0 < market_cap < 1e12:
                market_cap *= 100_000_000
            score = score_fundamentals(f, market_cap)
            score.update({"financialYear": year, "source": "DART", "fetchedAt": datetime.datetime.now(datetime.timezone.utc).isoformat()})
            items[code] = score
        time.sleep(.08)
    return {"provider": "DART", "status": "ok", "financialYear": year, "items": items}


def main():
    source = "data/low52_signals.json"
    target = "data/low52_value_growth.json"
    with open(source, encoding="utf-8") as f:
        data = json.load(f)
    result = collect_dart_scores(data.get("candidates", []), os.environ.get("OPENDART_API_KEY", ""))
    result["updatedAt"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    os.makedirs("data", exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[DART] {result['status']}: scored {len(result['items'])} candidates")


if __name__ == "__main__":
    main()
