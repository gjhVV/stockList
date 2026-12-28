"""Recent market-wide KRX supply contract disclosures via OpenDART."""
import io
import os
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta

import requests
from lxml import etree, html

from growth_research import DATA, KST, load, save
from quant_common import load_env

DART = "https://opendart.fss.or.kr/api/"
SITE = "https://dart.fss.or.kr/"
WINDOW = 14


def company_key(name):
    return re.sub(r"주식회사|\(주\)|㈜|\s+", "", name).casefold()


def identified(name):
    compact = re.sub(r"\s+", "", name or "")
    return bool(2 <= len(compact) <= 120 and re.search(r"[가-힣A-Za-z]", compact)
                and not re.search(r"비공개|유보|미공개|미정|비밀|생략|미기재|공시제한|해당없|공개불가|미확정|확인불가|상대방요청|계약상대|"
                                  r"(?:고객사|업체|제조사|제조회사|(?:글로벌|국내|해외|중국).*기업|금융기관)$", compact))


def customer(document):
    """Only accept an explicit counterparty cell, never infer it from prose."""
    names = set()
    root = html.fromstring(document)
    for row in root.xpath("//tr"):
        cells = [" ".join(c.text_content().split()) for c in row.xpath("./td|./th|./te")]
        for i, label in enumerate(cells[:-1]):
            if not re.fullmatch(r"(?:\d+[.)]?)?계약상대(?:방|자)?", re.sub(r"[\s:：]", "", label)):
                continue
            name = cells[i+1].strip()
            if identified(name):
                names.add(name)
    return names.pop() if len(names) == 1 else None


def read_customer(session, key, receipt):
    response = session.get(DART + "document.xml", params={"crtfc_key": key, "rcept_no": receipt}, timeout=15)
    response.raise_for_status()
    if zipfile.is_zipfile(io.BytesIO(response.content)):
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for entry in archive.infolist():
                if entry.filename.lower().endswith(".xml") and entry.file_size <= 8_000_000:
                    raw = archive.read(entry)
                    try:
                        doc = raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        doc = raw.decode("cp949", errors="replace")
                    return customer(doc)
    # Some exchange filings only have an HTML viewer.
    main = session.get(SITE + "dsaf001/main.do", params={"rcpNo": receipt}, timeout=15)
    main.raise_for_status()
    page = main.content.decode("utf-8", errors="replace")
    fields = dict(re.findall(r"""\[['"](dcmNo|eleId|offset|length|dtd)['"]\]\s*=\s*['"]([\w.]+)['"]""", page))
    if not fields.get("dcmNo"):
        raise ValueError("No disclosure viewer")
    view = session.get(SITE + "report/viewer.do", params={"rcpNo": receipt, **fields}, timeout=15)
    view.raise_for_status()
    return customer(view.content.decode("utf-8", errors="replace"))


def listings(session, key, day):
    page = 1
    while True:
        response = session.get(DART + "list.json", params={
            "crtfc_key": key, "bgn_de": (day - timedelta(days=WINDOW-1)).strftime("%Y%m%d"),
            "end_de": day.strftime("%Y%m%d"), "pblntf_ty": "I", "last_reprt_at": "Y",
            "page_count": 100, "page_no": page}, timeout=20)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "013":
            return
        if payload.get("status") != "000":
            raise ValueError("DART disclosure list unavailable")
        for row in payload["list"]:
            title = re.sub(r"\s+", "", row["report_nm"])
            if ("단일판매" in title and "공급계약체결" in title and row.get("stock_code")
                    and not re.search("해지|취소|철회|정정|해제|자회사|종속회사", title)
                    and re.fullmatch(r"\d{14}", row["rcept_no"])):
                yield row
        if page >= int(payload["total_page"]):
            return
        page += 1


def index_contracts(contracts, market):
    by_name = defaultdict(set)
    for row in market:
        by_name[company_key(row["name"])].add(row["code"])
    edges = defaultdict(list)
    for contract in contracts:
        name = contract["customer"]
        if not name:
            continue
        supplier = contract["code"]
        matches = by_name[company_key(name)]
        buyer = next(iter(matches)) if len(matches) == 1 else None
        if buyer == supplier:
            continue
        source = dict(receipt=contract["receipt"], date=contract["date"])
        edges[supplier].append(dict(source, role="고객사", name=name, code=buyer))
        if buyer:
            edges[buyer].append(dict(source, role="공급사", name=contract["supplier"], code=supplier))
    return edges


def main():
    load_env()
    key = os.environ.get("OPENDART_API_KEY")
    if not key:
        raise SystemExit("DART key missing")
    day = datetime.now(KST).date()
    name = "supply_contracts.json"
    previous = load(name)["contracts"] if (DATA / name).exists() else []
    cache = {r["receipt"]: r for r in previous}
    found = {}
    errors = 0
    with requests.Session() as session:
        for r in listings(session, key, day):
            receipt = r["rcept_no"]
            if receipt in cache:
                stored = cache[receipt]
                found[receipt] = stored if identified(stored["customer"]) else dict(stored, customer=None)
                continue
            try:
                buyer = read_customer(session, key, receipt)
            except (requests.RequestException, ValueError, zipfile.BadZipFile, etree.ParserError):
                errors += 1
                continue
            found[receipt] = dict(receipt=receipt, date=r["rcept_dt"], code=r["stock_code"],
                                  supplier=r["corp_name"], customer=buyer)
    records = list(found.values())
    count = sum(bool(r["customer"]) for r in records)
    print(f"::notice::DART contracts={len(records)} named={count} failed={errors}")
    if errors and not records:
        raise SystemExit("Could not read DART contracts")
    edges = index_contracts(records, load("latest_flow.json")["stocks"])
    save(name, dict(asOf=day.isoformat(), days=WINDOW, failed=errors, contracts=records, byCode=edges))
    if records and not count:
        raise SystemExit("No named counterparties found. Review disclosure parser.")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, ValueError, KeyError):
        raise SystemExit("DART contract collection unavailable") from None
