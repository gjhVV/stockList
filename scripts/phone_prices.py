"""한국에 있는 휴대폰(Termux)이나 PC에서 2020년 이후 전 종목 가격을 한 번 받는다. 파이썬 기본 기능만 쓴다.

실행: python phone_prices.py  (끊기면 같은 명령을 다시 실행하면 이어 받는다)
출처: 금융위원회_주식시세정보(공공데이터포털), 공공누리 제1유형. 파일 형식은 public_prices.py와 같다.
"""
import csv
import getpass
import gzip
import http.client
import json
import os
import re
import tarfile
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote, urlencode

HOST = "apis.data.go.kr"
PATH = "/1160100/GetStockSecuritiesInfoService_V3/getStockPriceInfo_V3"
FIELDS = ("srtnCd", "itmsNm", "mrktCtg", "clpr", "vs", "hipr", "lopr", "trqu", "lstgStCnt")
FIRST_DAY = "20200102"
MIN_STOCKS = 2000
WAITS = (2, 10, 30, 60, 120)
FOLDER = "public_prices"
connect = http.client.HTTPSConnection


class Refused(Exception):
    """The API answered with an error, so asking again will not help."""


def get(link, path):
    link.request("GET", path, headers={"User-Agent": "Mozilla/5.0"})
    reply = link.getresponse()
    body = reply.read()
    if reply.status in (401, 403):
        raise Refused(f"HTTP {reply.status}: 인증키나 활용신청을 확인하세요")
    if reply.status != 200:
        raise OSError(f"HTTP {reply.status}")
    return body


def patient(host, path, read):
    """read(answer), trying again after a dropped connection. Messages never show the address, which holds the key."""
    for wait in (*WAITS, None):
        link = patient.links.setdefault(host, connect(host, timeout=60))
        try:
            return read(get(link, path))
        except (OSError, http.client.HTTPException, ValueError) as exc:
            link.close()
            patient.links.pop(host, None)
            if wait is None:
                raise SystemExit(f"\n연결이 계속 끊깁니다({type(exc).__name__}). 잠시 뒤 같은 명령을 다시 실행하면 이어 받습니다.") from None
            print(f"\n연결이 끊겨 {wait}초 뒤 다시 시도합니다", flush=True)
            time.sleep(wait)


patient.links = {}


def rows_of(body):
    response = json.loads(body).get("response") or {}
    code = str((response.get("header") or {}).get("resultCode"))
    if code not in ("00", "0"):
        raise Refused(f"API 오류 코드 {code}")
    body = response.get("body") or {}
    items = body.get("items") or {}
    rows = items.get("item") or [] if isinstance(items, dict) else items
    if len(rows) < int(body.get("totalCount") or 0):
        raise ValueError("incomplete answer")
    return rows


def trading_days():
    """Sessions whose prices are surely published: none from the last four days."""
    text = patient("fchart.stock.naver.com", "/sise.nhn?symbol=KOSPI&timeframe=day&count=2500&requestType=0", lambda b: b.decode("utf-8", "ignore"))
    last = (datetime.now(timezone(timedelta(hours=9))) - timedelta(days=4)).strftime("%Y%m%d")
    days = [d for d in re.findall(r'data="(\d{8})\|', text) if FIRST_DAY <= d <= last]
    if not days or days[0] != FIRST_DAY:
        raise SystemExit("거래일 목록을 받지 못했습니다. 잠시 뒤 다시 실행하세요.")
    return days


def save(day, rows):
    path = os.path.join(FOLDER, f"{day}.csv.gz")
    with gzip.open(path + ".tmp", "wt", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([r[k] for k in FIELDS] for r in rows)
    os.replace(path + ".tmp", path)


def main():
    key = getpass.getpass("공공데이터 인증키를 붙여 넣고 Enter (화면에 보이지 않습니다): ").strip()
    if not key:
        raise SystemExit("인증키가 비어 있습니다.")
    if "%" in key:
        key = unquote(key)  # the "Encoding" form of the key
    os.makedirs(FOLDER, exist_ok=True)
    days = trading_days()
    missing = [d for d in days if not os.path.exists(os.path.join(FOLDER, f"{d}.csv.gz"))]
    print(f"전체 {len(days)}일 중 {len(missing)}일을 받습니다.")
    for i, day in enumerate(missing, 1):
        query = urlencode({"serviceKey": key, "resultType": "json", "numOfRows": 5000, "pageNo": 1, "basDt": day})
        try:
            rows = patient(HOST, f"{PATH}?{query}", rows_of)
        except Refused as exc:
            raise SystemExit(f"\n{exc}") from None
        if len(rows) < MIN_STOCKS:
            raise SystemExit(f"\n{day}: 종목이 {len(rows)}개뿐이라 멈춥니다. 이 문구를 알려주세요.")
        save(day, rows)
        print(f"\r{i}/{len(missing)}일 완료 ({day})", end="", flush=True)
    shared = os.path.expanduser("~/storage/downloads")
    out = os.path.join(shared if os.path.isdir(shared) else ".", "public_prices.tar")
    with tarfile.open(out, "w") as tar:
        for day in days:
            tar.add(os.path.join(FOLDER, f"{day}.csv.gz"), arcname=f"{day}.csv.gz")
    print(f"\n모두 받았습니다. 파일: {out} ({os.path.getsize(out) / 1e6:.0f}MB)")


if __name__ == "__main__":
    main()
