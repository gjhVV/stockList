"""Which Naver request reaches back before 2020 for the indexes? Logs counts and dates only, never a price.

Temporary: removed once market_trend_study.load() uses a request that works.
"""
import re
from urllib.parse import urlencode

import requests

from quant_common import get_logger, http_get

log = get_logger("probe_index_dates")


def requests_for(market):
    for count in (2500, 5000, 7500, 10000, 12000):
        yield f"fchart {count}", f"https://fchart.stock.naver.com/sise.nhn?symbol={market}&timeframe=day&count={count}&requestType=0", r'data="(\d{8})\|'
    for a, b in (("19900101", "20191231"), ("19900101", "19991231"), ("20000101", "20091231"), ("20100101", "20191231")):
        yield (f"siseJson {a}-{b}", "https://api.finance.naver.com/siseJson.naver?" + urlencode(
            {"symbol": market, "requestType": 1, "startTime": a, "endTime": b, "timeframe": "day"}), r'\[\s*"(\d{8})"')
        yield (f"index chart {a}-{b}", f"https://api.stock.naver.com/chart/domestic/index/{market}/day?" + urlencode(
            {"startDateTime": a + "0000", "endDateTime": b + "2359"}), r'"localDate"\s*:\s*"(\d{8})"')


def summary(text, pattern):
    days = sorted(re.findall(pattern, text))
    return f"{len(days)} days, {days[0]} to {days[-1]}, {sum(d < '20200101' for d in days)} before 2020" if days else f"no days in {len(text)} characters"


def main():
    for market in ("KOSPI", "KOSDAQ"):
        for name, url, pattern in requests_for(market):
            try:
                found = summary(http_get(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.naver.com/"}).text, pattern)
            except requests.RequestException as exc:
                found = f"{type(exc).__name__} {getattr(exc.response, 'status_code', '')}"
            log.info("%s %s: %s", market, name, found)


if __name__ == "__main__":
    main()
