"""Every listed stock's daily prices since 2020, delisted ones included, for past research only.

Source: 금융위원회_주식시세정보 (공공데이터포털), 공공누리 제1유형: 출처표시. Raw days stay in .cache/, never in git.
"""
import csv
import gzip
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

import collect_52w_history as history
from check_public_prices import Unreachable, ask
from quant_common import get_logger, load_env
from quant_execution_core import KST, latest_closed_session
from riser_lows_study import Series

CACHE = ".cache/public_prices"
FIRST_DAY = "20200102"  # nothing earlier is offered
FIELDS = ("srtnCd", "itmsNm", "mrktCtg", "clpr", "vs", "hipr", "lopr", "trqu", "lstgStCnt")
WORKERS = 2             # four at once, each on a new connection, were cut off after a few dozen days
BUDGET_SEC = 45 * 60    # then the workflow continues on another server
MIN_STOCKS = 2000       # a complete day has about 2,500 or more
LATE_SESSIONS = 3       # published at 13:00 on the next business day
log = get_logger("public_prices")


def day_path(day):
    return os.path.join(CACHE, f"{day}.csv.gz")


def save_day(day, rows):
    """Write whole days only, so an interrupted run never leaves a partial file."""
    tmp = day_path(day) + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([r[k] for k in FIELDS] for r in rows)
    os.replace(tmp, day_path(day))


def collect(key, days):
    """Fetch the days not stored yet. Returns the recent days that are not published so far."""
    os.makedirs(CACHE, exist_ok=True)
    missing = [d for d in days if not os.path.exists(day_path(d))]
    recent, waiting = set(days[-LATE_SESSIONS:]), []
    local, deadline = threading.local(), time.monotonic() + BUDGET_SEC

    def one(day):
        if time.monotonic() > deadline:
            raise Unreachable("Time for this server is used up")
        if not hasattr(local, "session"):
            local.session = requests.Session()
        rows = ask(local.session, key, basDt=day)
        if not rows and day in recent:
            return day
        if len(rows) < MIN_STOCKS:
            raise SystemExit(f"{day}: only {len(rows)} stocks. Stored days are kept; the next run continues.")
        save_day(day, rows)
        return None

    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        for i, late in enumerate(pool.map(one, missing), 1):
            if late:
                waiting.append(late)
            if i % 100 == 0:
                log.info("%d of %d days", i, len(missing))
    finally:
        pool.shutdown(cancel_futures=True)
    return waiting


def adjusted(rows):
    """Series on today's price basis. `vs` counts from each day's base price, which already reflects splits."""
    level, levels = 1.0, []
    for i, (_, close, change, *_) in enumerate(rows):
        if i and close - change > 0:
            level *= close / (close - change)
        levels.append(level)
    scale = [rows[-1][1] / levels[-1] * v / r[1] for v, r in zip(levels, rows)]
    return Series([r[0] for r in rows], *([r[k] * f for r, f in zip(rows, scale)] for k in (1, 3, 4)), [r[5] / f for r, f in zip(rows, scale)])


def load(days):
    """{code: {"name", "market", "last", "series", "shares"}} of common stocks, listed or not."""
    prices, about = defaultdict(list), {}
    for day in days:
        with gzip.open(day_path(day), "rt", encoding="utf-8", newline="") as f:
            for code, name, market, close, change, high, low, volume, shares in csv.reader(f):
                if float(close) > 0:
                    prices[code[-6:]].append((day, float(close), float(change), float(high), float(low), float(volume), float(shares)))
                    about[code[-6:]] = (name, market)
    out = {}
    for code, rows in prices.items():
        name, market = about[code]
        if market in ("KOSPI", "KOSDAQ") and not history.is_excluded_stock(code, name, {}):
            out[code] = {"name": name, "market": market, "last": rows[-1][0], "series": adjusted(rows), "shares": [r[6] for r in rows]}
    return out


def main():
    load_env()
    key = os.environ.get("DATA_GO_KR_KEY", "").strip()
    if not key:
        raise SystemExit("DATA_GO_KR_KEY is missing")
    closed = latest_closed_session(datetime.now(KST)).replace("-", "")
    try:
        index, _ = history.fetch_fchart_ohlcv("KOSPI", count=2500)
    finally:
        history.close_all_sessions()
    days = [d for d in (r["date"].replace(".", "") for r in index) if FIRST_DAY <= d <= closed]
    if not days or days[0] != FIRST_DAY:
        raise SystemExit("Market calendar does not reach back to 2020")
    try:
        waiting = collect(key, days)
    except Unreachable as exc:
        log.warning("%s. %d of %d days are stored", exc, sum(os.path.exists(day_path(d)) for d in days), len(days))
        if os.environ.get("RETRY_LEFT") != "true" or not os.environ.get("GITHUB_OUTPUT"):
            raise
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write("unreachable=true\n")  # the workflow continues on another server
        return
    days = [d for d in days if d not in waiting]
    stocks = load(days)
    gone = [c for c, s in stocks.items() if s["last"] < days[-1]]
    log.info("%d days from %s to %s, not published yet: %s", len(days), days[0], days[-1], waiting)
    log.info("%d common stocks, %d of them no longer listed", len(stocks), len(gone))
    # Moves beyond the 30% daily limit are normal after a halt or before a delisting. Elsewhere they hint at a bad base price.
    odd = []
    for code, s in stocks.items():
        c, v = s["series"].c, s["series"].v
        if code not in gone:
            odd += [f"{code}:{s['series'].d[i]}" for i in range(6, len(c)) if abs(c[i] / c[i - 1] - 1) > 0.31 and v[i - 1] > 0]
    log.info("moves over the daily limit without a halt: %d %s", len(odd), odd[:10])


if __name__ == "__main__":
    main()
