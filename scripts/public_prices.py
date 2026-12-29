"""Every listed stock's daily prices since 2020, delisted ones included, for past research only.

Source: 금융위원회_주식시세정보 (공공데이터포털), 공공누리 제1유형: 출처표시. Raw days stay in .cache/, never in git.
"""
import csv
import gzip
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import requests

import collect_52w_history as history
from check_public_prices import AGREE_PCT, Unreachable, ask
from quant_common import get_logger, load_env
from quant_execution_core import KST, latest_closed_session
from riser_lows_study import Series

CACHE = ".cache/public_prices"
FIRST_DAY = "20200102"  # nothing earlier is offered
FIELDS = ("srtnCd", "itmsNm", "mrktCtg", "clpr", "vs", "hipr", "lopr", "trqu", "lstgStCnt")
WORKERS = 2             # four at once, each on a new connection, were cut off after a few dozen days
BUDGET_SEC = 45 * 60    # then the workflow continues on another server
MIN_STOCKS = 2000       # a complete day has about 2,500 or more
AFTER_MARKET = "20260914"  # Naver shows evening closing prices from here on
SAMPLES = 60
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
    """{code: {"name", "market", "last", "series", "shares", "cap"}} of common stocks, listed or not."""
    prices, about = defaultdict(list), {}
    for day in days:
        with gzip.open(day_path(day), "rt", encoding="utf-8", newline="") as f:
            for code, name, market, close, change, high, low, volume, shares in csv.reader(f):
                # KONEX is left out: a move to KOSDAQ starts from the offer price, not from the last KONEX close.
                if market in ("KOSPI", "KOSDAQ") and float(close) > 0:
                    prices[code[-6:]].append((day, float(close), float(change), float(high), float(low), float(volume), float(shares)))
                    about[code[-6:]] = (name, market)
    out = {}
    for code, rows in prices.items():
        name, market = about[code]
        if not history.is_excluded_stock(code, name, {}):
            out[code] = {"name": name, "market": market, "last": rows[-1][0], "series": adjusted(rows), "shares": [r[6] for r in rows],
                         "cap": [r[1] * r[6] for r in rows]}  # won, with the price and share count of that day
    return out


def base_price_gap(stock, naver):
    """(largest gap in percent to Naver's adjusted closes, the two sessions where they part), or None with too little data."""
    ours = dict(zip(stock["series"].d, stock["series"].c))
    common = [d for d in sorted(ours) if d in naver and d < AFTER_MARKET]
    if len(common) < 100:
        return None
    a, b = (np.array([x[d] for d in common]) for x in (ours, naver))
    ratio = a / a[-1] / (b / b[-1])
    split = int(np.abs(np.diff(np.log(ratio))).argmax()) + 1  # where the two sources part most
    return float(np.abs(ratio - 1).max() * 100), common[split - 1], common[split]


def row_of(code, day):
    with gzip.open(day_path(day), "rt", encoding="utf-8", newline="") as f:
        return next((dict(zip(FIELDS[1:], r[1:])) for r in csv.reader(f) if r[0][-6:] == code), None)


def stored_days(calendar):
    """Sessions up to the newest stored one. Stops when one in between is missing."""
    stored = {f[:8] for f in os.listdir(CACHE) if f.endswith(".csv.gz")} if os.path.isdir(CACHE) else set()
    days = [d for d in calendar if stored and d <= max(stored)]
    lost = [d for d in days if d not in stored]
    if lost or not days:
        raise SystemExit(f"{len(lost)} sessions are missing: {lost[:10]}")
    return days


def check(calendar):
    """Log whether the stored days are complete and correctly adjusted. No returns of any method are computed."""
    days = stored_days(calendar)
    stocks = load(days)
    gone = {c: s["last"] for c, s in stocks.items() if s["last"] < days[-1]}
    log.info("%d days from %s to %s, no session missing", len(days), days[0], days[-1])
    log.info("%d common stocks, %d no longer listed, by year %s", len(stocks), len(gone), dict(sorted(Counter(d[:4] for d in gone.values()).items())))
    # Moves beyond the 30% daily limit are normal after a halt or before a delisting. Elsewhere they hint at a bad base price.
    odd = [f"{code}:{s['series'].d[i]}" for code, s in stocks.items() if code not in gone
           for i in range(6, len(s["series"].c)) if abs(s["series"].c[i] / s["series"].c[i - 1] - 1) > 0.31 and s["series"].v[i - 1] > 0]
    log.info("moves over the daily limit without a halt: %d %s", len(odd), odd[:10])
    # Stocks whose share count changed most are where an adjustment can go wrong.
    changed = sorted((c for c in stocks if c not in gone), key=lambda c: (-abs(np.log(stocks[c]["shares"][-1] / stocks[c]["shares"][0])), c))
    gaps, naver = {}, {}
    for code in changed[:SAMPLES]:
        rows, _ = history.fetch_fchart_ohlcv(code, count=2500)
        naver[code] = {r["date"].replace(".", ""): r["close"] for r in rows}
        gaps[code] = base_price_gap(stocks[code], naver[code])
    known = {c: g for c, g in gaps.items() if g is not None}
    worst = sorted(known, key=lambda c: -known[c][0])
    log.info("adjusted closes within %d%% of Naver before %s: %d of %d stocks with the largest share changes", AGREE_PCT, AFTER_MARKET,
             sum(g[0] <= AGREE_PCT for g in known.values()), len(known))
    for code in worst:
        gap, before, after = known[code]
        if gap > AGREE_PCT:
            log.info("%s gap %.1f%%: %s %s naver=%s | %s %s naver=%s", code, gap, before, row_of(code, before), naver[code][before],
                     after, row_of(code, after), naver[code][after])
    for name in odd:
        code, day = name.split(":")
        i = stocks[code]["series"].d.index(day)
        log.info("%s over the limit: %s | %s", code, row_of(code, stocks[code]["series"].d[i - 1]), row_of(code, day))


def main():
    load_env()
    closed = latest_closed_session(datetime.now(KST)).replace("-", "")
    try:
        index, _ = history.fetch_fchart_ohlcv("KOSPI", count=2500)
        days = [d for d in (r["date"].replace(".", "") for r in index) if FIRST_DAY <= d <= closed]
        if not days or days[0] != FIRST_DAY:
            raise SystemExit("Market calendar does not reach back to 2020")
        if "--check" in sys.argv:
            return check(days)
    finally:
        history.close_all_sessions()
    key = os.environ.get("DATA_GO_KR_KEY", "").strip()
    if not key:
        raise SystemExit("DATA_GO_KR_KEY is missing")
    try:
        waiting = collect(key, days)
    except Unreachable as exc:
        log.warning("%s. %d of %d days are stored", exc, sum(os.path.exists(day_path(d)) for d in days), len(days))
        if os.environ.get("RETRY_LEFT") != "true" or not os.environ.get("GITHUB_OUTPUT"):
            raise
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write("unreachable=true\n")  # the workflow continues on another server
        return
    log.info("not published yet: %s", waiting)


if __name__ == "__main__":
    main()
