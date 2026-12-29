"""Can the public price API support a longer study with delisted stocks? Prints findings and stores nothing.

The API gives traded (unadjusted) prices. `vs` is the change against that day's base price, so close / (close - vs)
should give the true daily move across splits. This compares it with Naver's adjusted prices.
"""
import os
import time
from datetime import datetime, timedelta

import requests

import collect_52w_history as history
from quant_common import get_logger, load_env, load_json
from quant_execution_core import KST

URL = "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V3/getStockPriceInfo_V3"
SHARE_CHANGE = 3       # listed shares moved this many times: a split, or a merger or capital reduction
CASES = 4
AGREE_PCT = 2.0
GAP_PCT = 0.5
WAITS = (2, 10, 30, 60)   # seconds before each retry; the API drops connections for a while
log = get_logger("check_public_prices")


class Unreachable(SystemExit):
    """This server cannot go on; another one may."""


def reason_of(exc):
    """Error types from the outside in. Messages are left out because they can carry the key."""
    names = []
    while exc is not None and len(names) < 6:
        names.append(type(exc).__name__)
        exc = exc.__cause__ or exc.__context__
    return " < ".join(names)


def parse(payload):
    """(rows, total) of one answer. Raises RuntimeError with the result code when the API reports an error."""
    response = payload.get("response") or {}
    code = str((response.get("header") or {}).get("resultCode"))
    if code not in ("00", "0"):
        raise RuntimeError(f"result code {code}")
    body = response.get("body") or {}
    items = body.get("items") or {}
    rows = items.get("item") or [] if isinstance(items, dict) else items
    return (rows if isinstance(rows, list) else [rows]), int(body.get("totalCount") or 0)


def ask(session, key, **query):
    """Every matching row. The key travels in the URL, so errors name only their type."""
    rows, page = [], 1
    while True:
        for wait in (*WAITS, None):
            try:
                reply = session.get(URL, params={"serviceKey": key, "resultType": "json", "numOfRows": 5000, "pageNo": page, **query}, timeout=(15, 60))
                if reply.status_code != 200:
                    raise RuntimeError(f"HTTP {reply.status_code}")
                part, total = parse(reply.json())
                break
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                reason = str(exc) if type(exc) is RuntimeError else reason_of(exc)
                if wait is None:
                    stop = Unreachable if isinstance(exc, requests.ConnectionError) else SystemExit
                    raise stop(f"Public price API failed: {reason}") from None
                time.sleep(wait)
        rows += part
        if not part or len(rows) >= total:
            return rows
        page += 1


def moves(rows):
    """{date: growth since the first row} from close and change, oldest first."""
    out, level = {}, 1.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["basDt"])):
        close, change = float(r["clpr"]), float(r["vs"])
        if i and close - change > 0:
            level *= close / (close - change)
        out[r["basDt"]] = level
    return out


def compare(rows, adjusted):
    """Total growth by each source over their common days, and the largest gap between them in percent."""
    mine = moves(rows)
    days = [d for d in sorted(mine) if d in adjusted]
    if len(days) < 2:
        return None
    raw = {r["basDt"]: float(r["clpr"]) for r in rows}
    ours = [mine[d] / mine[days[0]] for d in days]
    naver = [adjusted[d] / adjusted[days[0]] for d in days]
    gaps = [abs(a / b - 1) * 100 for a, b in zip(ours, naver)]
    worst = max(range(len(days)), key=lambda i: gaps[i])
    # Same day, two closes: a gap that comes and goes means another closing price, not a missed split.
    apart = [i for i, g in enumerate(gaps) if g > GAP_PCT]
    return {"days": len(days), "raw": round(raw[days[-1]] / raw[days[0]], 3), "byChange": round(ours[-1], 3),
            "naver": round(naver[-1], 3), "worstGapPct": round(gaps[worst], 1), "worstDay": days[worst],
            "publicClose": raw[days[worst]], "naverClose": adjusted[days[worst]], "gapDays": len(apart), "firstGap": days[apart[0]] if apart else None}


def main():
    load_env()
    key = os.environ.get("DATA_GO_KR_KEY", "").strip()
    if not key:
        raise SystemExit("DATA_GO_KR_KEY is missing")
    with requests.Session() as session:
        def day(first):
            """The first date from `first` on that has rows, and its rows."""
            for i in range(10):
                d = (datetime.strptime(first, "%Y%m%d") + timedelta(days=i)).strftime("%Y%m%d")
                rows = ask(session, key, basDt=d)
                if rows:
                    return d, {r["srtnCd"][-6:]: r for r in rows}
            return None, {}

        log.info("fields: %s", sorted((ask(session, key, basDt=day("20230102")[0]) or [{}])[0]))
        for first in ("20100104", "20150102", "20190102", "20191220", "20200102"):
            d, rows = day(first)
            log.info("from %s: first day with data %s, %d stocks", first, d, len(rows))

        recent = (datetime.now(KST) - timedelta(days=14)).strftime("%Y%m%d")
        (old_day, old), (mid_day, mid), (new_day, new) = day("20200102"), day("20240102"), day(recent)
        if not old or not mid or not new:
            raise SystemExit("A snapshot is empty; coverage is shorter than reported")
        gone = sorted(set(old) - set(new))
        listed = {r["code"] for r in (load_json("data/latest_flow.json", {}).get("stocks") or [])}
        log.info("%s to %s: %d stocks left the list, %d of them are in today's market file", old_day, new_day, len(gone), len(set(gone) & listed))

        def series(code, since):
            return [r for r in ask(session, key, likeSrtnCd=code, beginBasDt=since) if r["srtnCd"][-6:] == code]

        for code in [c for c in gone if c in mid][:CASES]:
            rows = sorted(series(code, "20240101"), key=lambda r: r["basDt"])
            if rows:
                log.info("delisted %s %s: last day %s, traded %s shares, growth since 2024 %.3f", code, rows[-1]["itmsNm"],
                         rows[-1]["basDt"], rows[-1]["trqu"], moves(rows)[rows[-1]["basDt"]])

        shares = {c: float(new[c]["lstgStCnt"]) / float(mid[c]["lstgStCnt"]) for c in set(mid) & set(new) if float(mid[c]["lstgStCnt"]) > 0}
        order = sorted(shares, key=lambda c: (shares[c], c))
        cases = [("fewer shares", c) for c in order if shares[c] <= 1 / SHARE_CHANGE][:CASES] + \
                [("more shares", c) for c in reversed(order) if shares[c] >= SHARE_CHANGE][:CASES] + [("no change", "005930")]
        agreed = 0
        for kind, code in cases:
            candles, _ = history.fetch_fchart_ohlcv(code)
            result = compare(series(code, mid_day), {r["date"].replace(".", ""): r["close"] for r in candles})
            ok = bool(result) and result["worstGapPct"] <= AGREE_PCT
            agreed += ok
            log.info("%s %s shares x%.2f: %s | %s", kind, code, shares.get(code, 1), "agrees" if ok else "DIFFERS", result)
        log.info("adjusted moves agree with Naver in %d of %d cases", agreed, len(cases))
    history.close_all_sessions()


if __name__ == "__main__":
    main()
