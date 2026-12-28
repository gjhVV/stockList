import html as html_lib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_execution_core import latest_closed_session, next_close_fill  # noqa: E402

DEEP_PICKS_PATH = "data/deep_flow_picks.json"
LEDGER_PATH = "data/signal_ledger.json"

KST = timezone(timedelta(hours=9))
ROUND_TRIP_COST_PCT = 0.35
STOP_LOSS_PCT = -7.0
TRAIL_ACTIVATE_PCT = 12.0
TRAIL_PULLBACK_PCT = -5.0
DEFAULT_MAX_HOLD_DAYS = 20
COOLDOWN_DAYS = 10
MAX_OPEN_NORMAL = 15
MAX_OPEN_DEFENSIVE = 8
MAX_LEDGER_TRADES = 500
MIN_ENTRY_DEEP_SCORE = 45.0
REQUEST_DELAY_SEC = 0.14

DATE_DOT_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")
TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}


def to_num(val, default=0.0):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def parse_int(text):
    if isinstance(text, (int, float)) and math.isfinite(text):
        return int(round(text))
    cleaned = re.sub(r"[^\d.\-]", "", str(text or ""))
    if not cleaned or cleaned in ("-", ".", "-."):
        return 0
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return 0


def normalize_date_dot(raw):
    m = DATE_ANY_RE.search(str(raw or ""))
    return f"{m.group(1)}.{m.group(2)}.{m.group(3)}" if m else ""


def strip_html(raw):
    return " ".join(html_lib.unescape(TAG_RE.sub(" ", raw or "")).split())


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return json.loads(raw) if raw else default
    except (OSError, json.JSONDecodeError):
        return default


def count_recent_consec_dual_sell(flows):
    consec = 0
    for f in reversed((flows or [])[-5:]):
        if (to_num(f.get("foreignEok")) + to_num(f.get("instEok"))) < 0:
            consec += 1
        else:
            break
    return consec


def fetch_latest_stock_snapshot(code, now_kst):
    """OPEN 보유 종목의 최신 종가·최근 5일 수급 조회 (모바일 API 우선 + 정규식 폴백)"""
    daily = []
    bizdate = now_kst.strftime("%Y%m%d")
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"
    hdrs = dict(HEADERS)
    hdrs["Referer"] = ref

    for url in (
        f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=10&bizdate={bizdate}",
        f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=10",
    ):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            items = data if isinstance(data, list) else (data.get("dealTrendInfos") or data.get("result") or [])
            for row in items:
                if not isinstance(row, dict):
                    continue
                d_dot = normalize_date_dot(row.get("bizdate") or row.get("localTradedAt"))
                close_p = parse_int(row.get("closePrice"))
                vol = parse_int(row.get("accumulatedTradingVolume"))
                inst_q = parse_int(row.get("organPureBuyQuant"))
                frgn_q = parse_int(row.get("foreignerPureBuyQuant"))
                if d_dot and close_p > 0:
                    daily.append({
                        "date": d_dot,
                        "close": close_p,
                        "volume": vol,
                        "tradingValue": close_p * vol,
                        "dualVal": (inst_q + frgn_q) * close_p,
                    })
            if daily:
                break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue

    if not daily:
        try:
            url_pc = f"https://finance.naver.com/item/frgn.naver?code={code}&page=1"
            hdrs_pc = dict(HEADERS)
            hdrs_pc["Referer"] = f"https://finance.naver.com/item/frgn.naver?code={code}"
            req = urllib.request.Request(url_pc, headers=hdrs_pc)
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("cp949", errors="replace")
            for tr_inner in TR_RE.findall(html):
                tds = [strip_html(c) for c in TD_RE.findall(tr_inner)]
                if len(tds) < 7 or not DATE_DOT_RE.match(tds[0]):
                    continue
                close_p = parse_int(tds[1])
                vol = parse_int(tds[4])
                inst_q = parse_int(tds[5])
                frgn_q = parse_int(tds[6])
                if close_p > 0:
                    daily.append({
                        "date": tds[0],
                        "close": close_p,
                        "volume": vol,
                        "tradingValue": close_p * vol,
                        "dualVal": (inst_q + frgn_q) * close_p,
                    })
        except (urllib.error.URLError, TimeoutError, OSError):
            return None

    if not daily:
        return None

    by_date = {x["date"]: x for x in daily}
    chron = sorted(by_date.values(), key=lambda x: x["date"])
    rec5 = chron[-5:]
    tot_val = sum(x["tradingValue"] for x in rec5)
    dual_sum = sum(x["dualVal"] for x in rec5)
    dual_int5 = ((dual_sum / tot_val) * 100.0) if tot_val > 0 else 0.0
    consec_sell = 0
    for r in reversed(chron[-5:]):
        if r["dualVal"] < 0:
            consec_sell += 1
        else:
            break

    return {
        "date": chron[-1]["date"],
        "close": chron[-1]["close"],
        "dualIntensity5d": round(dual_int5, 2),
        "consecDualSellDays": consec_sell,
        "bars": [(x["date"], x["close"], x["volume"]) for x in chron],
    }


def fill_pending_trade(trade, bars, index_series, closed_through):
    """Enter at the first close after the signal; the signal day's own close is not tradable."""
    fill = next_close_fill(bars, trade["signalDate"], closed_through)
    if not fill:
        return False
    day = fill[0].replace("-", ".")
    trade.update(
        status="OPEN", entryDate=day, entryPrice=fill[1], lastDate=day, lastPrice=fill[1], maxPrice=fill[1],
        entryIndexClose=next((to_num(x.get("close")) for x in index_series if x.get("date") == day), 0.0),
    )
    return True


def date_diff_calendar(d1_str, d2_str):
    try:
        d1 = datetime.strptime(d1_str, "%Y.%m.%d").date()
        d2 = datetime.strptime(d2_str, "%Y.%m.%d").date()
        return max(0, (d2 - d1).days)
    except ValueError:
        return 0


def trading_days_between(entry_date, current_date, idx_dates):
    if not idx_dates:
        return max(0, int(date_diff_calendar(entry_date, current_date) * 5 / 7))
    return sum(1 for d in idx_dates if entry_date < d <= current_date)


def calc_summary(trades):
    open_trades = [t for t in trades if t.get("status") == "OPEN"]
    closed_trades = [t for t in trades if t.get("status") == "CLOSED"]

    wins = [t for t in closed_trades if to_num(t.get("netReturnPct"), 0.0) > 0]
    losses = [t for t in closed_trades if to_num(t.get("netReturnPct"), 0.0) <= 0]

    win_rate = round((len(wins) / len(closed_trades)) * 100.0, 1) if closed_trades else None
    avg_ret = round(sum(to_num(t.get("netReturnPct"), 0.0) for t in closed_trades) / len(closed_trades), 2) if closed_trades else None
    avg_alpha = round(sum(to_num(t.get("alphaPct"), 0.0) for t in closed_trades) / len(closed_trades), 2) if closed_trades else None

    avg_win = (sum(to_num(t.get("netReturnPct"), 0.0) for t in wins) / len(wins)) if wins else 0.0
    avg_loss = abs(sum(to_num(t.get("netReturnPct"), 0.0) for t in losses) / len(losses)) if losses else 0.0
    payoff_ratio = round(avg_win / avg_loss, 2) if (wins and losses and avg_loss > 0) else None

    expectancy = None
    if closed_trades:
        p_w = len(wins) / len(closed_trades)
        expectancy = round(p_w * avg_win - (1.0 - p_w) * avg_loss, 2)

    eq, peak, mdd = 100.0, 100.0, 0.0
    for t in sorted(closed_trades, key=lambda x: x.get("exitDate") or ""):
        eq *= (1.0 + to_num(t.get("netReturnPct"), 0.0) / 100.0)
        if eq > peak:
            peak = eq
        dd = ((eq - peak) / peak) * 100.0
        if dd < mdd:
            mdd = dd

    exit_breakdown = {}
    for t in closed_trades:
        reason = t.get("exitReason") or "OTHER"
        exit_breakdown[reason] = exit_breakdown.get(reason, 0) + 1

    checkpoints = {}
    for cp in ("5d", "20d", "60d"):
        key = f"alpha{cp}"
        vals = [to_num(t.get(key)) for t in trades if t.get(key) is not None]
        checkpoints[cp] = {
            "count": len(vals),
            "avgAlphaPct": round(sum(vals) / len(vals), 2) if vals else None,
        }

    open_avg_ret = round(sum(to_num(t.get("netReturnPct"), 0.0) for t in open_trades) / len(open_trades), 2) if open_trades else None
    open_avg_alpha = round(sum(to_num(t.get("alphaPct"), 0.0) for t in open_trades) / len(open_trades), 2) if open_trades else None

    return {
        "totalCount": len(trades),
        "openCount": len(open_trades),
        "pendingCount": sum(1 for t in trades if t.get("status") == "PENDING"),
        "closedCount": len(closed_trades),
        "winRatePct": win_rate,
        "avgNetReturnPct": avg_ret,
        "avgAlphaPct": avg_alpha,
        "avgWinPct": round(avg_win, 2) if wins else None,
        "avgLossPct": round(-avg_loss, 2) if losses else None,
        "payoffRatio": payoff_ratio,
        "expectancyPct": expectancy,
        "maxDrawdownPct": round(mdd, 2) if closed_trades else None,
        "openAvgNetReturnPct": open_avg_ret,
        "openAvgAlphaPct": open_avg_alpha,
        "exitBreakdown": exit_breakdown,
        "checkpoints": checkpoints,
    }


def main():
    now_kst = datetime.now(KST)
    deep = load_json(DEEP_PICKS_PATH, {})
    if not deep or not isinstance(deep, dict):
        print("[SKIP] deep_flow_picks.json not found.")
        return

    ledger = load_json(LEDGER_PATH, {"trades": []})
    trades = list(ledger.get("trades") or [])

    mkt = deep.get("marketContext") or {}
    regime = mkt.get("regime", "NEUTRAL")
    max_new = int(to_num(mkt.get("recommendedMaxNewEntries"), 4))
    max_open = MAX_OPEN_DEFENSIVE if regime == "DEFENSIVE" else MAX_OPEN_NORMAL

    idx_series = mkt.get("series") or {}
    idx_latest = {"KOSPI": (mkt.get("KOSPI") or {}), "KOSDAQ": (mkt.get("KOSDAQ") or {})}
    idx_dates_map = {
        k: [x["date"] for x in (idx_series.get(k) or []) if x.get("date")]
        for k in ("KOSPI", "KOSDAQ")
    }
    latest_market_date = (
        idx_latest["KOSPI"].get("latestDate")
        or idx_latest["KOSDAQ"].get("latestDate")
        or now_kst.strftime("%Y.%m.%d")
    )

    picks = list(deep.get("picks") or [])
    picks_by_code = {p["code"]: p for p in picks if p.get("code")}

    closed_through = latest_closed_session(now_kst)
    for t in trades:
        if t.get("status") == "PENDING":
            snap = fetch_latest_stock_snapshot(t["code"], now_kst)
            time.sleep(REQUEST_DELAY_SEC)
            fill_pending_trade(t, (snap or {}).get("bars") or [], idx_series.get(t["indexKey"]) or [], closed_through)

    updated_open = 0
    closed_today = 0
    for t in trades:
        if t.get("status") != "OPEN":
            continue

        code = t["code"]
        idx_key = t.get("indexKey") or ("KOSDAQ" if "닥" in str(t.get("market") or "") else "KOSPI")
        idx_now_close = to_num((idx_latest.get(idx_key) or {}).get("close"), 0.0)
        entry_price = to_num(t.get("entryPrice"), 0.0)
        entry_idx = to_num(t.get("entryIndexClose"), 0.0)

        snap = None
        if code in picks_by_code:
            p = picks_by_code[code]
            flows = p.get("recentDailyFlows") or []
            snap = {
                "date": flows[-1]["date"] if flows else latest_market_date,
                "close": to_num(p.get("price"), 0.0),
                "dualIntensity5d": to_num(p.get("recent5dDualIntensity"), 0.0),
                "consecDualSellDays": count_recent_consec_dual_sell(flows),
            }
        else:
            snap = fetch_latest_stock_snapshot(code, now_kst)
            time.sleep(REQUEST_DELAY_SEC)

        if not snap or snap["close"] <= 0 or entry_price <= 0:
            continue

        updated_open += 1
        cur_date = snap["date"]
        cur_price = snap["close"]
        gross_ret = ((cur_price - entry_price) / entry_price) * 100.0
        net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
        idx_ret = round(((idx_now_close - entry_idx) / entry_idx) * 100.0, 2) if (entry_idx > 0 and idx_now_close > 0) else 0.0
        alpha = round(net_ret - idx_ret, 2)

        max_price = max(to_num(t.get("maxPrice"), entry_price), cur_price)
        max_ret = round(((max_price - entry_price) / entry_price) * 100.0, 2)
        pullback_from_high = round(((cur_price - max_price) / max_price) * 100.0, 2) if max_price > 0 else 0.0
        hold_days = trading_days_between(t["entryDate"], cur_date, idx_dates_map.get(idx_key) or [])

        t["lastDate"] = cur_date
        t["lastPrice"] = cur_price
        t["maxPrice"] = max_price
        t["maxReturnPct"] = max_ret
        t["holdTradingDays"] = hold_days
        t["grossReturnPct"] = round(gross_ret, 2)
        t["netReturnPct"] = net_ret
        t["indexReturnPct"] = idx_ret
        t["alphaPct"] = alpha

        if hold_days >= 5 and t.get("alpha5d") is None:
            t["alpha5d"] = alpha
            t["ret5dRealized"] = net_ret
        if hold_days >= 20 and t.get("alpha20d") is None:
            t["alpha20d"] = alpha
            t["ret20dRealized"] = net_ret
        if hold_days >= 60 and t.get("alpha60d") is None:
            t["alpha60d"] = alpha
            t["ret60dRealized"] = net_ret

        if cur_date <= t["entryDate"]:
            continue

        stop_low = to_num(t.get("stopLow60d"), 0.0)
        max_hold = int(to_num(t.get("maxHoldDays"), DEFAULT_MAX_HOLD_DAYS))
        exit_reason = None

        if net_ret <= STOP_LOSS_PCT or (stop_low > 0 and cur_price < stop_low):
            exit_reason = "STOP_LOSS"
        elif snap["consecDualSellDays"] >= 3 and snap["dualIntensity5d"] < 0:
            exit_reason = "FLOW_EXIT"
        elif max_ret >= TRAIL_ACTIVATE_PCT and pullback_from_high <= TRAIL_PULLBACK_PCT:
            exit_reason = "TRAIL_TAKE"
        elif hold_days >= max_hold:
            exit_reason = "TIME_STOP"

        if exit_reason:
            t["status"] = "CLOSED"
            t["exitDate"] = cur_date
            t["exitPrice"] = cur_price
            t["exitReason"] = exit_reason
            closed_today += 1

    open_codes = {t["code"] for t in trades if t.get("status") in ("OPEN", "PENDING")}
    recent_closed_codes = {
        t["code"]
        for t in trades
        if t.get("status") == "CLOSED" and date_diff_calendar(t.get("exitDate", ""), latest_market_date) < COOLDOWN_DAYS
    }

    skip_stats = {"dup_or_cool": 0, "safety_drop": 0, "low_score": 0, "neg_flow": 0, "consec_sell": 0}
    top_score = max((to_num(p.get("deepScore"), 0.0) for p in picks), default=0.0)
    pos_net5_cnt = sum(1 for p in picks if (to_num(p.get("recent5dForeignEok")) + to_num(p.get("recent5dInstEok"))) > 0)

    added_today = 0
    for p in picks:
        if len(open_codes) >= max_open or added_today >= max_new:
            break
        code = p.get("code")
        if not code or code in open_codes or code in recent_closed_codes:
            skip_stats["dup_or_cool"] += 1
            continue
        if (p.get("safety") or {}).get("grade") == "DROP":
            skip_stats["safety_drop"] += 1
            continue

        score = to_num(p.get("deepScore"), 0.0)
        if score < MIN_ENTRY_DEEP_SCORE:
            skip_stats["low_score"] += 1
            continue

        net5_eok = to_num(p.get("recent5dForeignEok")) + to_num(p.get("recent5dInstEok"))
        int20 = to_num(p.get("recent20dDualIntensity"), 0.0)
        if net5_eok <= 0 and int20 <= 0:
            skip_stats["neg_flow"] += 1
            continue

        flows = p.get("recentDailyFlows") or []
        if count_recent_consec_dual_sell(flows) >= 3:
            skip_stats["consec_sell"] += 1
            continue

        idx_key = p.get("indexKey") or ("KOSDAQ" if "닥" in str(p.get("market") or "") else "KOSPI")
        signal_price = to_num(p.get("price"), 0.0)
        if signal_price <= 0:
            continue

        # Flow rows can lag the index; dating the signal by the newer one prevents a fill in the past.
        signal_date = max(flows[-1]["date"], latest_market_date) if flows else latest_market_date
        vm = p.get("verifiedMetrics") or {}

        trades.append({
            "id": f"{signal_date.replace('.', '')}-{code}",
            "code": code,
            "name": p.get("name", ""),
            "market": p.get("market", ""),
            "indexKey": idx_key,
            "status": "PENDING",
            "signalDate": signal_date,
            "signalPrice": signal_price,
            "entryRule": "NEXT_SESSION_CLOSE",
            "entryDate": None,
            "entryPrice": None,
            "entryIndexClose": None,
            "entryRegime": regime,
            "stopLow60d": to_num(p.get("low60dPrice"), 0.0),
            "maxHoldDays": DEFAULT_MAX_HOLD_DAYS,
            "lastDate": signal_date,
            "lastPrice": signal_price,
            "maxPrice": None,
            "maxReturnPct": 0.0,
            "holdTradingDays": 0,
            "grossReturnPct": 0.0,
            "netReturnPct": round(-ROUND_TRIP_COST_PCT, 2),
            "indexReturnPct": 0.0,
            "alphaPct": round(-ROUND_TRIP_COST_PCT, 2),
            "alpha5d": None,
            "alpha20d": None,
            "alpha60d": None,
            "exitDate": None,
            "exitPrice": None,
            "exitReason": None,
            "entryMetrics": {
                "deepScore": p.get("deepScore"),
                "launchSimPct": p.get("launchSimPct"),
                "rs5d": p.get("rs5d"),
                "rs20d": p.get("rs20d"),
                "volSurgeRatio": p.get("volSurgeRatio"),
                "recent5dDualIntensity": p.get("recent5dDualIntensity"),
                "deltaDualIntensity": vm.get("deltaDualIntensity"),
                "safetyGrade": (p.get("safety") or {}).get("grade", "SAFE"),
            },
        })
        open_codes.add(code)
        added_today += 1

    open_list = [t for t in trades if t.get("status") in ("OPEN", "PENDING")]
    closed_list = sorted(
        [t for t in trades if t.get("status") == "CLOSED"],
        key=lambda x: x.get("exitDate") or "",
        reverse=True,
    )
    trades = open_list + closed_list[:max(0, MAX_LEDGER_TRADES - len(open_list))]

    summary = calc_summary(trades)
    out = {
        "updatedAt": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "latestMarketDate": latest_market_date,
        "regime": regime,
        "rules": {
            "minEntryDeepScore": MIN_ENTRY_DEEP_SCORE,
            "roundTripCostPct": ROUND_TRIP_COST_PCT,
            "stopLossPct": STOP_LOSS_PCT,
            "trailActivatePct": TRAIL_ACTIVATE_PCT,
            "trailPullbackPct": TRAIL_PULLBACK_PCT,
            "defaultMaxHoldDays": DEFAULT_MAX_HOLD_DAYS,
            "cooldownDays": COOLDOWN_DAYS,
        },
        "summary": summary,
        "trades": trades,
    }

    os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] {LEDGER_PATH} saved | picks={len(picks)}(topScore={top_score}, posNet5={pos_net5_cnt}) | "
        f"updatedOpen={updated_open}, closedToday={closed_today}, addedToday={added_today}, skipped={skip_stats} | "
        f"open={summary['openCount']}, closed={summary['closedCount']}, "
        f"winRate={summary['winRatePct']}%, avgAlpha={summary['avgAlphaPct']}%"
    )


if __name__ == "__main__":
    main()
