"""Record how the paper account does against the market. Rules: docs/superpowers/specs/2026-12-30-paper-scorecard.md

Research only: the trader never reads this file's output.
"""
import argparse
from datetime import date, datetime, timedelta

import collect_52w_history as history
from quant_common import get_logger, load_env, load_json, save_json, send_telegram
from quant_execution_core import KST, compute_net_return_pct, is_krx_holiday, latest_closed_session

LEDGER = "data/kis_trade_ledger.json"
OUT = "data/paper_scorecard.json"
CRITERIA = {"minMonths": 6, "minTrades": 50, "maxDrawdownPct": -10.0}  # fixed before the first result
INDEXES = ("KOSPI", "KOSDAQ")

log = get_logger("paper_scorecard")


def close_on(symbol, session, exact=False):
    """Close on that day. A halted stock keeps its last close; an index must have the day itself."""
    rows, _ = history.fetch_fchart_ohlcv(symbol, count=30)
    rows = [r for r in rows if r["date"].replace(".", "-") <= session]
    if not rows or (exact and rows[-1]["date"].replace(".", "-") != session):
        raise SystemExit(f"No {symbol} close for {session}. Nothing recorded.")
    return float(rows[-1]["close"])


def equity(ledger, price):
    """Account value at the closes. The last balance may be hours old, but holdings only change when the trader ran."""
    # shortcut: an order sent in the day's very last run shows up a day later; read the balance again if that matters.
    holdings = ledger["liveHoldings"]
    cash = ledger["accountSummary"]["totalEvalAmt"] - sum(h["evalAmt"] for h in holdings)
    return round(cash + sum(h["qty"] * price(h["code"]) for h in holdings))


def closed_trades(ledger, start):
    """Fully sold positions bought after the start day, with partial sales weighted by quantity."""
    out = []
    for t in ledger.get("closedTrades") or []:
        if t["entryDate"] <= start:
            continue
        sales = [(o.get("filledQty") or o["qty"], o.get("avgFillPrice") or o["refPrice"]) for o in ledger.get("orders") or []
                 if o.get("side") == "sell" and o.get("status") in ("SENT", "FILLED") and o["code"] == t["code"]
                 and t["entryDate"] <= o["date"] <= t["exitDate"]]
        price = sum(q * p for q, p in sales) / sum(q for q, _ in sales) if sales else t["exitPrice"]
        out.append({"code": t["code"], "name": t["name"], "entryDate": t["entryDate"], "exitDate": t["exitDate"],
                    "netPct": round(compute_net_return_pct(t["entryPrice"], price), 2)})
    return out


def merge(old, new, key):
    """The ledger drops its oldest rows, so the ones already recorded are kept."""
    rows = {tuple(r[k] for k in key): r for r in old + new}
    return [rows[k] for k in sorted(rows)]


def change(days, field):
    return round((days[-1][field] / days[0][field] - 1) * 100, 2)


def returns(days):
    return {"accountPct": change(days, "equity"), "kospiPct": change(days, "KOSPI"), "kosdaqPct": change(days, "KOSDAQ")}


def summarize(days, trades):
    peak, worst = 0, 0.0
    for d in days:
        peak = max(peak, d["equity"])
        worst = min(worst, (d["equity"] / peak - 1) * 100)
    nets = [t["netPct"] for t in trades]
    return {**returns(days), "maxDrawdownPct": round(worst, 2), "trades": len(nets),
            "winRatePct": round(sum(n > 0 for n in nets) / len(nets) * 100, 1) if nets else None,
            "avgNetPct": round(sum(nets) / len(nets), 2) if nets else None}


def months_later(day, months):
    y, m = divmod(day.month - 1 + months, 12)
    first = date(day.year + y, m + 1, 1)
    return min(first + timedelta(days=day.day - 1), (first + timedelta(days=31)).replace(day=1) - timedelta(days=1))


def judge(days, s):
    """The one verdict, or None while the record is too short."""
    if days[-1]["date"] < months_later(date.fromisoformat(days[0]["date"]), CRITERIA["minMonths"]).isoformat() \
            or s["trades"] < CRITERIA["minTrades"]:
        return None
    beat = s["accountPct"] > max(s["kospiPct"], s["kosdaqPct"])
    calm = s["maxDrawdownPct"] >= CRITERIA["maxDrawdownPct"]
    return {"date": days[-1]["date"], "passed": beat and calm, "beatIndexes": beat, "drawdownOk": calm, **s}


def week_of(day):
    return "%d-W%02d" % date.fromisoformat(day).isocalendar()[:2]


def weekly(days):
    """Return of each finished week, measured from the last record before it."""
    nxt = date.fromisoformat(days[-1]["date"]) + timedelta(days=1)
    while nxt.weekday() >= 5 or is_krx_holiday(datetime(nxt.year, nxt.month, nxt.day)):
        nxt += timedelta(days=1)
    out = []
    for week in sorted({week_of(d["date"]) for d in days}):
        last = max(i for i, d in enumerate(days) if week_of(d["date"]) == week)
        before = [i for i, d in enumerate(days) if week_of(d["date"]) < week]
        # The first week has no earlier record when it holds only the starting day.
        if week != week_of(nxt.isoformat()) and (before or last):
            out.append({"week": week, "to": days[last]["date"], **returns(days[before[-1] if before else 0:last + 1])})
    return out


def update(book, session, value, closes, trades):
    days = merge(book.get("days") or [], [{"date": session, "equity": value, **closes}], ("date",))
    trades = merge(book.get("trades") or [], trades, ("exitDate", "code", "entryDate"))
    summary = summarize(days, trades)
    return {**book, "start": days[0]["date"], "criteria": CRITERIA, "summary": summary, "weeks": weekly(days),
            "verdict": book.get("verdict") or judge(days, summary), "days": days, "trades": trades}


def message(book):
    s, w, v = book["summary"], book["weeks"][-1], book["verdict"]
    row = "계좌 {accountPct:+.2f}% | 코스피 {kospiPct:+.2f}% | 코스닥 {kosdaqPct:+.2f}%"
    ready = months_later(date.fromisoformat(book["start"]), CRITERIA["minMonths"])
    lines = [f"📒 모의투자 주간 성적표 ({w['to']})", "", "이번 주", row.format(**w), "", f"시작 이후 ({book['start']}~)", row.format(**s),
             f"최대 하락폭 {s['maxDrawdownPct']:.2f}% (기준 {CRITERIA['maxDrawdownPct']:.0f}% 이내)",
             f"청산 거래 {s['trades']}건" + (f", 승률 {s['winRatePct']}%, 평균 {s['avgNetPct']:+.2f}%" if s["trades"] else ""), ""]
    if v:
        lines.append(f"실계좌 검토 기준: {'통과' if v['passed'] else '미통과'} ({v['date']} 판정, 고정)")
    else:
        lines.append(f"실계좌 검토 기준: 아직 판정 전 (거래 {s['trades']}/{CRITERIA['minTrades']}건, {ready} 이후)")
    return "\n".join(lines)


def main(send=False):
    load_env()
    ledger, book = load_json(LEDGER, {}, strict=True), load_json(OUT, {}, strict=True)
    if ledger.get("env") != "VTS" or (ledger.get("accountSummary") or {}).get("source") != "KIS_VTS_LIVE":
        raise SystemExit("No live paper account balance. Nothing recorded.")
    session = latest_closed_session()
    try:
        closes = {name: close_on(name, session, exact=True) for name in INDEXES}
        value = equity(ledger, lambda code: close_on(code, session))
    finally:
        history.close_all_sessions()
    book = update(book, session, value, closes, closed_trades(ledger, book.get("start") or session))
    due = book["weeks"] and book["weeks"][-1]["week"] != book.get("reportedWeek")
    if send and due and send_telegram(message(book)):
        book["reportedWeek"] = book["weeks"][-1]["week"]
    save_json(OUT, {**book, "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")})
    log.info("%s equity=%d %s verdict=%s", session, value, book["summary"], book["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="send the weekly Telegram summary when a week is complete")
    main(send=parser.parse_args().send)
