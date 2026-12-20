import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

DEEP_PICKS_PATH = "data/deep_flow_picks.json"
LEDGER_PATH = "data/signal_ledger.json"

KST = timezone(timedelta(hours=9))
ROUND_TRIP_COST_PCT = 0.35        # 왕복 수수료·세금·슬리피지 보수적 차감
STOP_LOSS_PCT = -7.0              # 하드 손절
TRAIL_ACTIVATE_PCT = 12.0         # 트레일링 익절 발동 수익률
TRAIL_PULLBACK_PCT = -5.0         # 고점 대비 반락 청산폭
DEFAULT_MAX_HOLD_DAYS = 20        # 기본 시간 청산(거래일)
COOLDOWN_DAYS = 10                # 동일 종목 재진입 쿨다운(캘린더일)
MAX_OPEN_NORMAL = 15
MAX_OPEN_DEFENSIVE = 8
MAX_LEDGER_TRADES = 500           # 저장소 경량화 롤링 상한
REQUEST_DELAY_SEC = 0.16

DATE_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}$")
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
    cleaned = re.sub(r"[^\d\-]", "", str(text or ""))
    if not cleaned or cleaned == "-":
        return 0
    try:
        return int(cleaned)
    except ValueError:
        return 0


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return json.loads(raw) if raw else default
    except (OSError, json.JSONDecodeError):
        return default


class SimpleFrgnParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_table = False
        self.depth = 0
        self.in_tr = False
        self.in_td = False
        self.cell = []
        self.row = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        am = dict(attrs)
        if tag == "table":
            if not self.in_table and "type2" in am.get("class", "").split():
                self.in_table = True
                self.depth = 1
            elif self.in_table:
                self.depth += 1
        elif self.in_table and tag == "tr":
            self.in_tr = True
            self.row = []
        elif self.in_table and self.in_tr and tag == "td":
            self.in_td = True
            self.cell = []

    def handle_endtag(self, tag):
        if not self.in_table:
            return
        if tag == "td" and self.in_td:
            self.in_td = False
            self.row.append("".join(self.cell).strip())
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if len(self.row) == 9 and DATE_RE.match(self.row[0]):
                self.rows.append(self.row)
        elif tag == "table":
            self.depth -= 1
            if self.depth <= 0:
                self.in_table = False

    def handle_data(self, data):
        if self.in_td:
            self.cell.append(data)


def fetch_latest_stock_snapshot(code):
    """OPEN 보유 종목의 최신 종가·최근 5일 수급 조회 (1페이지)"""
    url = f"https://finance.naver.com/item/frgn.naver?code={code}&page=1"
    hdrs = dict(HEADERS)
    hdrs["Referer"] = f"https://finance.naver.com/item/frgn.naver?code={code}"
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("cp949", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    p = SimpleFrgnParser()
    p.feed(html)
    daily = []
    for cells in p.rows:
        close_p = parse_int(cells[1])
        vol = parse_int(cells[4])
        inst_q = parse_int(cells[5])
        frgn_q = parse_int(cells[6])
        if close_p <= 0:
            continue
        daily.append({
            "date": cells[0],
            "close": close_p,
            "volume": vol,
            "tradingValue": close_p * vol,
            "dualVal": (inst_q + frgn_q) * close_p,
        })
    if not daily:
        return None
    daily.sort(key=lambda x: x["date"])
    rec5 = daily[-5:]
    tot_val = sum(x["tradingValue"] for x in rec5)
    dual_sum = sum(x["dualVal"] for x in rec5)
    dual_int5 = ((dual_sum / tot_val) * 100.0) if tot_val > 0 else 0.0
    consec_sell = 0
    for r in reversed(daily[-5:]):
        if r["dualVal"] < 0:
            consec_sell += 1
        else:
            break

    return {
        "date": daily[-1]["date"],
        "close": daily[-1]["close"],
        "dualIntensity5d": round(dual_int5, 2),
        "consecDualSellDays": consec_sell,
        "dailyCloses": {x["date"]: x["close"] for x in daily},
    }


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
        p_l = 1.0 - p_w
        expectancy = round(p_w * avg_win - p_l * avg_loss, 2)

    # 누적 에쿼티 곡선 기반 MDD 계산 (동일 비중 가정)
    eq = 100.0
    peak = 100.0
    mdd = 0.0
    for t in sorted(closed_trades, key=lambda x: x.get("exitDate") or ""):
        r = to_num(t.get("netReturnPct"), 0.0)
        eq *= (1.0 + r / 100.0)
        if eq > peak:
            peak = eq
        dd = ((eq - peak) / peak) * 100.0
        if dd < mdd:
            mdd = dd

    exit_breakdown = {}
    for t in closed_trades:
        reason = t.get("exitReason") or "OTHER"
        exit_breakdown[reason] = exit_breakdown.get(reason, 0) + 1

    # 체크포인트(5일·20일·60일) 초과수익률 집계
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
    idx_latest = {
        "KOSPI": (mkt.get("KOSPI") or {}),
        "KOSDAQ": (mkt.get("KOSDAQ") or {}),
    }
    idx_dates_map = {
        k: [x["date"] for x in (idx_series.get(k) or []) if x.get("date")]
        for k in ("KOSPI", "KOSDAQ")
    }
    latest_market_date = (
        idx_latest["KOSPI"].get("latestDate")
        or idx_latest["KOSDAQ"].get("latestDate")
        or now_kst.strftime("%Y.%m.%d")
    )

    picks_by_code = {p["code"]: p for p in (deep.get("picks") or []) if p.get("code")}

    # 1. 기존 OPEN 거래 최신화 및 청산 규칙 판정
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

        # 오늘 심층 픽에 이미 있으면 재요청 생략, 없으면 1페이지 경량 조회
        snap = None
        if code in picks_by_code:
            p = picks_by_code[code]
            flows = p.get("recentDailyFlows") or []
            consec_sell = 0
            for f in reversed(flows[-5:]):
                if (to_num(f.get("foreignEok")) + to_num(f.get("instEok"))) < 0:
                    consec_sell += 1
                else:
                    break
            snap = {
                "date": flows[-1]["date"] if flows else latest_market_date,
                "close": to_num(p.get("price"), 0.0),
                "dualIntensity5d": to_num(p.get("recent5dDualIntensity"), 0.0),
                "consecDualSellDays": consec_sell,
            }
        else:
            snap = fetch_latest_stock_snapshot(code)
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

        # 5일·20일·60일 체크포인트 알파 기록
        if hold_days >= 5 and t.get("alpha5d") is None:
            t["alpha5d"] = alpha
            t["ret5dRealized"] = net_ret
        if hold_days >= 20 and t.get("alpha20d") is None:
            t["alpha20d"] = alpha
            t["ret20dRealized"] = net_ret
        if hold_days >= 60 and t.get("alpha60d") is None:
            t["alpha60d"] = alpha
            t["ret60dRealized"] = net_ret

        # 진입 당일에는 청산 판정하지 않음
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

    # 2. 신규 진입 (국면 한도·보유 상한·쿨다운 준수)
    open_codes = {t["code"] for t in trades if t.get("status") == "OPEN"}
    recent_closed_codes = {
        t["code"]
        for t in trades
        if t.get("status") == "CLOSED" and date_diff_calendar(t.get("exitDate", ""), latest_market_date) < COOLDOWN_DAYS
    }

    added_today = 0
    for p in (deep.get("picks") or []):
        if len(open_codes) >= max_open or added_today >= max_new:
            break
        code = p.get("code")
        if not code or code in open_codes or code in recent_closed_codes:
            continue
        if (p.get("safety") or {}).get("grade") == "DROP":
            continue
        # 최소 품질 기준: 심층 점수 55점 이상 & 5일 합산 순매수 플러스
        net5_eok = to_num(p.get("recent5dForeignEok")) + to_num(p.get("recent5dInstEok"))
        if to_num(p.get("deepScore")) < 55.0 or net5_eok <= 0:
            continue

        idx_key = p.get("indexKey") or ("KOSDAQ" if "닥" in str(p.get("market") or "") else "KOSPI")
        entry_idx = to_num((idx_latest.get(idx_key) or {}).get("close"), 0.0)
        entry_price = to_num(p.get("price"), 0.0)
        if entry_price <= 0:
            continue

        flows = p.get("recentDailyFlows") or []
        entry_date = flows[-1]["date"] if flows else latest_market_date
        vm = p.get("verifiedMetrics") or {}

        trades.append({
            "id": f"{entry_date.replace('.', '')}-{code}",
            "code": code,
            "name": p.get("name", ""),
            "market": p.get("market", ""),
            "indexKey": idx_key,
            "status": "OPEN",
            "entryDate": entry_date,
            "entryPrice": entry_price,
            "entryIndexClose": entry_idx,
            "entryRegime": regime,
            "stopLow60d": to_num(p.get("low60dPrice"), 0.0),
            "maxHoldDays": DEFAULT_MAX_HOLD_DAYS,
            "lastDate": entry_date,
            "lastPrice": entry_price,
            "maxPrice": entry_price,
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

    # 롤링 500건 유지 (OPEN 우선 보존 + 최신 CLOSED 순)
    open_list = [t for t in trades if t.get("status") == "OPEN"]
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
        f"[OK] {LEDGER_PATH} saved | updatedOpen={updated_open}, closedToday={closed_today}, "
        f"addedToday={added_today} | open={summary['openCount']}, closed={summary['closedCount']}, "
        f"winRate={summary['winRatePct']}%, avgAlpha={summary['avgAlphaPct']}%"
    )


if __name__ == "__main__":
    main()

