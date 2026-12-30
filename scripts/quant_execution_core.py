"""
Unified Execution, Risk & Protection Core (inspired by NautilusTrader & Freqtrade).

Single source of truth for risk parameters, cost/slippage net return math,
ATR volatility-targeted position sizing, intraday gap/dump entry timing,
Freqtrade-style StoplossGuard, and FreqUI risk-gauge coordinates.
Shared by both simulation (evolve_quant_loop.py) and live KIS execution (kis_auto_trader.py).
"""

import math
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))

# ── 단일 공통 전략·리스크 정책 (시뮬레이션 ↔ 실전 100% 동기화) ──
EXECUTION_POLICY = {
    "roundTripCostPct": 0.35,
    "stopLossPct": -7.0,
    "partial1ActivatePct": 12.0,
    "partial1Ratio": 0.35,
    "breakevenLockPct": 0.5,
    "partial2ActivatePct": 25.0,
    "partial2Ratio": 0.30,
    "atrPeriod": 20,
    "atrTrailActivatePct": 8.0,
    "atrTrailMult": 2.5,
    "atrTrailMinPct": 4.0,
    "atrTrailMaxPct": 11.0,
    "zombieCheckDays": 20,
    "zombieMinRetPct": 3.0,
    "winnerRideMinRetPct": 5.0,
    "hardMaxHoldDays": 60,
    "cooldownDays": 10,
    "maxCashAllocRatio": 0.25,
    "maxPerSector": 2,
    "maxPortfolioCorr": 0.72,
    "corrHaircutTh": 0.55,
    "maxMarketSpreadPct": 0.80,
    "maxLimitSpreadPct": 1.80,
    "maxGapUpPct": 5.0,
    "maxIntradaySurgePct": 7.0,
    "minIntradayVsOpenPct": -3.0,
    "pyramidFirstRatio": 0.60,
    "pyramidAddRatio": 0.40,
    # Off: the buy rule showed no edge over the market (docs/superpowers/specs/2026-12-30-trader-rule-study.md).
    "pyramidAddEnabled": False,
    "pyramidMinProfitPct": 3.0,
    "pyramidMaxProfitPct": 9.5,
    "atrTargetPct": 3.0,
    "volSizeMinMult": 0.60,
    "volSizeMaxMult": 1.35,
    "portfolioDdReducePct": -4.0,
    "portfolioDdHaltPct": -7.0,
    "stoplossGuardLookbackDays": 7,
    "stoplossGuardMaxStops": 2,
}


def to_float_safe(v, default=0.0):
    try:
        n = float(str(v).replace(",", "").strip())
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def compute_net_return_pct(entry_price, exit_price, slippage_bp=0.0, cost_pct=None):
    """Nautilus-style deterministic net return accounting (round-trip fee/tax + slippage bp)."""
    ep = to_float_safe(entry_price, 0.0)
    xp = to_float_safe(exit_price, 0.0)
    if ep <= 0 or xp <= 0:
        return 0.0
    c_pct = EXECUTION_POLICY["roundTripCostPct"] if cost_pct is None else float(cost_pct)
    gross = ((xp - ep) / ep) * 100.0
    slip_pct = to_float_safe(slippage_bp, 0.0) / 100.0
    return round(gross - c_pct - slip_pct, 2)


def calc_vol_targeted_budget(base_budget, atr_pct, dd_scale=1.0):
    """ATR volatility-targeted position sizing (1R risk parity) + drawdown/correlation multiplier."""
    target = EXECUTION_POLICY["atrTargetPct"]
    lo = EXECUTION_POLICY["volSizeMinMult"]
    hi = EXECUTION_POLICY["volSizeMaxMult"]
    eff_atr = to_float_safe(atr_pct, target)
    if eff_atr <= 0.5:
        eff_atr = target
    mult = max(lo, min(hi, target / eff_atr))
    return int(round(base_budget * mult * dd_scale)), round(mult, 2)


def check_intraday_entry_timing(price, open_price, prev_close, change_pct=None):
    """Intraday gap-up / surge chase & morning dump protection filter."""
    p = to_float_safe(price, 0.0)
    op = to_float_safe(open_price, 0.0)
    pc = to_float_safe(prev_close, 0.0)
    gap_pct = round(((op - pc) / pc) * 100.0, 2) if (op > 0 and pc > 0) else None
    vs_open_pct = round(((p - op) / op) * 100.0, 2) if (p > 0 and op > 0) else None
    day_chg = (
        to_float_safe(change_pct, None)
        if change_pct is not None
        else (round(((p - pc) / pc) * 100.0, 2) if (p > 0 and pc > 0) else None)
    )
    info = {"gapPct": gap_pct, "vsOpenPct": vs_open_pct, "dayChangePct": day_chg}

    if gap_pct is not None and gap_pct >= EXECUTION_POLICY["maxGapUpPct"]:
        return False, f"GAP_UP(+{gap_pct:.1f}%)", info
    if day_chg is not None and day_chg >= EXECUTION_POLICY["maxIntradaySurgePct"]:
        return False, f"INTRADAY_SURGE(+{day_chg:.1f}%)", info
    if vs_open_pct is not None and vs_open_pct <= EXECUTION_POLICY["minIntradayVsOpenPct"]:
        return False, f"INTRADAY_DUMP(시가대비 {vs_open_pct:.1f}%)", info
    return True, "OK", info


def evaluate_stoploss_guard(closed_trades, ref_date_str, lookback_days=None, max_stops=None):
    """Freqtrade StoplossGuard protection plugin.
    Pauses new buys if >= max_stops stop-loss exits occurred within lookback_days.
    """
    lb = int(EXECUTION_POLICY["stoplossGuardLookbackDays"] if lookback_days is None else lookback_days)
    mx = int(EXECUTION_POLICY["stoplossGuardMaxStops"] if max_stops is None else max_stops)
    try:
        ref_dt = datetime.strptime(str(ref_date_str)[:10].replace(".", "-"), "%Y-%m-%d").date()
    except ValueError:
        ref_dt = datetime.now(KST).date()
    cutoff_str = (ref_dt - timedelta(days=lb)).strftime("%Y-%m-%d")

    stop_keywords = ("STOP_LOSS", "T0_BREAK", "MA60_BREAK", "DISCLOSURE_DROP", "FLOW_THESIS_BREAK")
    recent_stops = []
    for t in (closed_trades or []):
        if not isinstance(t, dict):
            continue
        ex_dt = str(t.get("exitDate") or "").replace(".", "-")[:10]
        if not ex_dt or ex_dt < cutoff_str:
            continue
        ret = to_float_safe(t.get("finalRetPct"), 0.0)
        reason = str(t.get("exitReason") or "").upper()
        is_stop = (ret <= -3.0) or (ret < 0 and any(k in reason for k in stop_keywords))
        if is_stop:
            recent_stops.append({
                "code": str(t.get("code") or ""),
                "name": str(t.get("name") or t.get("code") or ""),
                "exitDate": ex_dt,
                "finalRetPct": round(ret, 2),
                "exitReason": str(t.get("exitReason") or ""),
            })

    triggered = len(recent_stops) >= mx
    lock_until = None
    if triggered:
        latest_stop = max(x["exitDate"] for x in recent_stops)
        try:
            lock_until = (datetime.strptime(latest_stop, "%Y-%m-%d").date() + timedelta(days=lb)).strftime("%Y-%m-%d")
        except ValueError:
            lock_until = None

    return {
        "triggered": triggered,
        "lookbackDays": lb,
        "maxStopsThreshold": mx,
        "recentStopCount": len(recent_stops),
        "recentStops": recent_stops[-5:],
        "lockUntilDate": lock_until,
        "summary": (
            f"최근 {lb}일 내 손절 {len(recent_stops)}회 발생 → 신규 매수 일시정지({lock_until}까지)"
            if triggered
            else f"정상 (최근 {lb}일 손절 {len(recent_stops)}/{mx}회)"
        ),
    }


def calc_position_gauge(entry_price, curr_price, stop_price, target1_pct=None):
    """FreqUI-style risk/reward gauge coordinates between stop-loss and 1st take-profit."""
    ep = to_float_safe(entry_price, 0.0)
    cp = to_float_safe(curr_price, 0.0)
    sp = to_float_safe(stop_price, 0.0)
    t1_pct = EXECUTION_POLICY["partial1ActivatePct"] if target1_pct is None else float(target1_pct)
    if ep <= 0 or cp <= 0:
        return {"gaugePct": 50.0, "toStopPct": None, "toTarget1Pct": None, "target1Price": 0}
    eff_stop = sp if sp > 0 else ep * (1.0 + EXECUTION_POLICY["stopLossPct"] / 100.0)
    t1_px = ep * (1.0 + t1_pct / 100.0)
    span = max(1e-6, t1_px - eff_stop)
    pct = max(0.0, min(100.0, ((cp - eff_stop) / span) * 100.0))
    return {
        "gaugePct": round(pct, 1),
        "toStopPct": round(((cp - eff_stop) / cp) * 100.0, 2),
        "toTarget1Pct": round(((t1_px - cp) / cp) * 100.0, 2),
        "target1Price": int(round(t1_px)),
    }


# ── KRX 공휴일·연말 휴장일 캘린더 (2026~2027) — 매매·연구 공통 단일 기준 ──
KRX_HOLIDAYS = {
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18", "2026-03-02",
    "2026-05-01", "2026-05-05", "2026-05-25", "2026-06-03", "2026-07-17", "2026-08-17",
    "2026-09-24", "2026-09-25", "2026-10-05", "2026-10-09", "2026-12-25", "2026-12-31",
    "2027-01-01", "2027-02-08", "2027-02-09", "2027-03-01", "2027-05-03", "2027-05-05",
    "2027-05-13", "2027-07-19", "2027-08-16", "2027-09-14", "2027-09-15",
    "2027-09-16", "2027-10-04", "2027-10-11", "2027-12-27", "2027-12-31",
}


def _as_kst(dt):
    if dt is None:
        return datetime.now(KST)
    return dt.astimezone(KST) if dt.tzinfo is not None else dt.replace(tzinfo=KST)


def is_krx_holiday(now_kst):
    return _as_kst(now_kst).strftime("%Y-%m-%d") in KRX_HOLIDAYS


def latest_closed_session(now_kst=None):
    """Latest KRX session (YYYY-MM-DD) whose close is final. Holds after midnight, on weekends and holidays."""
    dt = _as_kst(now_kst)
    day = dt if dt.hour >= 16 else dt - timedelta(days=1)
    while day.weekday() >= 5 or is_krx_holiday(day):
        day -= timedelta(days=1)
    return day.strftime("%Y-%m-%d")


def session_of(stamp):
    """Closed session described by a snapshot time: 'YYYY-MM-DD HH:MM:SS KST' or ISO 8601 with an offset."""
    text = str(stamp)
    if text.endswith(" KST"):
        return latest_closed_session(datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST))
    return latest_closed_session(datetime.fromisoformat(text))


def is_current_session(stamp, now_kst=None):
    """True when a snapshot covers the latest closed session. A missing or malformed time counts as old."""
    try:
        return session_of(stamp) >= latest_closed_session(now_kst)
    except ValueError:
        return False


def next_close_fill(bars, signal_date, closed_through):
    """First finished, actually traded close after the signal date.
    bars: ascending (date, close, volume). Returns (YYYY-MM-DD, close) or None while still pending."""
    signal = str(signal_date).replace(".", "-")
    for day, close, volume in bars:
        d = str(day).replace(".", "-")
        if signal < d <= closed_through and close > 0 and volume > 0:
            return d, float(close)
    return None


def is_upper_limit_locked(prev_close, close, low=None):
    """True when a KRX bar is locked at the +30% upper limit (closing-auction buys cannot fill)."""
    pc = to_float_safe(prev_close)
    cp = to_float_safe(close)
    if pc <= 0 or cp <= 0:
        return False
    if cp < pc * 1.295:
        return False
    if low is None:
        return True
    lp = to_float_safe(low)
    return lp >= cp * 0.999


def is_krx_market_hours(now_kst):
    """KRX 정규장 주문 허용 시간: 평일(비공휴일) 09:05 ~ 15:18 KST"""
    dt = _as_kst(now_kst)
    if dt.weekday() >= 5 or is_krx_holiday(dt):
        return False
    hm = dt.hour * 100 + dt.minute
    return 905 <= hm <= 1518


def get_research_window_status(now_kst=None):
    """Strict off-hours research isolation gate.
    - Trading weekdays 08:50 ~ 15:39 KST: HARD BLOCKED (trading-only window)
    - Trading weekdays 15:40 ~ 08:49 KST: ALLOWED (AFTER_HOURS)
    - Saturdays & Sundays (all day): ALLOWED (WEEKEND)
    - KRX Holidays (all day): ALLOWED (KRX_HOLIDAY)
    """
    dt = _as_kst(now_kst)
    if dt.weekday() >= 5:
        return True, "WEEKEND", "주말 전일 자율 연구 가동"
    if is_krx_holiday(dt):
        return True, "KRX_HOLIDAY", "KRX 휴장일 전일 자율 연구 가동"
    hm = dt.hour * 100 + dt.minute
    if 850 <= hm < 1540:
        return False, "MARKET_HOURS_BLOCKED", "정규장 매매 전용 시간(08:50~15:40 KST) — 연구 자동 차단"
    return True, "AFTER_HOURS", "장 마감 후·야간 자율 연구 가동"


def is_research_window(now_kst=None):
    allowed, _, _ = get_research_window_status(now_kst)
    return allowed

