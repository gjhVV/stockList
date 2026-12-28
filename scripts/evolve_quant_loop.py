import gzip
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_execution_core import (  # noqa: E402
    EXECUTION_POLICY,
    calc_position_gauge,
    evaluate_stoploss_guard,
    latest_closed_session,
    next_close_fill,
)
from quant_indicators import (  # noqa: E402
    compute_quantstats_tearsheet,
    compute_watchdog_indicators,
    fit_hmm_market_regime,
)

KST = timezone(timedelta(hours=9))

SIM_JSON = "data/low52_t0_similarity.json"
PULLBACK_JSON = "data/high52_pullback.json"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
LATEST_FLOW_JSON = "data/latest_flow.json"
MY_HOLDINGS_JSON = "data/my_holdings.json"
RAW_52W_GZ = "data/raw_52w_daily.json.gz"
LEDGER_JSON = "data/t0_sim_ledger.json"
LEGACY_LEDGER_JSON = "data/signal_ledger.json"
OUT_REPORT = "data/evolution_report.json"

# ── 리스크·청산·분할익절 파라미터 (quant_execution_core 단일 정책 동기화) ──
ROUND_TRIP_COST_PCT = EXECUTION_POLICY["roundTripCostPct"]
STOP_LOSS_PCT = EXECUTION_POLICY["stopLossPct"]
T0_BREAK_BUFFER = 0.99
MA60_BREAK_BUFFER = 0.99

# 1·2차 분할 익절 + 본전 잠금
PARTIAL_1_ACTIVATE_PCT = EXECUTION_POLICY["partial1ActivatePct"]
PARTIAL_1_RATIO = EXECUTION_POLICY["partial1Ratio"]
BREAKEVEN_LOCK_PCT = EXECUTION_POLICY["breakevenLockPct"]
PARTIAL_2_ACTIVATE_PCT = EXECUTION_POLICY["partial2ActivatePct"]
PARTIAL_2_RATIO = EXECUTION_POLICY["partial2Ratio"]

# ATR(20) 변동성 적응형 트레일링 (Chandelier Exit)
ATR_PERIOD = EXECUTION_POLICY["atrPeriod"]
ATR_TRAIL_ACTIVATE_PCT = EXECUTION_POLICY["atrTrailActivatePct"]
ATR_TRAIL_MULT = EXECUTION_POLICY["atrTrailMult"]
ATR_TRAIL_MIN_PCT = EXECUTION_POLICY["atrTrailMinPct"]
ATR_TRAIL_MAX_PCT = EXECUTION_POLICY["atrTrailMaxPct"]

# 조건부 타임스탑 (좀비 컷 vs 위너 연장 보유)
ZOMBIE_CHECK_DAYS = EXECUTION_POLICY["zombieCheckDays"]
ZOMBIE_MIN_RET_PCT = EXECUTION_POLICY["zombieMinRetPct"]
WINNER_RIDE_MIN_RET_PCT = EXECUTION_POLICY["winnerRideMinRetPct"]
HARD_MAX_HOLD_DAYS = EXECUTION_POLICY["hardMaxHoldDays"]

# 진입 제어
MIN_ENTRY_VAL_EOK = 10.0
MAX_KOSDAQ_PER_TRACK_PER_DAY = 2
DISCLOSURE_DANGER_DAYS = 14

TRACKS = ("CHAMPION_SIM", "CHALLENGER_HYBRID", "TRACK_B_PULLBACK")
ALL_REPORT_TRACKS = ("CHAMPION_SIM", "CHALLENGER_HYBRID", "TRACK_B_PULLBACK", "MY_HOLDING")

REGIME_QUOTAS = {
    "RISK_ON": {"CHAMPION_SIM": 3, "CHALLENGER_HYBRID": 2, "TRACK_B_PULLBACK": 3},
    "NEUTRAL": {"CHAMPION_SIM": 3, "CHALLENGER_HYBRID": 3, "TRACK_B_PULLBACK": 2},
    "RISK_OFF": {"CHAMPION_SIM": 0, "CHALLENGER_HYBRID": 0, "TRACK_B_PULLBACK": 0},
}

DANGER_DISCLOSURE_KEYWORDS = (
    "유상증자", "전환사채", "신주인수권부사채", "교환사채", "감자결정", "자본감소",
    "배임", "횡령", "불성실공시", "상장적격성", "회생절차", "매매거래정지",
    "관리종목지정", "상장폐지", "정리매매",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9",
}

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')
DATE_ANY_RE = re.compile(r"(\d{4})[.\-]?(\d{2})[.\-]?(\d{2})")


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def to_float(v, default=0.0):
    try:
        n = float(str(v).replace(",", "").strip())
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def parse_int(v):
    return int(round(to_float(v, 0.0)))


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def load_t0_ledger(now_str):
    if os.path.exists(LEDGER_JSON):
        data = load_json(LEDGER_JSON, {"updatedAt": now_str, "positions": []})
        if not isinstance(data.get("positions"), list):
            data["positions"] = []
        return data, False

    legacy = load_json(LEGACY_LEDGER_JSON, {})
    legacy_pos = legacy.get("positions") if isinstance(legacy, dict) else None
    if isinstance(legacy_pos, list) and legacy_pos:
        return {
            "updatedAt": now_str,
            "migratedFrom": LEGACY_LEDGER_JSON,
            "positions": legacy_pos,
        }, True

    return {"updatedAt": now_str, "positions": []}, False


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    m = n // 2
    return float(s[m]) if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def fetch_json_api(url, referer="https://m.stock.naver.com/"):
    hdrs = dict(HEADERS)
    hdrs["Referer"] = referer
    try:
        res = requests.get(url, headers=hdrs, timeout=8)
        if res.status_code != 200 or res.text.lstrip().startswith("<"):
            return None
        return res.json()
    except Exception:
        return None


def fetch_ohlcv(symbol, count=90):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code != 200:
            return []
        rows = []
        for m in FCHART_ROW_RE.finditer(res.text):
            d8, o_s, h_s, l_s, c_s, v_s = m.groups()
            c = float(c_s)
            if c <= 0:
                continue
            rows.append({
                "d": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
                "o": float(o_s),
                "h": float(h_s),
                "l": float(l_s),
                "c": c,
                "v": max(0, int(float(v_s))),
            })
        rows.sort(key=lambda x: x["d"])
        return rows
    except Exception:
        return []


def fetch_live_flow_and_disclosure(code, now_kst):
    """오픈 포지션의 최근 10거래일 외인·기관·개인 수급과 14일 위험공시 점검"""
    ref = f"https://m.stock.naver.com/domestic/stock/{code}/total"
    trend_data = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=12", referer=ref)
    items = []
    if isinstance(trend_data, list):
        items = trend_data
    elif isinstance(trend_data, dict):
        items = trend_data.get("dealTrendInfos") or trend_data.get("result") or trend_data.get("items") or []

    daily = []
    seen = set()
    for row in items:
        if not isinstance(row, dict):
            continue
        m = DATE_ANY_RE.search(str(row.get("bizdate") or row.get("localTradedAt") or row.get("date") or ""))
        if not m:
            continue
        d_iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if d_iso in seen:
            continue
        seen.add(d_iso)
        close_p = parse_int(row.get("closePrice"))
        vol = max(0, parse_int(row.get("accumulatedTradingVolume")))
        fq = parse_int(row.get("foreignerPureBuyQuant"))
        iq = parse_int(row.get("organPureBuyQuant"))
        pq_raw = row.get("individualPureBuyQuant")
        pq = parse_int(pq_raw) if pq_raw is not None else -(fq + iq)
        if close_p <= 0:
            continue
        daily.append({
            "d": d_iso,
            "c": close_p,
            "v": vol,
            "fv": fq * close_p,
            "iv": iq * close_p,
            "pv": pq * close_p,
            "tv": close_p * vol,
        })
    daily.sort(key=lambda x: x["d"])

    dual5_int = None
    consec_dual_sell = 0
    indiv_buy_streak = 0
    dual5_eok = None
    if daily:
        rec5 = daily[-5:]
        tot_tv = sum(x["tv"] for x in rec5)
        tot_dual = sum(x["fv"] + x["iv"] for x in rec5)
        dual5_eok = round(tot_dual / 1e8, 2)
        dual5_int = round((tot_dual / tot_tv) * 100.0, 2) if tot_tv > 0 else 0.0
        for x in reversed(daily[-6:]):
            if (x["fv"] + x["iv"]) < 0:
                consec_dual_sell += 1
            else:
                break
        for x in reversed(daily[-6:]):
            if x["pv"] > 0:
                indiv_buy_streak += 1
            else:
                break

    # 최근 14일 위험공시 점검
    danger_disclosures = []
    cutoff = now_kst.date() - timedelta(days=DISCLOSURE_DANGER_DAYS)
    disc_data = fetch_json_api(f"https://m.stock.naver.com/api/stock/{code}/disclosure?pageSize=20&page=1", referer=ref)
    raw_list = []
    if isinstance(disc_data, list):
        raw_list = disc_data
    elif isinstance(disc_data, dict):
        raw_list = disc_data.get("disclosures") or disc_data.get("items") or disc_data.get("result") or []

    for it in raw_list[:20]:
        if not isinstance(it, dict):
            continue
        title = str(it.get("title") or it.get("tit") or "").strip()
        m = DATE_ANY_RE.search(str(it.get("datetime") or it.get("date") or it.get("regDate") or it.get("dt") or ""))
        if not title or not m:
            continue
        try:
            nd = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
        except ValueError:
            continue
        if nd < cutoff:
            continue
        for kw in DANGER_DISCLOSURE_KEYWORDS:
            if kw in title:
                danger_disclosures.append(f"{kw}({m.group(2)}.{m.group(3)})")
                break
        if len(danger_disclosures) >= 2:
            break

    time.sleep(0.05)
    return {
        "dual5dIntensity": dual5_int,
        "dual5dEok": dual5_eok,
        "consecDualSellDays": consec_dual_sell,
        "indivBuyStreak": indiv_buy_streak,
        "dangerDisclosures": danger_disclosures,
        "latestFlowDate": daily[-1]["d"] if daily else "",
    }


def calc_atr_and_tech(rows, end_idx):
    """특정 시점(end_idx)의 ATR(20), MA20, 거래량비, 윗꼬리 비율 산출"""
    if not rows or end_idx < 0:
        return {}
    sl20 = rows[max(0, end_idx - ATR_PERIOD + 1):end_idx + 1]
    curr = rows[end_idx]
    close_p = float(curr["c"])
    ma20 = sum(float(r["c"]) for r in sl20) / len(sl20) if sl20 else close_p
    ma20_dist = round((close_p - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0

    trs = []
    start_tr = max(1, end_idx - ATR_PERIOD + 1)
    for i in range(start_tr, end_idx + 1):
        h = float(rows[i]["h"])
        l = float(rows[i]["l"])
        pc = float(rows[i - 1]["c"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    atr20 = sum(trs) / len(trs) if trs else (float(curr["h"]) - float(curr["l"]))
    atr20_pct = round((atr20 / close_p) * 100.0, 2) if close_p > 0 else 3.0

    avg_vol20 = sum(float(r["v"]) for r in sl20) / len(sl20) if sl20 else 1.0
    vol_ratio20 = round(float(curr["v"]) / max(1.0, avg_vol20), 2)

    day_rng = float(curr["h"]) - float(curr["l"])
    upper_wick_pct = round(((float(curr["h"]) - max(float(curr["o"]), close_p)) / day_rng) * 100.0, 1) if day_rng > 0 else 0.0
    is_bearish = close_p < float(curr["o"])

    wd = compute_watchdog_indicators(rows, end_idx=end_idx)
    return {
        "ma20": round(ma20, 1),
        "ma20DistPct": ma20_dist,
        "atr20": round(atr20, 1),
        "atr20Pct": atr20_pct,
        "volRatio20": vol_ratio20,
        "upperWickPct": upper_wick_pct,
        "isBearish": is_bearish,
        "waveletRatio": wd.get("waveletRatio"),
        "waveletRegime": wd.get("waveletRegime", "UNKNOWN"),
        "sqzState": wd.get("sqzState", "UNKNOWN"),
        "sqzMomPct": wd.get("sqzMomPct"),
        "sqzMomRising": bool(wd.get("sqzMomRising")),
        "kalmanPrice": wd.get("kalmanPrice"),
        "kalmanDevPct": wd.get("kalmanDevPct"),
        "kalmanSlope5Pct": wd.get("kalmanSlope5Pct"),
        "box2Period": wd.get("box2Period"),
        "box2Upper": wd.get("box2Upper"),
        "box2Lower": wd.get("box2Lower"),
        "box2PosPct": wd.get("box2PosPct"),
        "box2BreakDown": bool(wd.get("box2BreakDown")),
        "priceZ20": wd.get("priceZ20"),
        "volZ20": wd.get("volZ20"),
    }


def compute_blended_ret(pos, current_net_ret):
    """분할 익절 실현분 + 잔여 비중 평가수익률 가중합"""
    partials = pos.get("partialExits") or []
    rem_w = float(pos.get("remainingWeight") if pos.get("remainingWeight") is not None else 1.0)
    realized_part = sum(float(x.get("weight") or 0.0) * float(x.get("netRetPct") or 0.0) for x in partials)
    total_w = sum(float(x.get("weight") or 0.0) for x in partials) + rem_w
    if total_w <= 0:
        return round(current_net_ret, 2)
    return round((realized_part + rem_w * current_net_ret) / total_w, 2)


def evaluate_exit_radar(pos, curr_price, gross_ret, max_close, hold_td, tech, live_flow, dp):
    """
    예술적 매도 시그널 엔진 (Watchdog 동적ATR박스·웨이브렛·칼만·Z-Score 통합):
    - Exit Score (0~100)
    - 4단계 신호등: EXIT_NOW / HEAT_WARN / TAKE_1ST / HOLD
    - 동적 유효 방어선(effectiveStopPrice)
    - 구체적 행동 가이드(exitActionGuide)
    """
    entry_price = float(pos.get("entryPrice") or 0.0)
    track = str(pos.get("track") or "CHALLENGER_HYBRID")
    ma20 = float(tech.get("ma20") or 0.0)
    ma20_dist = float(tech.get("ma20DistPct") or 0.0)
    atr20_pct = float(tech.get("atr20Pct") or 3.0)
    vol_ratio20 = float(tech.get("volRatio20") or 1.0)
    upper_wick_pct = float(tech.get("upperWickPct") or 0.0)
    is_bearish = bool(tech.get("isBearish"))

    wav_ratio = tech.get("waveletRatio")
    wav_regime = str(tech.get("waveletRegime") or "UNKNOWN")
    sqz_state = str(tech.get("sqzState") or "UNKNOWN")
    kal_px = float(tech.get("kalmanPrice") or 0.0)
    kal_slope = tech.get("kalmanSlope5Pct")
    box2_p = tech.get("box2Period")
    box2_lo = float(tech.get("box2Lower") or 0.0)
    box2_break = bool(tech.get("box2BreakDown"))
    price_z20 = tech.get("priceZ20")

    atr_trail_pct = round(clamp(ATR_TRAIL_MULT * atr20_pct, ATR_TRAIL_MIN_PCT, ATR_TRAIL_MAX_PCT), 2)
    max_close_ret = ((max_close - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
    pullback_from_peak = ((curr_price - max_close) / max_close * 100.0) if max_close > 0 else 0.0

    # 동적 방어선 산출 (수익 구간 진입 시 Watchdog 동적 ATR 박스 하단선 연동)
    hard_stop_px = entry_price * (1.0 + STOP_LOSS_PCT / 100.0)
    struct_stop_px = 0.0
    if track == "TRACK_B_PULLBACK":
        struct_stop_px = float(pos.get("entryMa60Price") or 0.0) * MA60_BREAK_BUFFER
    else:
        struct_stop_px = float(pos.get("entryT0Price") or 0.0) * T0_BREAK_BUFFER

    breakeven_locked = bool(pos.get("breakevenLocked"))
    breakeven_px = entry_price * (1.0 + BREAKEVEN_LOCK_PCT / 100.0) if breakeven_locked else 0.0
    atr_trail_active = max_close_ret >= ATR_TRAIL_ACTIVATE_PCT
    atr_trail_px = max_close * (1.0 - atr_trail_pct / 100.0) if atr_trail_active else 0.0
    box2_stop_px = box2_lo if (atr_trail_active and box2_lo > entry_price * 1.005) else 0.0

    stop_candidates = [
        ("손절(-7%)", hard_stop_px),
        ("구조이탈(T0/MA60)", struct_stop_px),
        ("본전잠금(+0.5%)", breakeven_px),
        (f"ATR트레일(-{atr_trail_pct}%)", atr_trail_px),
        (f"동적박스({box2_p or 20}d)", box2_stop_px),
    ]
    eff_stop_label, eff_stop_px = max(stop_candidates, key=lambda x: x[1])

    # 수급 & 공시 상태
    dual5 = live_flow.get("dual5dIntensity")
    if dual5 is None and dp:
        dual5 = dp.get("recent5dDualIntensity")
    consec_sell = int(live_flow.get("consecDualSellDays") or 0)
    indiv_streak = int(live_flow.get("indivBuyStreak") or 0)
    danger_discs = list(live_flow.get("dangerDisclosures") or [])
    safety_g = (dp.get("safety") or {}).get("grade") if dp else pos.get("latestSafetyGrade")
    reb_flag = bool(dp.get("rebalanceFlag")) if dp else bool(pos.get("latestRebalanceFlag"))

    # 고점권 수급 다이버전스 (세력 차익실현 + 개인 넘기기)
    near_peak = pullback_from_peak >= -5.0
    flow_divergence = bool(
        (gross_ret >= 5.0 or (max_close_ret >= 8.0 and near_peak))
        and dual5 is not None and dual5 <= -3.0
        and (consec_sell >= 2 or indiv_streak >= 3)
    )
    climax_candle = bool(vol_ratio20 >= 2.8 and (upper_wick_pct >= 35.0 or is_bearish))

    # ── Exit Score (0~100) 산출 ──
    score = 0.0
    reasons = []

    # (A) 단기 과열 / 클라이맥스 / 통계적 Z-Score 극단치 (최대 30)
    heat_pts = 0.0
    if ma20_dist >= 20.0:
        heat_pts += 18.0
        reasons.append(f"20일선 이격과열(+{ma20_dist:.1f}%)")
    elif ma20_dist >= 15.0:
        heat_pts += 10.0
        reasons.append(f"20일선 이격주의(+{ma20_dist:.1f}%)")
    elif ma20_dist >= 10.0:
        heat_pts += 5.0
    if price_z20 is not None:
        if price_z20 >= 2.5:
            heat_pts += 12.0
            reasons.append(f"통계과열(Z{price_z20:+.1f})")
        elif price_z20 >= 2.1:
            heat_pts += 7.0
            reasons.append(f"통계과열주의(Z{price_z20:+.1f})")
    if climax_candle:
        heat_pts += 12.0
        reasons.append(f"거래량폭발({vol_ratio20:.1f}x) 윗꼬리/음봉")
    score += min(30.0, heat_pts)

    # (B) 수급 이탈 / 세력 넘기기 (최대 30)
    flow_pts = 0.0
    if consec_sell >= 3:
        flow_pts += 15.0
        reasons.append(f"외인·기관 {consec_sell}일 연속 매도")
    elif consec_sell == 2:
        flow_pts += 8.0
    if dual5 is not None:
        if dual5 <= -5.0:
            flow_pts += 10.0
            reasons.append(f"5일 수급강도 급락({dual5:+.1f}%)")
        elif dual5 < 0.0:
            flow_pts += 5.0
    if flow_divergence:
        flow_pts += 10.0
        reasons.append(f"세력매도·개인쏠림({indiv_streak}일) 다이버전스")
    score += min(30.0, flow_pts)

    # (C) 추세 / ATR 트레일링 / 칼만·동적박스·웨이브렛 약화 (최대 25)
    trend_pts = 0.0
    if ma20 > 0 and curr_price < ma20:
        if is_bearish and vol_ratio20 >= 1.3:
            trend_pts += 18.0
            reasons.append("거래량동반 20일선 음봉이탈")
        else:
            trend_pts += 11.0
            reasons.append("20일선 하회")
    if kal_px > 0 and curr_price < kal_px and kal_slope is not None and kal_slope < -0.5:
        trend_pts += 7.0
        reasons.append("칼만추세 하향이탈")
    if atr_trail_active and box2_break and box2_stop_px > 0:
        trend_pts += 8.0
        reasons.append(f"동적박스({box2_p or 20}d) 하단이탈")
    if gross_ret >= 10.0 and wav_regime == "CHOPPY" and sqz_state == "FADE":
        trend_pts += 7.0
        reasons.append(f"횡보전환·모멘텀둔화(W{wav_ratio:.2f})")
    if atr_trail_active and atr_trail_pct > 0:
        used_ratio = abs(min(0.0, pullback_from_peak)) / atr_trail_pct
        if used_ratio >= 1.0:
            trend_pts += 20.0
            reasons.append(f"ATR 트레일링 이탈({pullback_from_peak:.1f}%)")
        elif used_ratio >= 0.70:
            trend_pts += 10.0
            reasons.append(f"ATR 방어선 근접({int(eff_stop_px):,}원)")
    score += min(25.0, trend_pts)

    # (D) 공시·재무 리스크 (최대 35)
    risk_pts = 0.0
    if danger_discs:
        risk_pts += 35.0
        reasons.append(f"위험공시:{','.join(danger_discs)}")
    elif safety_g == "CAUTION" and reb_flag:
        risk_pts += 10.0
        reasons.append("주의공시+만기/교차 스파이크")
    score += min(35.0, risk_pts)

    # (E) 좀비 정체 피로도 (최대 15)
    if hold_td >= 15 and gross_ret < ZOMBIE_MIN_RET_PCT:
        score += 15.0
        reasons.append(f"보유 {hold_td}일 정체({gross_ret:+.1f}%)")
    elif hold_td >= 10 and gross_ret < 0.0:
        score += 8.0

    exit_score = round(clamp(score, 0.0, 100.0), 1)

    # 조건부 연장 보유(Winner Riding) 여부
    winner_riding = bool(
        hold_td >= ZOMBIE_CHECK_DAYS
        and gross_ret >= WINNER_RIDE_MIN_RET_PCT
        and (ma20 <= 0 or curr_price >= ma20)
        and (dual5 is None or dual5 >= -3.0)
    )

    # ── 즉시 청산 사유 판정 ──
    hard_exit_reason = None
    if danger_discs:
        hard_exit_reason = f"DISCLOSURE_DROP({danger_discs[0]})"
    elif gross_ret <= STOP_LOSS_PCT:
        hard_exit_reason = f"STOP_LOSS({STOP_LOSS_PCT}%)"
    elif track != "TRACK_B_PULLBACK" and struct_stop_px > 0 and curr_price <= struct_stop_px:
        hard_exit_reason = "T0_BREAK"
    elif track == "TRACK_B_PULLBACK" and struct_stop_px > 0 and curr_price <= struct_stop_px:
        hard_exit_reason = "MA60_BREAK"
    elif breakeven_locked and curr_price <= breakeven_px:
        hard_exit_reason = f"BREAKEVEN_STOP(+{BREAKEVEN_LOCK_PCT}%)"
    elif atr_trail_active and curr_price <= atr_trail_px:
        hard_exit_reason = f"ATR_TRAIL(-{atr_trail_pct}%)"
    elif box2_stop_px > 0 and curr_price < box2_stop_px and (is_bearish or (dual5 is not None and dual5 < 0)):
        hard_exit_reason = f"BOX2_TRAIL({box2_p or 20}d)"
    elif consec_sell >= 3 and dual5 is not None and dual5 <= -5.0 and ma20 > 0 and curr_price < ma20:
        hard_exit_reason = "FLOW_THESIS_BREAK"
    elif hold_td >= HARD_MAX_HOLD_DAYS:
        hard_exit_reason = f"TIME_EXIT_MAX({HARD_MAX_HOLD_DAYS}td)"
    elif hold_td >= ZOMBIE_CHECK_DAYS and not winner_riding:
        if gross_ret < ZOMBIE_MIN_RET_PCT or (gross_ret < WINNER_RIDE_MIN_RET_PCT and ma20 > 0 and curr_price < ma20):
            hard_exit_reason = f"TIME_EXIT_ZOMBIE({hold_td}td)"

    # ── 4단계 신호등 & 행동 가이드 ──
    partial1_done = bool(pos.get("partial1Taken"))
    partial2_done = bool(pos.get("partial2Taken"))
    eff_stop_int = int(round(eff_stop_px))

    if hard_exit_reason or exit_score >= 75.0:
        exit_signal = "EXIT_NOW"
        guide = f"전량 청산 권고 ({hard_exit_reason or 'Exit Score 과열·이탈 임계'})"
    elif (not partial1_done) and gross_ret >= PARTIAL_1_ACTIVATE_PCT:
        exit_signal = "TAKE_1ST"
        guide = f"1차 익절(+{PARTIAL_1_ACTIVATE_PCT:.0f}% 도달): 35% 분할매도 + 본전({int(round(entry_price * 1.005)):,}원) 스탑 잠금"
    elif exit_score >= 50.0 or flow_divergence or ((not partial2_done) and gross_ret >= PARTIAL_2_ACTIVATE_PCT):
        exit_signal = "HEAT_WARN"
        if (not partial2_done) and gross_ret >= 15.0:
            guide = f"과열/세력이탈 경고(점수 {exit_score}): 30% 추가 분할익절 & 방어선 {eff_stop_int:,}원 준수"
        else:
            guide = f"과열/수급이탈 주의(점수 {exit_score}): 방어선 {eff_stop_int:,}원 이탈 시 즉시 청산"
    else:
        exit_signal = "HOLD"
        if winner_riding:
            w_tag = " · 웨이브렛 추세유지" if wav_regime == "TREND" else ""
            guide = f"추세·수급 건강(20일 연장보유{w_tag}) · {eff_stop_label} {eff_stop_int:,}원 추적"
        elif partial1_done:
            guide = f"1차 익절·본전잠금 완료 · 잔여 {int(round(float(pos.get('remainingWeight', 0.65))*100))}% 방어선 {eff_stop_int:,}원 유지"
        else:
            t1_px = int(round(entry_price * (1.0 + PARTIAL_1_ACTIVATE_PCT / 100.0)))
            guide = f"정상 보유 · 방어선 {eff_stop_int:,}원 / 1차익절 목표 {t1_px:,}원(+{PARTIAL_1_ACTIVATE_PCT:.0f}%)"

    return {
        "exitScore": exit_score,
        "exitSignal": exit_signal,
        "exitActionGuide": guide,
        "exitReasons": reasons,
        "hardExitReason": hard_exit_reason,
        "effectiveStopPrice": eff_stop_int,
        "effectiveStopLabel": eff_stop_label,
        "atr20Pct": atr20_pct,
        "atrTrailPct": atr_trail_pct,
        "ma20Price": int(round(ma20)),
        "ma20DistPct": ma20_dist,
        "volRatio20": vol_ratio20,
        "dual5dIntensity": dual5,
        "dual5dEok": live_flow.get("dual5dEok"),
        "consecDualSellDays": consec_sell,
        "indivBuyStreak": indiv_streak,
        "flowDivergence": flow_divergence,
        "dangerDisclosures": danger_discs,
        "winnerRiding": winner_riding,
        "waveletRatio": wav_ratio,
        "waveletRegime": wav_regime,
        "sqzState": sqz_state,
        "priceZ20": price_z20,
        "box2Lower": int(round(box2_lo)) if box2_lo > 0 else None,
        "box2Period": box2_p,
        "kalmanPrice": int(round(kal_px)) if kal_px > 0 else None,
    }


def check_market_regime():
    fallback_raw = None
    regime = {}
    detail = {}
    idx_maps = {}

    for mkt in ("KOSPI", "KOSDAQ"):
        rows = fetch_ohlcv(mkt, count=120)
        source = "fchart_live"

        if len(rows) < 20 and os.path.exists(RAW_52W_GZ):
            if fallback_raw is None:
                try:
                    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
                        fallback_raw = json.load(f)
                except Exception:
                    fallback_raw = {}
            raw_rows = (fallback_raw.get("indexSeries") or {}).get(mkt) or []
            rows = [
                {"d": str(r.get("d", "")).replace(".", "-"), "c": float(r["c"])}
                for r in raw_rows if r.get("c")
            ]
            source = "raw_fallback"

        idx_maps[mkt] = {r["d"]: float(r["c"]) for r in rows if r.get("c")}
        closes = [r["c"] for r in rows if r.get("c")]
        if len(closes) < 20:
            regime[mkt] = "NEUTRAL"
            detail[mkt] = {"state": "NEUTRAL", "source": "insufficient"}
            continue

        ma20 = sum(closes[-20:]) / 20.0
        last_c = closes[-1]
        dist_pct = round((last_c - ma20) / ma20 * 100.0, 2)
        if last_c >= ma20 * 1.01:
            state = "RISK_ON"
        elif last_c <= ma20 * 0.98:
            state = "RISK_OFF"
        else:
            state = "NEUTRAL"

        # 3-State HMM 시장 국면 확률 분석 (급락 위기 확률 >= 65% 시 강제 RISK_OFF 방어)
        hmm = fit_hmm_market_regime(closes, n_states=3)
        hmm_override = False
        if hmm.get("crashProbPct", 0.0) >= 65.0 and state != "RISK_OFF":
            state = "RISK_OFF"
            hmm_override = True

        regime[mkt] = state
        detail[mkt] = {
            "state": state,
            "lastDate": rows[-1]["d"],
            "close": round(last_c, 2),
            "ma20": round(ma20, 2),
            "distMa20Pct": dist_pct,
            "hmmState": hmm.get("hmmState"),
            "bullProbPct": hmm.get("bullProbPct"),
            "baseProbPct": hmm.get("baseProbPct"),
            "crashProbPct": hmm.get("crashProbPct"),
            "vol10dPct": hmm.get("vol10dPct"),
            "hmmOverride": hmm_override,
            "source": source,
        }

    return regime, detail, idx_maps


def signal_day(pos):
    """Day the signal was produced (older ledger rows used the same day as entry)."""
    return str(pos.get("signalDate") or pos.get("entryDate") or "").replace(".", "-")


def fill_pending_position(pos, rows, idx_map, closed_through):
    """Enter at the first close after the signal; the signal day's own close is not tradable."""
    fill = next_close_fill(((r["d"], r["c"], r["v"]) for r in rows), pos["signalDate"], closed_through)
    if not fill:
        return False
    day, price = fill
    idx_e = lookup_idx_close(idx_map, day)
    pos.update(
        status="OPEN", entryDate=day, entryPrice=int(price), lastPrice=int(price), maxClose=int(price),
        entryIndexClose=round(idx_e, 2) if idx_e else None, lastCheckedDate=day,
    )
    return True


def lookup_idx_close(idx_map, target_date):
    if not idx_map:
        return None
    if target_date in idx_map:
        return idx_map[target_date]
    prev_dates = [d for d in sorted(idx_map.keys()) if d <= target_date]
    if prev_dates:
        return idx_map[prev_dates[-1]]
    return None


def calc_group_stats(records):
    closed = [r for r in records if r.get("status") == "CLOSED"]
    qs = compute_quantstats_tearsheet(closed)
    if not closed:
        return {
            "closed": 0,
            "winRatePct": 0.0,
            "avgRetPct": 0.0,
            "avgAlphaPct": 0.0,
            "avgWinPct": 0.0,
            "avgLossPct": 0.0,
            "payoffRatio": None,
            "expectancyPct": 0.0,
            "avgHoldDays": 0.0,
            "avgMfePct": 0.0,
            "avgMaePct": 0.0,
            "maxDrawdownPct": 0.0,
            "profitFactor": None,
            "sharpeRatio": None,
            "sortinoRatio": None,
            "calmarRatio": None,
            "halfKellyPct": 0.0,
            "maxConsecutiveLosses": 0,
        }

    closed_sorted = sorted(closed, key=lambda x: str(x.get("exitDate") or ""))
    rets = [float(r.get("finalRetPct") or 0.0) for r in closed_sorted]
    alphas = [float(r["alphaPct"]) for r in closed_sorted if r.get("alphaPct") is not None]
    wins = [x for x in rets if x > 0]
    losses = [x for x in rets if x <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    win_prob = len(wins) / len(closed_sorted)
    payoff = round(avg_win / abs(avg_loss), 2) if (wins and losses and avg_loss < 0) else None
    expectancy = round(win_prob * avg_win + (1.0 - win_prob) * avg_loss, 2)

    holds = [int(r.get("holdDays") or 0) for r in closed_sorted]
    mfes = [float(r.get("mfePct") or 0.0) for r in closed_sorted]
    maes = [float(r.get("maePct") or 0.0) for r in closed_sorted]
    return {
        "closed": len(closed_sorted),
        "winRatePct": round(win_prob * 100.0, 1),
        "avgRetPct": round(sum(rets) / len(rets), 2),
        "avgAlphaPct": round(sum(alphas) / len(alphas), 2) if alphas else 0.0,
        "avgWinPct": round(avg_win, 2),
        "avgLossPct": round(avg_loss, 2),
        "payoffRatio": payoff,
        "expectancyPct": expectancy,
        "avgHoldDays": round(sum(holds) / len(holds), 1),
        "avgMfePct": round(sum(mfes) / len(mfes), 2),
        "avgMaePct": round(sum(maes) / len(maes), 2),
        "maxDrawdownPct": qs["maxDrawdownPct"],
        "profitFactor": qs["profitFactor"],
        "sharpeRatio": qs["sharpeRatio"],
        "sortinoRatio": qs["sortinoRatio"],
        "calmarRatio": qs["calmarRatio"],
        "halfKellyPct": qs["halfKellyPct"],
        "maxConsecutiveLosses": qs["maxConsecutiveLosses"],
    }


def infer_t0_price(live):
    if not isinstance(live, dict):
        return 0.0
    if live.get("t0Close") and float(live["t0Close"]) > 0:
        return float(live["t0Close"])
    curr = float(live.get("currClose") or 0)
    pct = live.get("pctFromT0")
    if curr > 0 and pct is not None:
        denom = 1.0 + float(pct) / 100.0
        if denom > 0:
            return round(curr / denom, 1)
    return 0.0


def sync_my_holdings(positions, sim_map, idx_maps, market_date):
    """선택적 data/my_holdings.json이 존재하면 MY_HOLDING 트랙으로 자동 병합"""
    raw = load_json(MY_HOLDINGS_JSON, None)
    if not raw:
        return 0
    items = raw if isinstance(raw, list) else (raw.get("holdings") or raw.get("items") or [])
    if not isinstance(items, list):
        return 0
    existing = {
        (str(p.get("code")), str(p.get("entryDate") or "").replace(".", "-"))
        for p in positions
        if str(p.get("track")) == "MY_HOLDING"
    }
    added = 0
    for h in items:
        if not isinstance(h, dict):
            continue
        code = str(h.get("code") or "").strip().zfill(6)
        entry_px = to_float(h.get("entryPrice"), 0.0)
        entry_dt = str(h.get("entryDate") or market_date).replace(".", "-")
        if not code or entry_px <= 0 or (code, entry_dt) in existing:
            continue
        mkt = str(h.get("market") or (sim_map.get(code) or {}).get("market") or "KOSPI").upper()
        if "닥" in mkt or "KOSDAQ" in mkt:
            mkt = "KOSDAQ"
        else:
            mkt = "KOSPI"
        idx_e = lookup_idx_close(idx_maps.get(mkt), entry_dt)
        positions.append({
            "code": code,
            "name": str(h.get("name") or (sim_map.get(code) or {}).get("name") or code),
            "market": mkt,
            "track": "MY_HOLDING",
            "status": "OPEN",
            "entryDate": entry_dt,
            "entryRegime": "MANUAL",
            "entryPrice": int(round(entry_px)),
            "entryIndexClose": round(idx_e, 2) if idx_e else None,
            "entryTier": "MY_BUY",
            "entryZone": "MANUAL",
            "entryT0Price": int(infer_t0_price(sim_map.get(code))),
            "remainingWeight": 1.0,
            "partial1Taken": False,
            "partial2Taken": False,
            "breakevenLocked": False,
            "partialExits": [],
            "holdDays": 0,
            "lastPrice": int(round(entry_px)),
            "maxClose": int(round(entry_px)),
            "grossRetPct": 0.0,
            "netRetPct": -ROUND_TRIP_COST_PCT,
            "lastRetPct": -ROUND_TRIP_COST_PCT,
            "indexReturnPct": 0.0,
            "alphaPct": -ROUND_TRIP_COST_PCT,
            "mfePct": 0.0,
            "maePct": 0.0,
            "lastCheckedDate": entry_dt,
            "priceSource": "manual_entry",
        })
        existing.add((code, entry_dt))
        added += 1
    return added


def main():
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    sim_data = load_json(SIM_JSON, {})
    sim_items = sim_data.get("items") or []
    sim_map = {str(r.get("code")): r for r in sim_items if r.get("code")}

    pb_data = load_json(PULLBACK_JSON, {})
    pb_items = pb_data.get("items") or []

    deep_data = load_json(DEEP_FLOW_JSON, {})
    deep_map = {str(p.get("code")): p for p in (deep_data.get("picks") or []) if p.get("code")}

    ledger, migrated = load_t0_ledger(now_str)
    positions = ledger["positions"]

    regime, regime_detail, idx_maps = check_market_regime()
    market_date = (
        (regime_detail.get("KOSPI") or {}).get("lastDate")
        or (regime_detail.get("KOSDAQ") or {}).get("lastDate")
        or today_str
    )

    sync_my_holdings(positions, sim_map, idx_maps, market_date)

    # ── 1) 기존 OPEN 포지션 평가 및 매도 시그널 엔진 실행 ──
    open_codes = sorted({
        str(p.get("code") or "")
        for p in positions
        if str(p.get("status") or "").upper() in ("OPEN", "PENDING") and p.get("code")
    })
    ohlcv_cache = {}
    live_flow_cache = {}
    if open_codes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for code, rows in zip(open_codes, ex.map(lambda c: fetch_ohlcv(c, count=90), open_codes)):
                if rows:
                    ohlcv_cache[code] = rows
        with ThreadPoolExecutor(max_workers=4) as ex:
            for code, fl in zip(open_codes, ex.map(lambda c: fetch_live_flow_and_disclosure(c, now_kst), open_codes)):
                live_flow_cache[code] = fl

    closed_today = 0
    partial_events_today = 0
    risk_watch_codes = []

    def evaluate_open_position(pos):
        nonlocal closed_today, partial_events_today
        code = str(pos.get("code") or "")
        mkt = str(pos.get("market") or "KOSPI").upper()
        if mkt not in idx_maps:
            mkt = "KOSPI"
        track = str(pos.get("track") or "CHALLENGER_HYBRID")
        entry_price = float(pos.get("entryPrice") or 0)
        if entry_price <= 0:
            return

        # 분할 익절 상태 초기화 (기존 포지션 하위 호환)
        if pos.get("remainingWeight") is None:
            pos["remainingWeight"] = 1.0
        if pos.get("partialExits") is None:
            pos["partialExits"] = []
        pos.setdefault("partial1Taken", False)
        pos.setdefault("partial2Taken", False)
        pos.setdefault("breakevenLocked", False)

        dp = deep_map.get(code)
        if dp:
            safety_g = (dp.get("safety") or {}).get("grade")
            reb = bool(dp.get("rebalanceFlag"))
            d5 = dp.get("recent5dDualIntensity")
            pos["latestSafetyGrade"] = safety_g
            pos["latestRebalanceFlag"] = reb
            pos["latestDual5d"] = d5
            warn = (safety_g == "CAUTION" and reb) or (d5 is not None and float(d5) < -10.0)
            pos["riskReviewFlag"] = bool(warn)
            if warn:
                risk_watch_codes.append(f"{code}({track})")

        entry_date_s = str(pos.get("entryDate") or market_date).replace(".", "-")
        if not pos.get("entryT0Price") and track != "TRACK_B_PULLBACK":
            inferred_t0 = infer_t0_price(sim_map.get(code))
            if inferred_t0 > 0:
                pos["entryT0Price"] = inferred_t0

        if not pos.get("entryIndexClose"):
            idx_e = lookup_idx_close(idx_maps.get(mkt), entry_date_s)
            if idx_e:
                pos["entryIndexClose"] = round(idx_e, 2)

        rows = ohlcv_cache.get(code) or []
        live_flow = live_flow_cache.get(code) or {}
        entry_idx_c = float(pos.get("entryIndexClose") or 0)
        max_close = max(entry_price, float(pos.get("maxClose") or entry_price))
        mfe_pct = float(pos.get("mfePct") or 0.0)
        mae_pct = float(pos.get("maePct") or 0.0)

        if not rows:
            return

        post_rows = [(i, r) for i, r in enumerate(rows) if r["d"] > entry_date_s]
        pos["priceSource"] = "fchart_live"

        if not post_rows:
            last_idx = len(rows) - 1
            curr_price = float(rows[last_idx]["c"])
            gross_ret = round((curr_price - entry_price) / entry_price * 100.0, 2)
            net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
            blended_ret = compute_blended_ret(pos, net_ret)
            idx_curr = lookup_idx_close(idx_maps.get(mkt), rows[last_idx]["d"])
            idx_ret = round((idx_curr - entry_idx_c) / entry_idx_c * 100.0, 2) if (entry_idx_c > 0 and idx_curr) else 0.0
            tech = calc_atr_and_tech(rows, last_idx)
            radar = evaluate_exit_radar(pos, curr_price, gross_ret, max_close, 0, tech, live_flow, dp)

            pos["lastPrice"] = int(curr_price)
            pos["maxClose"] = round(max_close, 1)
            pos["grossRetPct"] = gross_ret
            pos["netRetPct"] = blended_ret
            pos["lastRetPct"] = blended_ret
            pos["indexReturnPct"] = idx_ret
            pos["alphaPct"] = round(blended_ret - idx_ret, 2)
            pos["mfePct"] = mfe_pct
            pos["maePct"] = mae_pct
            pos["holdDays"] = 0
            pos["lastCheckedDate"] = rows[last_idx]["d"]
            pos["exitScore"] = radar["exitScore"]
            pos["exitSignal"] = radar["exitSignal"]
            pos["exitActionGuide"] = radar["exitActionGuide"]
            pos["exitSignals"] = radar["exitReasons"]
            pos["effectiveStopPrice"] = radar["effectiveStopPrice"]
            pos["effectiveStopLabel"] = radar["effectiveStopLabel"]
            pos["atr20Pct"] = radar["atr20Pct"]
            pos["atrTrailPct"] = radar["atrTrailPct"]
            pos["ma20Price"] = radar["ma20Price"]
            pos["ma20DistPct"] = radar["ma20DistPct"]
            pos["volRatio20"] = radar["volRatio20"]
            pos["latestDual5d"] = radar["dual5dIntensity"]
            pos["latestDual5dEok"] = radar["dual5dEok"]
            pos["consecDualSellDays"] = radar["consecDualSellDays"]
            pos["indivBuyStreak"] = radar["indivBuyStreak"]
            pos["flowDivergence"] = radar["flowDivergence"]
            pos["dangerDisclosures"] = radar["dangerDisclosures"]
            pos["winnerRiding"] = radar["winnerRiding"]
            return

        # 거래일별 시뮬레이션 (최신 거래일에 실시간 수급·공시 결합)
        last_pos_idx = post_rows[-1][0]
        for hold_td, (row_idx, r) in enumerate(post_rows, start=1):
            curr_price = float(r["c"])
            last_trade_date = r["d"]
            max_close = max(max_close, curr_price)
            mfe_now = round((float(r["h"]) - entry_price) / entry_price * 100.0, 2)
            mae_now = round((float(r["l"]) - entry_price) / entry_price * 100.0, 2)
            mfe_pct = max(mfe_pct, mfe_now)
            mae_pct = min(mae_pct, mae_now)

            gross_ret = round((curr_price - entry_price) / entry_price * 100.0, 2)
            net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
            tech = calc_atr_and_tech(rows, row_idx)
            is_latest_day = (row_idx == last_pos_idx)
            day_flow = live_flow if is_latest_day else {}

            # 1차 분할 익절 (+12% 도달 → 35% 익절 + 본전 스탑 잠금)
            if (not pos["partial1Taken"]) and gross_ret >= PARTIAL_1_ACTIVATE_PCT and pos["remainingWeight"] > 0.4:
                pos["partial1Taken"] = True
                pos["breakevenLocked"] = True
                w_take = min(PARTIAL_1_RATIO, pos["remainingWeight"])
                pos["remainingWeight"] = round(max(0.0, pos["remainingWeight"] - w_take), 2)
                pos["partialExits"].append({
                    "stage": "PARTIAL_1(+12%)",
                    "date": last_trade_date,
                    "price": int(curr_price),
                    "weight": w_take,
                    "netRetPct": net_ret,
                })
                if is_latest_day:
                    partial_events_today += 1

            radar = evaluate_exit_radar(pos, curr_price, gross_ret, max_close, hold_td, tech, day_flow, dp if is_latest_day else None)

            # 2차 분할 익절 (+25% 도달 또는 과열/다이버전스 & +15%↑ → 추가 30% 익절)
            if (
                pos["partial1Taken"]
                and (not pos["partial2Taken"])
                and pos["remainingWeight"] > 0.35
                and (
                    gross_ret >= PARTIAL_2_ACTIVATE_PCT
                    or (gross_ret >= 15.0 and (radar["exitScore"] >= 60.0 or radar["flowDivergence"]))
                )
            ):
                pos["partial2Taken"] = True
                w_take = min(PARTIAL_2_RATIO, pos["remainingWeight"])
                pos["remainingWeight"] = round(max(0.0, pos["remainingWeight"] - w_take), 2)
                pos["partialExits"].append({
                    "stage": "PARTIAL_2(HEAT/25%)",
                    "date": last_trade_date,
                    "price": int(curr_price),
                    "weight": w_take,
                    "netRetPct": net_ret,
                })
                if is_latest_day:
                    partial_events_today += 1
                # 잔여 비중 갱신 후 레이더 재평가
                radar = evaluate_exit_radar(pos, curr_price, gross_ret, max_close, hold_td, tech, day_flow, dp if is_latest_day else None)

            blended_ret = compute_blended_ret(pos, net_ret)
            idx_curr = lookup_idx_close(idx_maps.get(mkt), last_trade_date)
            idx_ret = round((idx_curr - entry_idx_c) / entry_idx_c * 100.0, 2) if (entry_idx_c > 0 and idx_curr) else 0.0
            alpha_pct = round(blended_ret - idx_ret, 2)

            pos["lastPrice"] = int(curr_price)
            pos["maxClose"] = round(max_close, 1)
            pos["grossRetPct"] = gross_ret
            pos["netRetPct"] = blended_ret
            pos["lastRetPct"] = blended_ret
            pos["indexReturnPct"] = idx_ret
            pos["alphaPct"] = alpha_pct
            pos["mfePct"] = mfe_pct
            pos["maePct"] = mae_pct
            pos["holdDays"] = hold_td
            pos["lastCheckedDate"] = last_trade_date
            pos["exitScore"] = radar["exitScore"]
            pos["exitSignal"] = radar["exitSignal"]
            pos["exitActionGuide"] = radar["exitActionGuide"]
            pos["exitSignals"] = radar["exitReasons"]
            pos["effectiveStopPrice"] = radar["effectiveStopPrice"]
            pos["effectiveStopLabel"] = radar["effectiveStopLabel"]
            pos["atr20Pct"] = radar["atr20Pct"]
            pos["atrTrailPct"] = radar["atrTrailPct"]
            pos["ma20Price"] = radar["ma20Price"]
            pos["ma20DistPct"] = radar["ma20DistPct"]
            pos["volRatio20"] = radar["volRatio20"]
            pos["latestDual5d"] = radar["dual5dIntensity"]
            pos["latestDual5dEok"] = radar["dual5dEok"]
            pos["consecDualSellDays"] = radar["consecDualSellDays"]
            pos["indivBuyStreak"] = radar["indivBuyStreak"]
            pos["flowDivergence"] = radar["flowDivergence"]
            pos["dangerDisclosures"] = radar["dangerDisclosures"]
            pos["winnerRiding"] = radar["winnerRiding"]
            pos["waveletRatio"] = radar.get("waveletRatio")
            pos["waveletRegime"] = radar.get("waveletRegime")
            pos["sqzState"] = radar.get("sqzState")
            pos["priceZ20"] = radar.get("priceZ20")
            pos["box2Lower"] = radar.get("box2Lower")
            pos["kalmanPrice"] = radar.get("kalmanPrice")

            if radar["dangerDisclosures"] or radar["flowDivergence"]:
                pos["riskReviewFlag"] = True
                tag = f"{code}({track})"
                if tag not in risk_watch_codes:
                    risk_watch_codes.append(tag)

            # MY_HOLDING은 자동 강제 청산하지 않고 EXIT_NOW 신호만 표시(사용자가 직접 매도 판단)
            if track != "MY_HOLDING" and radar["hardExitReason"]:
                pos["status"] = "CLOSED"
                pos["exitDate"] = last_trade_date
                pos["exitPrice"] = int(curr_price)
                pos["finalRetPct"] = blended_ret
                pos["exitReason"] = radar["hardExitReason"]
                pos["remainingWeight"] = 0.0
                closed_today += 1
                break

    closed_through = latest_closed_session(now_kst)
    for pos in positions:
        status = str(pos.get("status") or "").upper()
        if status == "PENDING":
            idx_map = idx_maps.get(str(pos.get("market") or "KOSPI").upper())
            if not fill_pending_position(pos, ohlcv_cache.get(str(pos.get("code"))) or [], idx_map, closed_through):
                continue
        elif status != "OPEN":
            continue
        evaluate_open_position(pos)

    # ── 2) 신규 진입 (트랙별 일일 가드 & 레짐 쿼터) ──
    guard_dates = {market_date, today_str}
    entered_tracks_today = {
        str(p.get("track") or "")
        for p in positions
        if signal_day(p) in guard_dates
    }
    skipped_tracks = sorted(t for t in TRACKS if t in entered_tracks_today)

    open_keys = {
        (str(p.get("code")), str(p.get("track") or "CHALLENGER_HYBRID"))
        for p in positions
        if str(p.get("status") or "").upper() in ("OPEN", "PENDING")
    }
    codes_entered_today = {
        str(p.get("code"))
        for p in positions
        if signal_day(p) in guard_dates
    }

    added_per_track = {t: 0 for t in TRACKS}
    kosdaq_per_track = {t: 0 for t in TRACKS}

    def try_add(row, track, require_flow=False):
        code = str(row.get("code") or "")
        if not code or (code, track) in open_keys or code in codes_entered_today:
            return False
        if row.get("riskBlocked"):
            return False
        if float(row.get("avgVal20dEok") or 0.0) < MIN_ENTRY_VAL_EOK:
            return False

        flow = row.get("flow") or {}
        if require_flow and not flow:
            return False

        mkt = str(row.get("market") or "KOSPI").upper()
        if mkt == "KOSDAQ" and kosdaq_per_track[track] >= MAX_KOSDAQ_PER_TRACK_PER_DAY:
            return False

        mkt_regime = regime.get(mkt, "NEUTRAL")
        quota = REGIME_QUOTAS.get(mkt_regime, REGIME_QUOTAS["NEUTRAL"]).get(track, 0)
        if added_per_track[track] >= quota:
            return False

        entry_px = float(row.get("currClose") or 0)
        if entry_px <= 0:
            return False

        feats = row.get("features") or {}
        entry_rec = {
            "code": code,
            "name": row.get("name") or code,
            "market": mkt,
            "track": track,
            "status": "PENDING",
            "signalDate": market_date,
            "signalPrice": int(entry_px),
            "entryRule": "NEXT_SESSION_CLOSE",
            "entryDate": None,
            "entryRegime": mkt_regime,
            "entryPrice": None,
            "entryIndexClose": None,
            "entryTier": row.get("tier") or "",
            "entryZone": row.get("entryZone") or row.get("pullbackZone") or "",
            "doublePass": bool(row.get("doublePass")),
            "watchlistStatus": row.get("watchlistStatus") or "CANDIDATE",
            "entryActionScore": float(row.get("actionScore") or 0),
            "entrySimScore": float(row.get("similarityScore") or 0),
            "entryFlowTrendSimScore": row.get("flowTrendSimScore"),
            "entryRangePosPct": row.get("rangePosPct"),
            "entryReboundScore": float(row.get("reboundScore") or row.get("trendScore") or 0),
            "entryFlowScore": row.get("flowScore"),
            "entryDeepScore": flow.get("deepScore"),
            "entryDual5d": flow.get("recent5dDualIntensity"),
            "entryDeltaDual": flow.get("deltaDualIntensity"),
            "entrySafetyGrade": flow.get("safetyGrade"),
            "entryVolReboundRatio": float(row.get("volReboundRatio") or row.get("volDryRatio") or 0),
            "entryMa20ReclaimPct": float(row.get("ma20ReclaimPct") or 0),
            "entryPre60RsPct": float(feats.get("pre60_rs_pct") or row.get("rs60Pct") or 0),
            "remainingWeight": 1.0,
            "partial1Taken": False,
            "partial2Taken": False,
            "breakevenLocked": False,
            "partialExits": [],
            "holdDays": 0,
            "lastPrice": int(entry_px),
            "maxClose": int(entry_px),
            "grossRetPct": 0.0,
            "netRetPct": -ROUND_TRIP_COST_PCT,
            "lastRetPct": -ROUND_TRIP_COST_PCT,
            "indexReturnPct": 0.0,
            "alphaPct": -ROUND_TRIP_COST_PCT,
            "mfePct": 0.0,
            "maePct": 0.0,
            "lastCheckedDate": market_date,
            "priceSource": "entry_snapshot",
        }
        if track == "TRACK_B_PULLBACK":
            entry_rec["entryMa60Price"] = int(row.get("ma60") or 0)
            entry_rec["entryT0Price"] = 0
        else:
            entry_rec["entryT0Price"] = int(infer_t0_price(row))

        positions.append(entry_rec)
        open_keys.add((code, track))
        codes_entered_today.add(code)
        added_per_track[track] += 1
        if mkt == "KOSDAQ":
            kosdaq_per_track[track] += 1
        return True

    if "CHAMPION_SIM" not in entered_tracks_today:
        by_sim = sorted(sim_items, key=lambda x: -float(x.get("similarityScore") or 0))
        for r in by_sim:
            if added_per_track["CHAMPION_SIM"] >= 3:
                break
            try_add(r, "CHAMPION_SIM", require_flow=False)

    if "CHALLENGER_HYBRID" not in entered_tracks_today:
        tier_order = {"A_DOUBLE_PASS": 0, "B_PRICE_READY": 1, "C_WATCH": 2}
        eligible_a = [
            r for r in sim_items
            if r.get("tier") in ("A_DOUBLE_PASS", "B_PRICE_READY")
            and r.get("entryZone") != "OVERHEATED"
        ]
        eligible_a.sort(key=lambda x: (tier_order.get(x.get("tier"), 9), -float(x.get("actionScore") or 0)))
        for r in eligible_a:
            mkt_r = regime.get(str(r.get("market") or "KOSPI").upper(), "NEUTRAL")
            if mkt_r == "RISK_ON" and r.get("tier") != "A_DOUBLE_PASS":
                continue
            try_add(r, "CHALLENGER_HYBRID", require_flow=False)

    if "TRACK_B_PULLBACK" not in entered_tracks_today and pb_items:
        tier_order_b = {"A_DOUBLE_PASS": 0, "B_TREND_READY": 1}
        eligible_b = [r for r in pb_items if r.get("tier") in ("A_DOUBLE_PASS", "B_TREND_READY")]
        eligible_b.sort(key=lambda x: (tier_order_b.get(x.get("tier"), 9), -float(x.get("actionScore") or 0)))
        for r in eligible_b:
            try_add(r, "TRACK_B_PULLBACK", require_flow=True)

    added_today = sum(added_per_track.values())

    rules_dict = {
        "minEntryValEok": MIN_ENTRY_VAL_EOK,
        "maxKosdaqPerTrackPerDay": MAX_KOSDAQ_PER_TRACK_PER_DAY,
        "roundTripCostPct": ROUND_TRIP_COST_PCT,
        "stopLossPct": STOP_LOSS_PCT,
        "partial1ActivatePct": PARTIAL_1_ACTIVATE_PCT,
        "partial1Ratio": PARTIAL_1_RATIO,
        "breakevenLockPct": BREAKEVEN_LOCK_PCT,
        "partial2ActivatePct": PARTIAL_2_ACTIVATE_PCT,
        "partial2Ratio": PARTIAL_2_RATIO,
        "atrPeriod": ATR_PERIOD,
        "atrTrailActivatePct": ATR_TRAIL_ACTIVATE_PCT,
        "atrTrailMult": ATR_TRAIL_MULT,
        "atrTrailRangePct": [ATR_TRAIL_MIN_PCT, ATR_TRAIL_MAX_PCT],
        "zombieCheckDays": ZOMBIE_CHECK_DAYS,
        "zombieMinRetPct": ZOMBIE_MIN_RET_PCT,
        "winnerRideMinRetPct": WINNER_RIDE_MIN_RET_PCT,
        "maxHoldTradingDays": HARD_MAX_HOLD_DAYS,
    }

    ledger["updatedAt"] = now_str
    ledger["latestMarketDate"] = market_date
    ledger["rules"] = rules_dict
    ledger["positions"] = positions
    os.makedirs(os.path.dirname(LEDGER_JSON), exist_ok=True)
    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    stats_by_track = {t: calc_group_stats([p for p in positions if p.get("track") == t]) for t in TRACKS}
    closed_all = [p for p in positions if p.get("status") == "CLOSED"]
    winners = [p for p in closed_all if float(p.get("finalRetPct") or 0) > 0]
    losers = [p for p in closed_all if float(p.get("finalRetPct") or 0) <= 0]

    feat_keys = [
        ("entrySimScore", "유사도 점수"),
        ("entryFlowTrendSimScore", "T0 수급유사도"),
        ("entryReboundScore", "반전/눌림 점수"),
        ("entryFlowScore", "수급 점수"),
        ("entryVolReboundRatio", "거래량 배수"),
        ("entryMa20ReclaimPct", "20일선 이격(%)"),
        ("entryPre60RsPct", "60일 상대강도(%)"),
    ]
    feature_comparison = {}
    for k, label in feat_keys:
        w_vals = [float(w[k]) for w in winners if w.get(k) is not None]
        l_vals = [float(l[k]) for l in losers if l.get(k) is not None]
        feature_comparison[k] = {
            "label": label,
            "winnerMedian": round(median(w_vals), 2) if w_vals else 0.0,
            "loserMedian": round(median(l_vals), 2) if l_vals else 0.0,
        }

    open_positions = [p for p in positions if str(p.get("status") or "").upper() == "OPEN"]
    exit_signal_counts = {"EXIT_NOW": 0, "HEAT_WARN": 0, "TAKE_1ST": 0, "HOLD": 0}
    for p in open_positions:
        sg = str(p.get("exitSignal") or "HOLD")
        exit_signal_counts[sg] = exit_signal_counts.get(sg, 0) + 1

    exit_radar_summary = {
        "counts": exit_signal_counts,
        "winnerRidingCount": sum(1 for p in open_positions if p.get("winnerRiding")),
        "partialTakenCount": sum(1 for p in open_positions if p.get("partial1Taken")),
        "flowDivergenceCount": sum(1 for p in open_positions if p.get("flowDivergence")),
        "dangerDisclosureCount": sum(1 for p in open_positions if p.get("dangerDisclosures")),
        "partialEventsToday": partial_events_today,
    }

    mature_tracks = [(t, s) for t, s in stats_by_track.items() if s["closed"] >= 20]
    if len(mature_tracks) < 2:
        advice = "표본 축적 중 (최소 2개 트랙이 청산 20건 이상 쌓인 뒤 승격·비중 조정 권장)"
    else:
        best_t, best_s = max(mature_tracks, key=lambda x: x[1]["avgAlphaPct"])
        advice = f"{best_t} 알파 우세 (평균 알파 {best_s['avgAlphaPct']}%, 순수익 {best_s['avgRetPct']}%)"

    stoploss_guard = evaluate_stoploss_guard(closed_all, market_date)

    report = {
        "updatedAt": now_str,
        "latestMarketDate": market_date,
        "unifiedCore": "quant_execution_core",
        "ledgerFile": LEDGER_JSON,
        "migratedFromLegacy": migrated,
        "dailyGuardSkippedTracks": skipped_tracks,
        "riskReviewOpenPositions": risk_watch_codes,
        "rules": rules_dict,
        "stoplossGuard": stoploss_guard,
        "regimeGate": regime,
        "regimeDetail": regime_detail,
        "regimeQuotas": REGIME_QUOTAS,
        "todayDelta": {
            "added": added_today,
            "byTrack": added_per_track,
            "closed": closed_today,
            "partialExits": partial_events_today,
        },
        "exitRadarSummary": exit_radar_summary,
        "championStats": stats_by_track["CHAMPION_SIM"],
        "challengerStats": stats_by_track["CHALLENGER_HYBRID"],
        "trackBStats": stats_by_track["TRACK_B_PULLBACK"],
        "quantStats": compute_quantstats_tearsheet(closed_all),
        "openPositions": len(open_positions),
        "pendingEntries": sum(1 for p in positions if p.get("status") == "PENDING"),
        "featureComparison": feature_comparison,
        "promotionAdvice": advice,
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[EVOLVE] ledger={LEDGER_JSON} | marketDate={market_date} | regime={regime} | "
        f"added={added_per_track} | closed={closed_today} | partial={partial_events_today} | "
        f"exitRadar={exit_signal_counts} | open={len(open_positions)} | riskWatch={risk_watch_codes}"
    )


if __name__ == "__main__":
    main()
