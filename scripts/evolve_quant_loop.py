import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

KST = timezone(timedelta(hours=9))

SIM_JSON = "data/low52_t0_similarity.json"
RAW_52W_GZ = "data/raw_52w_daily.json.gz"
LEDGER_JSON = "data/signal_ledger.json"
OUT_REPORT = "data/evolution_report.json"

MAX_HOLD_TRADING_DAYS = 20
STOP_LOSS_PCT = -6.0
T0_BREAK_BUFFER = 0.99          # 고정된 진입 T0가 대비 -1% 이탈 시 손절
ROUND_TRIP_COST_PCT = 0.35      # 왕복 수수료·세금·슬리피지 추정치(%)
MIN_ENTRY_VAL_EOK = 3.0

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    m = n // 2
    return float(s[m]) if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def fetch_ohlcv(symbol, count=60):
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


def check_market_regime():
    """네이버 fchart 실시간 지수로 KOSPI/KOSDAQ 레짐 판정 (실패 시 raw_52w 폴백)"""
    fallback_raw = None
    regime = {}
    detail = {}

    for mkt in ("KOSPI", "KOSDAQ"):
        rows = fetch_ohlcv(mkt, count=40)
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

        regime[mkt] = state
        detail[mkt] = {
            "state": state,
            "lastDate": rows[-1]["d"],
            "close": round(last_c, 2),
            "ma20": round(ma20, 2),
            "distMa20Pct": dist_pct,
            "source": source,
        }

    return regime, detail


def calc_group_stats(records):
    closed = [r for r in records if r.get("status") == "CLOSED"]
    if not closed:
        return {
            "closed": 0,
            "winRatePct": 0.0,
            "avgRetPct": 0.0,
            "avgHoldDays": 0.0,
            "avgMfePct": 0.0,
            "avgMaePct": 0.0,
        }
    rets = [float(r.get("finalRetPct") or 0.0) for r in closed]
    wins = sum(1 for x in rets if x > 0)
    holds = [int(r.get("holdDays") or 0) for r in closed]
    mfes = [float(r.get("mfePct") or 0.0) for r in closed]
    maes = [float(r.get("maePct") or 0.0) for r in closed]
    return {
        "closed": len(closed),
        "winRatePct": round(wins / len(closed) * 100.0, 1),
        "avgRetPct": round(sum(rets) / len(rets), 2),
        "avgHoldDays": round(sum(holds) / len(holds), 1),
        "avgMfePct": round(sum(mfes) / len(mfes), 2),
        "avgMaePct": round(sum(maes) / len(maes), 2),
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


def main():
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    sim_data = load_json(SIM_JSON, {})
    items = sim_data.get("items") or []
    price_map = {str(r.get("code")): r for r in items if r.get("code")}

    ledger = load_json(LEDGER_JSON, {"updatedAt": now_str, "positions": []})
    positions = ledger.get("positions")
    if not isinstance(positions, list):
        positions = ledger.get("items") if isinstance(ledger.get("items"), list) else []

    regime, regime_detail = check_market_regime()

    # 1) 모든 OPEN 포지션의 최근 60거래일 OHLCV를 fchart에서 직접 병렬 조회 (유령 포지션 방지)
    open_codes = sorted({
        str(p.get("code") or "")
        for p in positions
        if str(p.get("status") or "").upper() == "OPEN" and p.get("code")
    })
    ohlcv_cache = {}
    if open_codes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for code, rows in zip(open_codes, ex.map(lambda c: fetch_ohlcv(c, count=60), open_codes)):
                if rows:
                    ohlcv_cache[code] = rows

    # 2) 기존 OPEN 포지션 평가 및 자동 청산 (고정 T0 이탈 / -6% 손절 / 20거래일 만기)
    closed_today = 0
    for pos in positions:
        if str(pos.get("status") or "").upper() != "OPEN":
            continue
        code = str(pos.get("code") or "")
        entry_price = float(pos.get("entryPrice") or 0)
        if entry_price <= 0:
            continue

        live = price_map.get(code)
        # 기존 포지션에 entryT0Price가 비어 있으면 1회 자동 보정
        if not pos.get("entryT0Price"):
            inferred_t0 = infer_t0_price(live)
            if inferred_t0 > 0:
                pos["entryT0Price"] = inferred_t0

        entry_date_s = str(pos.get("entryDate") or today_str).replace(".", "-")
        rows = ohlcv_cache.get(code) or []

        if rows:
            post_rows = [r for r in rows if r["d"] > entry_date_s]
            hold_td = len(post_rows)
            if post_rows:
                curr_price = float(post_rows[-1]["c"])
                last_trade_date = post_rows[-1]["d"]
                max_h = max(r["h"] for r in post_rows)
                min_l = min(r["l"] for r in post_rows)
                mfe_now = round((max_h - entry_price) / entry_price * 100.0, 2)
                mae_now = round((min_l - entry_price) / entry_price * 100.0, 2)
                pos["mfePct"] = max(float(pos.get("mfePct", mfe_now)), mfe_now)
                pos["maePct"] = min(float(pos.get("maePct", mae_now)), mae_now)
            else:
                curr_price = float(rows[-1]["c"])
                last_trade_date = rows[-1]["d"]
                pos.setdefault("mfePct", 0.0)
                pos.setdefault("maePct", 0.0)
            pos["priceSource"] = "fchart_live"
        elif live and float(live.get("currClose") or 0) > 0:
            curr_price = float(live["currClose"])
            last_trade_date = today_str
            try:
                hold_td = max(0, (now_kst.date() - datetime.strptime(entry_date_s, "%Y-%m-%d").date()).days)
            except ValueError:
                hold_td = int(pos.get("holdDays") or 0)
            pos["priceSource"] = "sim_fallback"
        else:
            continue

        gross_ret = round((curr_price - entry_price) / entry_price * 100.0, 2)
        pos["lastPrice"] = int(curr_price)
        pos["grossRetPct"] = gross_ret
        pos["lastRetPct"] = gross_ret
        pos["lastCheckedDate"] = last_trade_date
        pos["holdDays"] = hold_td

        # 진입 당일(hold_td == 0)에는 청산하지 않고, 최소 1거래일 경과 후 판정
        if hold_td < 1:
            continue

        entry_t0_price = float(pos.get("entryT0Price") or 0)
        exit_reason = None
        if gross_ret <= STOP_LOSS_PCT:
            exit_reason = f"STOP_LOSS({STOP_LOSS_PCT}%)"
        elif entry_t0_price > 0 and curr_price <= entry_t0_price * T0_BREAK_BUFFER:
            exit_reason = "T0_BREAK"
        elif hold_td >= MAX_HOLD_TRADING_DAYS:
            exit_reason = f"TIME_EXIT({MAX_HOLD_TRADING_DAYS}td)"

        if exit_reason:
            net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
            pos["status"] = "CLOSED"
            pos["exitDate"] = last_trade_date
            pos["exitPrice"] = int(curr_price)
            pos["grossRetPct"] = gross_ret
            pos["finalRetPct"] = net_ret
            pos["lastRetPct"] = net_ret
            pos["exitReason"] = exit_reason
            closed_today += 1

    # 3) 신규 편입 (Champion: 유사도 상위 / Challenger: 합산점수 상위 + 게이트 통과)
    open_keys = {
        (str(p.get("code")), str(p.get("track") or "CHALLENGER_HYBRID"))
        for p in positions
        if str(p.get("status") or "").upper() == "OPEN"
    }

    added_today = 0

    def try_add(row, track):
        nonlocal added_today
        code = str(row.get("code") or "")
        if not code or (code, track) in open_keys:
            return
        if float(row.get("avgVal20dEok") or 0.0) < MIN_ENTRY_VAL_EOK:
            return
        mkt = str(row.get("market") or "KOSPI").upper()
        if regime.get(mkt) == "RISK_OFF":
            return

        entry_px = float(row.get("currClose") or 0)
        if entry_px <= 0:
            return

        feats = row.get("features") or {}
        positions.append({
            "code": code,
            "name": row.get("name") or code,
            "market": mkt,
            "track": track,
            "status": "OPEN",
            "entryDate": today_str,
            "entryPrice": int(entry_px),
            "entryT0Price": int(infer_t0_price(row)),
            "watchlistStatus": row.get("watchlistStatus") or "CANDIDATE",
            "entryActionScore": float(row.get("actionScore") or 0),
            "entrySimScore": float(row.get("similarityScore") or 0),
            "entryReboundScore": float(row.get("reboundScore") or 0),
            "entryVolReboundRatio": float(row.get("volReboundRatio") or 0),
            "entryMa20ReclaimPct": float(row.get("ma20ReclaimPct") or 0),
            "entryPre60RsPct": float(feats.get("pre60_rs_pct") or 0),
            "holdDays": 0,
            "lastPrice": int(entry_px),
            "grossRetPct": 0.0,
            "lastRetPct": 0.0,
            "mfePct": 0.0,
            "maePct": 0.0,
            "priceSource": "entry_snapshot",
        })
        open_keys.add((code, track))
        added_today += 1

    by_sim = sorted(items, key=lambda x: -float(x.get("similarityScore") or 0))
    for r in by_sim[:3]:
        try_add(r, "CHAMPION_SIM")

    by_action = sorted(items, key=lambda x: -float(x.get("actionScore") or 0))
    for r in by_action[:5]:
        if str(r.get("watchlistStatus") or "").upper() in ("SIGNAL", "WATCHING") or float(r.get("ma20ReclaimPct") or -99) >= 0:
            try_add(r, "CHALLENGER_HYBRID")

    # 4) 원장 저장
    ledger["updatedAt"] = now_str
    ledger["costAssumedPct"] = ROUND_TRIP_COST_PCT
    ledger["positions"] = positions
    os.makedirs(os.path.dirname(LEDGER_JSON), exist_ok=True)
    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    # 5) Champion vs Challenger 성과 및 승패 피처 중앙값 비교
    champ = [p for p in positions if p.get("track") == "CHAMPION_SIM"]
    chall = [p for p in positions if p.get("track") == "CHALLENGER_HYBRID"]

    closed_all = [p for p in positions if p.get("status") == "CLOSED"]
    winners = [p for p in closed_all if float(p.get("finalRetPct") or 0) > 0]
    losers = [p for p in closed_all if float(p.get("finalRetPct") or 0) <= 0]

    feat_keys = [
        ("entrySimScore", "유사도 점수"),
        ("entryReboundScore", "반전 점수"),
        ("entryVolReboundRatio", "거래량 반전 배수"),
        ("entryMa20ReclaimPct", "20일선 이격(%)"),
        ("entryPre60RsPct", "60일 상대강도(%)"),
    ]
    feature_comparison = {
        k: {
            "label": label,
            "winnerMedian": round(median([float(w.get(k) or 0) for w in winners]), 2),
            "loserMedian": round(median([float(l.get(k) or 0) for l in losers]), 2),
        }
        for k, label in feat_keys
    }

    champ_stats = calc_group_stats(champ)
    chall_stats = calc_group_stats(chall)

    report = {
        "updatedAt": now_str,
        "costAssumedPct": ROUND_TRIP_COST_PCT,
        "maxHoldTradingDays": MAX_HOLD_TRADING_DAYS,
        "regimeGate": regime,
        "regimeDetail": regime_detail,
        "todayDelta": {"added": added_today, "closed": closed_today},
        "championStats": champ_stats,
        "challengerStats": chall_stats,
        "openPositions": sum(1 for p in positions if p.get("status") == "OPEN"),
        "featureComparison": feature_comparison,
        "promotionAdvice": (
            "표본 축적 중 (각 트랙 청산 20건 이상 후 승격 판단 권장)"
            if (champ_stats["closed"] < 20 or chall_stats["closed"] < 20)
            else (
                "CHALLENGER 우세 (가중치 승격 검토 가능)"
                if chall_stats["avgRetPct"] > champ_stats["avgRetPct"]
                else "CHAMPION 유지 (CHALLENGER 조건 재조정 권장)"
            )
        ),
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[EVOLVE] regime={regime} | added={added_today} | closed={closed_today} | "
        f"open={report['openPositions']} | advice={report['promotionAdvice']}"
    )


if __name__ == "__main__":
    main()
