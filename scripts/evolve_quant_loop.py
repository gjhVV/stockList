import gzip
import json
import os
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))

SIM_JSON = "data/low52_t0_similarity.json"
RAW_52W_GZ = "data/raw_52w_daily.json.gz"
LEDGER_JSON = "data/signal_ledger.json"
OUT_REPORT = "data/evolution_report.json"

MAX_HOLD_DAYS = 20
STOP_LOSS_PCT = -6.0
MIN_ENTRY_VAL_EOK = 3.0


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


def check_market_regime():
    """raw_52w_daily.json.gz의 지수 시리즈로 간단한 시장 레짐 판정"""
    if not os.path.exists(RAW_52W_GZ):
        return {"KOSPI": "NEUTRAL", "KOSDAQ": "NEUTRAL"}
    try:
        with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {"KOSPI": "NEUTRAL", "KOSDAQ": "NEUTRAL"}

    regime = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        rows = (raw.get("indexSeries") or {}).get(mkt) or []
        closes = [float(r["c"]) for r in rows if r.get("c")]
        if len(closes) < 20:
            regime[mkt] = "NEUTRAL"
            continue
        ma20 = sum(closes[-20:]) / 20.0
        last_c = closes[-1]
        if last_c >= ma20 * 1.01:
            regime[mkt] = "RISK_ON"
        elif last_c <= ma20 * 0.98:
            regime[mkt] = "RISK_OFF"
        else:
            regime[mkt] = "NEUTRAL"
    return regime


def calc_group_stats(records):
    closed = [r for r in records if r.get("status") == "CLOSED"]
    if not closed:
        return {"closed": 0, "winRatePct": 0.0, "avgRetPct": 0.0, "avgHoldDays": 0.0}
    rets = [float(r.get("finalRetPct") or 0.0) for r in closed]
    wins = sum(1 for x in rets if x > 0)
    holds = [int(r.get("holdDays") or 0) for r in closed]
    return {
        "closed": len(closed),
        "winRatePct": round(wins / len(closed) * 100.0, 1),
        "avgRetPct": round(sum(rets) / len(rets), 2),
        "avgHoldDays": round(sum(holds) / len(holds), 1),
    }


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

    regime = check_market_regime()

    # 1) 기존 OPEN 포지션 평가 및 자동 청산 (손절 / T0 이탈 / 20거래일 만기)
    closed_today = 0
    for pos in positions:
        if str(pos.get("status") or "").upper() != "OPEN":
            continue
        code = str(pos.get("code") or "")
        live = price_map.get(code)
        if not live:
            continue

        entry_price = float(pos.get("entryPrice") or 0)
        curr_price = float(live.get("currClose") or 0)
        if entry_price <= 0 or curr_price <= 0:
            continue

        ret_pct = round((curr_price - entry_price) / entry_price * 100.0, 2)
        pos["lastPrice"] = curr_price
        pos["lastRetPct"] = ret_pct
        pos["lastCheckedDate"] = today_str

        # 단순 경과일(영업일 근사치) 갱신
        entry_date_s = str(pos.get("entryDate") or today_str)
        try:
            hold_days = max(0, (now_kst.date() - datetime.strptime(entry_date_s, "%Y-%m-%d").date()).days)
        except ValueError:
            hold_days = int(pos.get("holdDays") or 0)
        pos["holdDays"] = hold_days

        exit_reason = None
        if ret_pct <= STOP_LOSS_PCT:
            exit_reason = f"STOP_LOSS({STOP_LOSS_PCT}%)"
        elif float(live.get("pctFromT0") or 0.0) < -1.0:
            exit_reason = "T0_BREAK"
        elif hold_days >= MAX_HOLD_DAYS:
            exit_reason = f"TIME_EXIT({MAX_HOLD_DAYS}d)"

        if exit_reason:
            pos["status"] = "CLOSED"
            pos["exitDate"] = today_str
            pos["exitPrice"] = curr_price
            pos["finalRetPct"] = ret_pct
            pos["exitReason"] = exit_reason
            closed_today += 1

    # 2) 신규 편입 (Champion: 유사도 상위 / Challenger: 합산점수 상위 + 게이트 통과)
    open_keys = {
        (str(p.get("code")), str(p.get("track") or "CHALLENGER"))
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

        feats = row.get("features") or {}
        positions.append({
            "code": code,
            "name": row.get("name") or code,
            "market": mkt,
            "track": track,
            "status": "OPEN",
            "entryDate": today_str,
            "entryPrice": float(row.get("currClose") or 0),
            "watchlistStatus": row.get("watchlistStatus") or "CANDIDATE",
            "entryActionScore": float(row.get("actionScore") or 0),
            "entrySimScore": float(row.get("similarityScore") or 0),
            "entryReboundScore": float(row.get("reboundScore") or 0),
            "entryVolReboundRatio": float(row.get("volReboundRatio") or 0),
            "entryMa20ReclaimPct": float(row.get("ma20ReclaimPct") or 0),
            "entryPre60RsPct": float(feats.get("pre60_rs_pct") or 0),
            "holdDays": 0,
            "lastRetPct": 0.0,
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

    # 3) 원장 저장
    ledger["updatedAt"] = now_str
    ledger["positions"] = positions
    os.makedirs(os.path.dirname(LEDGER_JSON), exist_ok=True)
    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    # 4) Champion vs Challenger 성과 및 승패 피처 중앙값 비교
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

    report = {
        "updatedAt": now_str,
        "regimeGate": regime,
        "todayDelta": {"added": added_today, "closed": closed_today},
        "championStats": calc_group_stats(champ),
        "challengerStats": calc_group_stats(chall),
        "openPositions": sum(1 for p in positions if p.get("status") == "OPEN"),
        "featureComparison": feature_comparison,
        "promotionAdvice": (
            "표본 축적 중 (각 트랙 청산 20건 이상 후 승격 판단 권장)"
            if len(closed_all) < 20
            else (
                "CHALLENGER 우세 (가중치 승격 검토 가능)"
                if calc_group_stats(chall)["avgRetPct"] > calc_group_stats(champ)["avgRetPct"]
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
