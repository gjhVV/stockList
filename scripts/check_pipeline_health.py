import os
from datetime import datetime, timedelta, timezone

from quant_common import load_config, load_json, save_json
from quant_execution_core import latest_closed_session, session_of

KST = timezone(timedelta(hours=9))

FILES = {
    "latest_flow": "data/latest_flow.json",
    "low52": "data/low52_signals.json",
    "high52": "data/high52_backtest.json",
    "value_growth": "data/low52_value_growth.json",
    "riser_lows": "data/riser_lows.json",
    "high52_log": "data/high52_history_log.json",
    "watchlist": "data/low52_watchlist.json",
    "similarity": "data/low52_t0_similarity.json",
    "pullback": "data/high52_pullback.json",
    "deep_flow": "data/deep_flow_picks.json",
    "blueprint": "data/blueprint_52w_report.json",
    "ledger": "data/signal_ledger.json",
    "t0_ledger": "data/t0_sim_ledger.json",
    "evolution": "data/evolution_report.json",
}
OUT_HEALTH = "data/pipeline_health.json"


def snapshot_time(data):
    """Age of the data itself: a file rebuilt from old input reports the input's time."""
    return data.get("sourceUpdatedAt") or data.get("updatedAt") or (data.get("summary") or {}).get("updatedAt")


def lag_days(stamp, now_kst):
    """Calendar days between a snapshot's session and the latest closed one. None when the time is unusable."""
    try:
        covered = datetime.strptime(session_of(stamp), "%Y-%m-%d")
    except ValueError:
        return None
    return max(0, (datetime.strptime(latest_closed_session(now_kst), "%Y-%m-%d") - covered).days)


def main():
    now_kst = datetime.now(KST)
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")
    limits = load_config()["health"]
    report = {"checkedAt": now_str, "files": {}, "alerts": []}

    for key, path in FILES.items():
        data = load_json(path)
        exists = data is not None
        updated = (snapshot_time(data) if isinstance(data, dict) else None) or "-"
        lag = lag_days(updated, now_kst)
        fresh = lag is not None and lag <= limits["max_lag_days"].get(path, limits["default_max_lag_days"])
        report["files"][key] = {"path": path, "ok": exists and fresh, "updatedAt": updated, "lagDays": lag}
        if not exists:
            report["alerts"].append(f"MISSING: {path}")
        elif not fresh:
            report["alerts"].append(f"STALE: {path} (updatedAt={updated}, lagDays={lag})")

    # 1) 유사도 + 관찰 풀 교집합 점검 (Track A)
    sim = load_json(FILES["similarity"]) or {}
    items = sim.get("items") or []
    success_cnt = int(sim.get("successCount") or 0)
    wl_overlap = [
        r for r in items
        if str(r.get("watchlistStatus") or "").upper() in ("SIGNAL", "WATCHING", "WATCHING_NO_BP")
    ]
    report["similarity"] = {
        "successCount": success_cnt,
        "candidateCount": len(items),
        "droppedLowLiq": sim.get("droppedLowLiq", 0),
        "watchlistOverlap": len(wl_overlap),
        "topScore": items[0]["similarityScore"] if items else None,
        "doublePassCount": int(sim.get("doublePassCount") or 0),
    }
    if success_cnt < 50:
        report["alerts"].append(
            f"LOW_SAMPLE: successCount={success_cnt} (<50, 유사도 점수는 참고 지표로만 사용 권장)"
        )

    # 2) Track B (신고가 눌림목) 점검
    pb = load_json(FILES["pullback"]) or {}
    pb_items = pb.get("items") or []
    report["pullback"] = {
        "matchedCount": int(pb.get("matchedCount") or len(pb_items)),
        "doublePassCount": int(pb.get("doublePassCount") or 0),
        "deepFlowJoinedCount": int(pb.get("deepFlowJoinedCount") or 0),
        "summaryFlowJoinedCount": int(pb.get("summaryFlowJoinedCount") or 0),
    }

    # 3) 일일 신고가 로그 누적일 점검 (byDate / datesCount 스키마 지원)
    hlog = load_json(FILES["high52_log"]) or {}
    by_date = hlog.get("byDate") or hlog.get("days") or hlog.get("history") or {}
    day_cnt = int(hlog.get("datesCount") or (len(by_date) if isinstance(by_date, (dict, list)) else 0))
    unique_codes = int(hlog.get("uniqueCodesCount") or (len(hlog.get("stocks") or {}) if isinstance(hlog.get("stocks"), dict) else 0))
    report["high52Log"] = {
        "accumulatedDays": day_cnt,
        "uniqueCodesCount": unique_codes,
        "latestTradingDate": hlog.get("latestTradingDate", "-"),
    }

    # 4) Deep Flow 원장 점검 (signal_ledger.json: trades 키 우선)
    ledger = load_json(FILES["ledger"]) or {}
    trades = ledger.get("trades") or ledger.get("positions") or ledger.get("items") or []
    open_cnt = sum(
        1 for t in trades
        if isinstance(t, dict) and str(t.get("status") or "").upper() in ("OPEN", "ACTIVE", "HOLDING")
    )
    closed_cnt = sum(
        1 for t in trades
        if isinstance(t, dict) and str(t.get("status") or "").upper() == "CLOSED"
    )
    report["ledger"] = {
        "totalRecords": len(trades),
        "openPositions": open_cnt,
        "closedPositions": closed_cnt,
    }

    # 5) T0 진화 원장 점검 (t0_sim_ledger.json: positions 키)
    t0_ledger = load_json(FILES["t0_ledger"]) or {}
    t0_positions = t0_ledger.get("positions") or []
    t0_open = [
        p for p in t0_positions
        if isinstance(p, dict) and str(p.get("status") or "").upper() in ("OPEN", "ACTIVE", "HOLDING")
    ]
    t0_closed = [
        p for p in t0_positions
        if isinstance(p, dict) and str(p.get("status") or "").upper() == "CLOSED"
    ]
    by_track_open = {}
    exit_signal_counts = {"EXIT_NOW": 0, "HEAT_WARN": 0, "TAKE_1ST": 0, "HOLD": 0}
    risk_review_open = []
    exit_now_open = []
    for p in t0_open:
        tr = str(p.get("track") or "UNKNOWN")
        by_track_open[tr] = by_track_open.get(tr, 0) + 1
        sg = str(p.get("exitSignal") or "HOLD")
        exit_signal_counts[sg] = exit_signal_counts.get(sg, 0) + 1
        if sg == "EXIT_NOW":
            exit_now_open.append(f"{p.get('code', '')}({tr})")
        if p.get("riskReviewFlag"):
            risk_review_open.append(f"{p.get('code', '')}({tr})")
    report["t0Ledger"] = {
        "totalRecords": len(t0_positions),
        "openPositions": len(t0_open),
        "closedPositions": len(t0_closed),
        "byTrackOpen": by_track_open,
        "exitSignalCounts": exit_signal_counts,
        "riskReviewOpenPositions": risk_review_open,
    }
    if exit_now_open:
        report["alerts"].append(f"EXIT_NOW_OPEN: {', '.join(exit_now_open)}")
    if risk_review_open:
        report["alerts"].append(f"RISK_REVIEW_OPEN: {', '.join(risk_review_open)}")

    os.makedirs(os.path.dirname(OUT_HEALTH), exist_ok=True)
    save_json(OUT_HEALTH, report)

    print(
        f"[HEALTH] checkedAt={now_str} | success={success_cnt} | cands={len(items)} | overlap={len(wl_overlap)} | "
        f"pullback={report['pullback']['matchedCount']} | logDays={day_cnt}({unique_codes} codes) | "
        f"deepLedgerOpen={open_cnt}/{len(trades)} | t0LedgerOpen={len(t0_open)}/{len(t0_positions)}"
    )
    for a in report["alerts"]:
        print(f"  [ALERT] {a}")
    if any(a.startswith(("MISSING", "STALE")) for a in report["alerts"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
