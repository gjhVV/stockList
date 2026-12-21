import json
import os
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))

FILES = {
    "high52_log": "data/high52_history_log.json",
    "watchlist": "data/low52_watchlist.json",
    "similarity": "data/low52_t0_similarity.json",
    "blueprint": "data/blueprint_52w_report.json",
    "ledger": "data/signal_ledger.json",
}
OUT_HEALTH = "data/pipeline_health.json"


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else None
    except (OSError, json.JSONDecodeError):
        return None


def main():
    now_str = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    report = {"checkedAt": now_str, "files": {}, "alerts": []}

    for key, path in FILES.items():
        data = load_json(path)
        exists = data is not None
        updated = data.get("updatedAt", "-") if isinstance(data, dict) else "-"
        report["files"][key] = {"path": path, "ok": exists, "updatedAt": updated}
        if not exists:
            report["alerts"].append(f"MISSING: {path}")

    # 1) 유사도 + 관찰 풀 교집합 점검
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
    }
    if success_cnt < 50:
        report["alerts"].append(
            f"LOW_SAMPLE: successCount={success_cnt} (<50, 유사도 점수는 참고 지표로만 사용 권장)"
        )

    # 2) 일일 신고가 로그 누적일 점검
    hlog = load_json(FILES["high52_log"]) or {}
    days = hlog.get("days") or hlog.get("history") or {}
    day_cnt = len(days) if isinstance(days, (dict, list)) else 0
    report["high52Log"] = {"accumulatedDays": day_cnt}

    # 3) 원장 오픈 포지션 점검
    ledger = load_json(FILES["ledger"]) or {}
    positions = ledger.get("positions") or ledger.get("items") or []
    open_cnt = sum(
        1 for p in positions
        if isinstance(p, dict) and str(p.get("status") or "").upper() in ("OPEN", "ACTIVE", "HOLDING")
    )
    report["ledger"] = {"totalRecords": len(positions), "openPositions": open_cnt}

    os.makedirs(os.path.dirname(OUT_HEALTH), exist_ok=True)
    with open(OUT_HEALTH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[HEALTH] checkedAt={now_str} | success={success_cnt} | cands={len(items)} | overlap={len(wl_overlap)} | logDays={day_cnt} | openLedger={open_cnt}")
    for a in report["alerts"]:
        print(f"  [ALERT] {a}")


if __name__ == "__main__":
    main()
