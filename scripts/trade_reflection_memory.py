"""
Lightweight Episodic Trade Reflection Memory
(Adapted from hindsight / mem0 agent-memory pattern, zero external DB dependency).

Distills every closed trade from both simulated (t0_sim_ledger.json) and live KIS VTS
(kis_trade_ledger.json) ledgers into structured episodic lessons and pattern statistics
by (tier, entryZone, market, sector).

Anti-overfitting guard: pattern boosts/penalties only activate once a bucket accumulates
at least MIN_SAMPLES_FOR_ACTION (3) closed trades; until then it stays OBSERVING.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import os

KST = timezone(timedelta(hours=9))

T0_LEDGER_JSON = "data/t0_sim_ledger.json"
KIS_LEDGER_JSON = "data/kis_trade_ledger.json"
SIM_JSON = "data/low52_t0_similarity.json"
OUT_MEMORY_JSON = "data/trade_reflection_memory.json"

MIN_SAMPLES_FOR_ACTION = 3


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def _to_float(v, default=0.0):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def distill_lesson(trade):
    ret = _to_float(trade.get("finalRetPct"), 0.0)
    reason = str(trade.get("exitReason") or "EXIT")
    hold = int(_to_float(trade.get("holdDays"), 0))
    zone = str(trade.get("entryZone") or "UNKNOWN")
    if ret > 0:
        return f"수익청산({ret:+.1f}%, {hold}일, {reason}) — {zone} 진입 유효"
    if "STOP" in reason.upper() or "손절" in reason:
        return f"손절이탈({ret:+.1f}%, {hold}일) — {zone} 구간 변동성/수급 재점검 필요"
    if "TIME" in reason.upper() or "타임" in reason:
        return f"타임스탑({ret:+.1f}%, {hold}일) — 모멘텀 둔화 조기 교체 교훈"
    return f"손실청산({ret:+.1f}%, {hold}일, {reason}) — 진입 타이밍 보수화 필요"


def build_reflection_memory(t0_ledger, kis_ledger, sim_data, now_kst=None):
    now = now_kst or datetime.now(KST)
    sim_by_code = {str(x.get("code") or ""): x for x in ((sim_data or {}).get("items") or []) if x.get("code")}

    episodes = []
    seen_keys = set()

    # 1) KIS VTS closed trades (highest weight: real execution fills)
    for t in (kis_ledger or {}).get("closedTrades") or []:
        if not isinstance(t, dict) or t.get("finalRetPct") is None:
            continue
        code = str(t.get("code") or "")
        dedup = ("KIS", code, str(t.get("exitDate") or ""))
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        sm = sim_by_code.get(code) or {}
        ep = {
            "source": "KIS_VTS",
            "code": code,
            "name": str(t.get("name") or sm.get("name") or code),
            "market": str(t.get("market") or sm.get("market") or "KOSPI").upper(),
            "tier": str(t.get("tier") or sm.get("tier") or "A_DOUBLE_PASS"),
            "entryZone": str(t.get("entryZone") or sm.get("entryZone") or "UNKNOWN"),
            "sector": str(t.get("sector") or (sm.get("fundamentals") or {}).get("sectorName") or "UNKNOWN"),
            "entryDate": str(t.get("entryDate") or ""),
            "exitDate": str(t.get("exitDate") or ""),
            "holdDays": int(_to_float(t.get("holdDays"), 0)),
            "finalRetPct": round(_to_float(t.get("finalRetPct"), 0.0), 2),
            "exitReason": str(t.get("exitReason") or "KIS_EXIT"),
        }
        ep["outcome"] = "WIN" if ep["finalRetPct"] > 0 else "LOSS"
        ep["lesson"] = distill_lesson(ep)
        episodes.append(ep)

    # 2) Simulated T0 ledger closed positions
    for p in (t0_ledger or {}).get("positions") or []:
        if not isinstance(p, dict) or str(p.get("status") or "").upper() != "CLOSED":
            continue
        ret = p.get("finalRetPct") if p.get("finalRetPct") is not None else p.get("netRetPct")
        if ret is None:
            continue
        code = str(p.get("code") or "")
        dedup = ("SIM", code, str(p.get("exitDate") or p.get("entryDate") or ""))
        if dedup in seen_keys:
            continue
        seen_keys.add(dedup)
        sm = sim_by_code.get(code) or {}
        ep = {
            "source": "SIM_T0",
            "code": code,
            "name": str(p.get("name") or sm.get("name") or code),
            "market": str(p.get("market") or sm.get("market") or "KOSPI").upper(),
            "tier": str(p.get("tier") or p.get("track") or "TRACK_A"),
            "entryZone": str(p.get("entryZone") or sm.get("entryZone") or "UNKNOWN"),
            "sector": str(p.get("sector") or (sm.get("fundamentals") or {}).get("sectorName") or "UNKNOWN"),
            "entryDate": str(p.get("entryDate") or ""),
            "exitDate": str(p.get("exitDate") or ""),
            "holdDays": int(_to_float(p.get("holdDays"), 0)),
            "finalRetPct": round(_to_float(ret, 0.0), 2),
            "exitReason": str(p.get("exitReason") or p.get("closeReason") or "SIM_EXIT"),
        }
        ep["outcome"] = "WIN" if ep["finalRetPct"] > 0 else "LOSS"
        ep["lesson"] = distill_lesson(ep)
        episodes.append(ep)

    episodes.sort(key=lambda e: str(e.get("exitDate") or ""), reverse=True)

    # Build pattern memory buckets by key dimension
    raw_buckets = defaultdict(list)
    for ep in episodes:
        for dim in ("entryZone", "sector", "tier", "market"):
            val = str(ep.get(dim) or "").strip()
            if val and val != "UNKNOWN":
                raw_buckets[f"{dim}:{val}"].append(ep["finalRetPct"])

    pattern_stats = {}
    active_cautions = []
    active_edges = []
    for key, rets in sorted(raw_buckets.items()):
        n = len(rets)
        wins = sum(1 for r in rets if r > 0)
        win_rate = round(wins / n * 100.0, 1)
        avg_ret = round(sum(rets) / n, 2)
        if n >= MIN_SAMPLES_FOR_ACTION and win_rate <= 25.0 and avg_ret < 0:
            status = "CAUTION"
            active_cautions.append({"key": key, "count": n, "winRatePct": win_rate, "avgRetPct": avg_ret})
        elif n >= MIN_SAMPLES_FOR_ACTION and win_rate >= 70.0 and avg_ret > 3.0:
            status = "EDGE"
            active_edges.append({"key": key, "count": n, "winRatePct": win_rate, "avgRetPct": avg_ret})
        else:
            status = "OBSERVING"
        pattern_stats[key] = {
            "count": n,
            "wins": wins,
            "winRatePct": win_rate,
            "avgRetPct": avg_ret,
            "status": status,
        }

    total_n = len(episodes)
    total_wins = sum(1 for e in episodes if e["outcome"] == "WIN")
    kis_n = sum(1 for e in episodes if e["source"] == "KIS_VTS")

    return {
        "updatedAt": now.strftime("%Y-%m-%d %H:%M:%S KST"),
        "minSamplesForAction": MIN_SAMPLES_FOR_ACTION,
        "summary": {
            "totalEpisodes": total_n,
            "kisEpisodes": kis_n,
            "simEpisodes": total_n - kis_n,
            "overallWinRatePct": round(total_wins / total_n * 100.0, 1) if total_n else None,
            "activeCautionCount": len(active_cautions),
            "activeEdgeCount": len(active_edges),
            "mode": "ACTIVE" if (active_cautions or active_edges) else "OBSERVING",
        },
        "activeCautions": active_cautions,
        "activeEdges": active_edges,
        "patternStats": pattern_stats,
        "recentLessons": episodes[:12],
    }


def recall_trade_lessons(candidate, memory_data):
    """Query episodic trade memory for a candidate stock.
    Returns {signal: 'CAUTION'|'EDGE'|'OBSERVING', rankDelta: float, matchedKey, summary}.
    """
    stats = (memory_data or {}).get("patternStats") or {}
    if not stats:
        return {"signal": "OBSERVING", "rankDelta": 0.0, "matchedKey": None, "summary": ""}

    fn = candidate.get("fundamentals") or {}
    probe_keys = [
        f"sector:{fn.get('sectorName') or ''}",
        f"entryZone:{candidate.get('entryZone') or ''}",
        f"tier:{candidate.get('tier') or ''}",
    ]

    # Caution takes precedence over edge (capital preservation first)
    for k in probe_keys:
        st = stats.get(k)
        if st and st.get("status") == "CAUTION":
            return {
                "signal": "CAUTION",
                "rankDelta": -2.0,
                "matchedKey": k,
                "summary": f"회고주의({k}: {st['count']}건 승률 {st['winRatePct']}%, 평균 {st['avgRetPct']:+.1f}%)",
            }
    for k in probe_keys:
        st = stats.get(k)
        if st and st.get("status") == "EDGE":
            return {
                "signal": "EDGE",
                "rankDelta": 1.5,
                "matchedKey": k,
                "summary": f"회고우세({k}: {st['count']}건 승률 {st['winRatePct']}%, 평균 {st['avgRetPct']:+.1f}%)",
            }

    return {"signal": "OBSERVING", "rankDelta": 0.0, "matchedKey": None, "summary": ""}


def main():
    t0_led = load_json(T0_LEDGER_JSON, {})
    kis_led = load_json(KIS_LEDGER_JSON, {})
    sim_data = load_json(SIM_JSON, {})
    mem = build_reflection_memory(t0_led, kis_led, sim_data)

    os.makedirs(os.path.dirname(OUT_MEMORY_JSON), exist_ok=True)
    with open(OUT_MEMORY_JSON, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)

    s = mem["summary"]
    print(
        f"[TRADE MEMORY] mode={s['mode']} | episodes={s['totalEpisodes']} "
        f"(KIS={s['kisEpisodes']}, SIM={s['simEpisodes']}) | "
        f"cautions={s['activeCautionCount']} edges={s['activeEdgeCount']}"
    )


if __name__ == "__main__":
    main()
