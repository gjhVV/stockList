"""
Cross-Engine Consensus & Champion-vs-Challenger Bridge
Connects gjhVV/stockList (Champion) with gjhVV/ai-duo (Challenger) via public GitHub Pages JSON.

1) Independent Second Opinion:
   - Flags stocks independently selected by BOTH stockList and ai-duo (buyConsensusMap).
   - Flags holdings/candidates warned by ai-duo peak_exit_snapshot (peakExitAlertMap).
2) Champion vs Challenger Scoreboard:
   - Tracks apples-to-apples ML calibration, live ledger progress, and daily history over 1-3 months.
"""

import json
import os
from datetime import datetime, timedelta, timezone

import requests

KST = timezone(timedelta(hours=9))
AI_DUO_BASE = os.environ.get("AI_DUO_BASE_URL", "https://gjhvv.github.io/ai-duo").rstrip("/")

SIM_JSON = "data/low52_t0_similarity.json"
PB_JSON = "data/high52_pullback.json"
AI_REPORT_JSON = "data/ai_evolver_report.json"
EVO_REPORT_JSON = "data/evolution_report.json"
KIS_LEDGER_JSON = "data/kis_trade_ledger.json"
OUT_BRIDGE_JSON = "data/ai_duo_bridge.json"


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def fetch_remote_json(rel_path, timeout=10):
    url = f"{AI_DUO_BASE}/{rel_path.lstrip('/')}"
    try:
        res = requests.get(url, timeout=timeout, headers={"User-Agent": "stockList-ai-duo-bridge/1.0"})
        if res.ok:
            return res.json()
        print(f"[AI-DUO BRIDGE] HTTP {res.status_code} for {url}")
    except Exception as exc:
        print(f"[AI-DUO BRIDGE] Fetch failed for {url}: {exc}")
    return None


def norm_code(raw):
    s = str(raw or "").strip().upper()
    return s.zfill(6) if s.isdigit() and len(s) <= 6 else s


def build_bridge_payload(radar, pullback, t0_pat, peak_exit, ml_snap, sim_data, pb_data, ai_rep, evo_rep, kis_led, prev_bridge, now_kst):
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")
    today_str = now_kst.strftime("%Y-%m-%d")

    buy_map = {}
    for src_name, items in [
        ("AI_DUO_RADAR", (radar or {}).get("candidates") or []),
        ("AI_DUO_T0", (t0_pat or {}).get("matched_low_candidates") or []),
        ("AI_DUO_PULLBACK", (pullback or {}).get("candidates") or []),
    ]:
        for idx, it in enumerate(items, 1):
            if not isinstance(it, dict):
                continue
            code = norm_code(it.get("ticker") or it.get("code"))
            if not code:
                continue
            score = it.get("total_score") if it.get("total_score") is not None else it.get("t0_match_score")
            rec = {
                "code": code,
                "name": str(it.get("name") or code),
                "source": src_name,
                "rank": int(it.get("rank") or idx),
                "totalScore": round(float(score), 1) if score is not None else None,
                "grade": str(it.get("grade") or ""),
                "reboundConfirmed": bool(it.get("rebound_confirmed")),
                "evidence": (it.get("evidence_reasons") or [])[:2],
            }
            prev = buy_map.get(code)
            if prev is None:
                rec["sources"] = [src_name]
                buy_map[code] = rec
            else:
                if src_name not in prev["sources"]:
                    prev["sources"].append(src_name)
                if (rec["totalScore"] or 0) > (prev["totalScore"] or 0):
                    prev["totalScore"] = rec["totalScore"]
                    prev["rank"] = rec["rank"]

    peak_map = {}
    for it in ((peak_exit or {}).get("peak_radar_items") or []):
        if not isinstance(it, dict):
            continue
        code = norm_code(it.get("ticker") or it.get("code"))
        if not code:
            continue
        risk_s = float(it.get("peak_risk_score") or 0.0)
        stage = str(it.get("sell_stage") or "")
        if risk_s >= 40.0 or stage in ("SPLIT_SELL_1", "SPLIT_SELL_2", "EXIT_NOW", "FULL_EXIT"):
            peak_map[code] = {
                "code": code,
                "name": str(it.get("name") or code),
                "peakRiskScore": round(risk_s, 1),
                "sellStage": stage,
                "recommendedAction": str(it.get("recommended_action") or ""),
            }

    # Find cross-consensus picks across stockList Track A & Track B
    sim_items = (sim_data or {}).get("items") or []
    pb_items = (pb_data or {}).get("items") or []
    cross_picks = []
    seen_cross = set()

    for track_label, rows in [("TRACK_A", sim_items), ("TRACK_B", pb_items)]:
        for r in rows:
            tier = str(r.get("tier") or "")
            if tier in ("D_SKIP", "RISK_BLOCK"):
                continue
            code = norm_code(r.get("code"))
            duo = buy_map.get(code)
            if not duo or code in seen_cross:
                continue
            seen_cross.add(code)
            cross_picks.append({
                "code": code,
                "name": r.get("name") or duo["name"],
                "market": r.get("market") or "KOSPI",
                "stockListTrack": track_label,
                "stockListTier": r.get("tier") or "",
                "stockListActionScore": r.get("actionScore"),
                "stockListAiWinProbPct": r.get("aiWinProbPct"),
                "aiDuoSources": duo["sources"],
                "aiDuoRank": duo["rank"],
                "aiDuoScore": duo["totalScore"],
                "aiDuoGrade": duo["grade"],
                "peakExitWarn": code in peak_map,
            })

    cross_picks.sort(
        key=lambda x: (
            0 if x["stockListTier"] == "A_DOUBLE_PASS" else 1,
            -(float(x["stockListActionScore"] or 0.0)),
            int(x["aiDuoRank"] or 99),
        )
    )

    # Champion (stockList) vs Challenger (ai-duo) Scoreboard
    sl_cv = (ai_rep or {}).get("cvMetrics") or {}
    sl_acc = (kis_led or {}).get("accountSummary") or {}
    sl_qs = (evo_rep or {}).get("quantStats") or {}
    sl_closed_kis = len((kis_led or {}).get("closedTrades") or [])
    sl_live_cnt = len((kis_led or {}).get("liveHoldings") or [])

    duo_meta = (radar or {}).get("meta") or {}
    duo_bt = (radar or {}).get("backtest") or {}
    duo_led = (ml_snap or {}).get("ledger_stats") or {}
    duo_val = (ml_snap or {}).get("validation") or {}

    scoreboard = {
        "champion": {
            "name": "stockList (Champion · 실모의 자동매매)",
            "modelFamily": sl_cv.get("modelFamily") or "RobustLR + ExtraTrees + CalibSVC",
            "aiGeneration": (ai_rep or {}).get("generation"),
            "aiOosAuc": sl_cv.get("ensembleAuc"),
            "aiPurgedAuc": sl_cv.get("purgedAuc"),
            "aiBrierScore": sl_cv.get("brierScore"),
            "top30HitRatePct": sl_cv.get("top30HitRatePct"),
            "top30Lift": sl_cv.get("top30Lift"),
            "kisLiveHoldings": sl_live_cnt,
            "kisTotalEvalAmt": sl_acc.get("totalEvalAmt"),
            "kisClosedTrades": sl_closed_kis,
            "simClosedTrades": sl_qs.get("trades", 0),
            "simProfitFactor": sl_qs.get("profitFactor"),
            "simMddPct": sl_qs.get("maxDrawdownPct"),
        },
        "challenger": {
            "name": "ai-duo (Challenger · 안티그래비티+코덱스)",
            "url": AI_DUO_BASE + "/",
            "marketDate": duo_meta.get("market_date"),
            "universeCount": duo_meta.get("universe_count"),
            "marketRegime": duo_meta.get("market_regime"),
            "mlOosAuc": round(float(duo_val["oos_auc"]), 4) if duo_val.get("oos_auc") is not None else None,
            "mlBrierScore": round(float(duo_val["brier_score"]), 4) if duo_val.get("brier_score") is not None else None,
            "ruleOosHitRate60dPct": duo_val.get("rule_oos_hit_rate_60d_pct"),
            "ruleOosAvgRet60dPct": duo_val.get("rule_oos_avg_return_60d_pct"),
            "loggedPicksTotal": duo_led.get("total_logged_picks", 0),
            "evaluated20dCount": duo_led.get("evaluated_20d_count", 0),
            "evaluated60dCount": duo_led.get("evaluated_60d_count", 0),
            "liveHitRate20dPct": duo_led.get("live_hit_rate_20d_pct"),
            "liveAvgRet20dPct": duo_led.get("live_avg_return_20d_pct"),
            "liveHitRate60dPct": duo_led.get("live_hit_rate_60d_pct"),
            "liveAvgRet60dPct": duo_led.get("live_avg_return_60d_pct"),
            "walkForwardHit60dPct": duo_bt.get("hit_rate_60d_pct"),
            "walkForwardAvgRet60dPct": duo_bt.get("avg_return_60d_pct"),
            "walkForwardMddPct": duo_bt.get("max_drawdown_pct"),
        },
    }

    hist = [h for h in ((prev_bridge or {}).get("history") or []) if isinstance(h, dict) and h.get("date") != today_str]
    hist.append({
        "date": today_str,
        "champAuc": scoreboard["champion"]["aiOosAuc"],
        "champEvalAmt": scoreboard["champion"]["kisTotalEvalAmt"],
        "challengerAuc": scoreboard["challenger"]["mlOosAuc"],
        "challengerLoggedPicks": scoreboard["challenger"]["loggedPicksTotal"],
        "challengerLiveHit20d": scoreboard["challenger"]["liveHitRate20dPct"],
        "crossConsensusCount": len(cross_picks),
        "peakAlertCount": len(peak_map),
    })
    hist = hist[-90:]

    return {
        "updatedAt": now_str,
        "sourceBaseUrl": AI_DUO_BASE,
        "syncStatus": "OK" if (radar or pullback or peak_exit or ml_snap) else "OFFLINE_FALLBACK",
        "counts": {
            "aiDuoBuyPool": len(buy_map),
            "aiDuoPeakAlerts": len(peak_map),
            "crossConsensus": len(cross_picks),
        },
        "crossConsensusPicks": cross_picks,
        "buyConsensusMap": buy_map,
        "peakExitAlertMap": peak_map,
        "championVsChallenger": scoreboard,
        "history": hist,
    }


def main():
    now_kst = datetime.now(KST)
    radar = fetch_remote_json("data/radar_snapshot.json")
    pullback = fetch_remote_json("data/pullback_snapshot.json")
    t0_pat = fetch_remote_json("data/t0_pattern_snapshot.json")
    peak_exit = fetch_remote_json("data/peak_exit_snapshot.json")
    ml_snap = fetch_remote_json("data/ml_snapshot.json")

    prev_bridge = load_json(OUT_BRIDGE_JSON, {})
    if not any([radar, pullback, t0_pat, peak_exit, ml_snap]):
        print("[AI-DUO BRIDGE] All remote fetches failed; preserving existing bridge snapshot.")
        return

    sim_data = load_json(SIM_JSON, {})
    pb_data = load_json(PB_JSON, {})
    ai_rep = load_json(AI_REPORT_JSON, {})
    evo_rep = load_json(EVO_REPORT_JSON, {})
    kis_led = load_json(KIS_LEDGER_JSON, {})

    payload = build_bridge_payload(
        radar, pullback, t0_pat, peak_exit, ml_snap,
        sim_data, pb_data, ai_rep, evo_rep, kis_led, prev_bridge, now_kst,
    )

    os.makedirs(os.path.dirname(OUT_BRIDGE_JSON), exist_ok=True)
    with open(OUT_BRIDGE_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Non-destructively annotate Track A items with aiDuoConsensus & aiDuoPeakExit
    if isinstance(sim_data.get("items"), list):
        buy_map = payload["buyConsensusMap"]
        peak_map = payload["peakExitAlertMap"]
        for it in sim_data["items"]:
            code = norm_code(it.get("code"))
            if code in buy_map:
                it["aiDuoConsensus"] = buy_map[code]
            else:
                it.pop("aiDuoConsensus", None)
            if code in peak_map:
                it["aiDuoPeakExit"] = peak_map[code]
            else:
                it.pop("aiDuoPeakExit", None)
        with open(SIM_JSON, "w", encoding="utf-8") as f:
            json.dump(sim_data, f, ensure_ascii=False, indent=2)

    c = payload["counts"]
    print(
        f"[AI-DUO BRIDGE] status={payload['syncStatus']} | aiDuoBuyPool={c['aiDuoBuyPool']} | "
        f"crossConsensus={c['crossConsensus']} | peakAlerts={c['aiDuoPeakAlerts']}"
    )
    for p in payload["crossConsensusPicks"][:8]:
        print(f"  🤝 {p['name']}({p['code']}) [{p['stockListTrack']}/{p['stockListTier']}] SL={p['stockListActionScore']} | Duo={p['aiDuoScore']}({','.join(p['aiDuoSources'])})")


if __name__ == "__main__":
    main()
