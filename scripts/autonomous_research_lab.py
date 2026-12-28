"""
Autonomous Off-Hours Quant Research & Self-Improving Lab
(Inspired by Karpathy's autoresearch + Champion-vs-Challenger Purged Walk-Forward Evolution).

Strict Trading-Window Isolation:
- Trading weekdays 08:50 ~ 15:39 KST: HARD BLOCKED (trading-only window, exits cleanly with 0).
- Weekday After-Hours (15:40 ~ 08:49 KST), Weekends (Sat/Sun all day), and KRX Holidays (all day):
  Runs closed-loop scientific research:
    1) ML Ensemble Hyperparameter Evolution (Purged Date-Grouped CV + 5-Fold OOS AUC + Brier gate)
    2) Trading Strategy Exit-Policy Walk-Forward Backtest (60% Train / 40% OOS, outcome-window embargo)
    3) Multi-Signal Candidate Discovery Brief (Track A + AI-Duo + News Catalysts + Trade Memory)
    4) Persistent Experiment Ledger (testedSignatures avoid repeats) -> Next Training Auto-Apply
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_self_evolver as ae  # noqa: E402
from quant_execution_core import (  # noqa: E402
    EXECUTION_POLICY,
    KST,
    compute_net_return_pct,
    get_research_window_status,
)
from trade_reflection_memory import recall_trade_lessons  # noqa: E402

RAW_52W_GZ = "data/raw_52w_daily.json.gz"
SIM_JSON = "data/low52_t0_similarity.json"
AI_DUO_JSON = "data/ai_duo_bridge.json"
NEWS_JSON = "data/news_sentiment_snapshot.json"
MEMORY_JSON = "data/trade_reflection_memory.json"
RESEARCH_STATE_JSON = "data/research_lab_state.json"

DEFAULT_EXIT_POLICY = {
    "stopLossPct": float(EXECUTION_POLICY["stopLossPct"]),
    "partial1ActivatePct": float(EXECUTION_POLICY["partial1ActivatePct"]),
    "atrTrailMult": float(EXECUTION_POLICY["atrTrailMult"]),
    "zombieCheckDays": int(EXECUTION_POLICY["zombieCheckDays"]),
}


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def config_signature(cfg):
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:12]


def model_composite_score(cv):
    oos = float(cv.get("ensembleAuc") or 0.0)
    purged = float(cv.get("purgedAuc") if cv.get("purgedAuc") is not None else oos)
    brier = float(cv.get("brierScore") or 0.25)
    return round(0.55 * purged + 0.45 * oos - 0.15 * brier, 5)


def load_historical_stocks():
    if not os.path.exists(RAW_52W_GZ):
        return []
    try:
        with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        stocks = [s for s in (raw.get("stocks") or []) if isinstance(s, dict) and s.get("rows")]
        stocks.sort(key=lambda s: str(s.get("t0Date") or ""))
        return stocks
    except Exception:
        return []


def simulate_stock_trade(stock, exit_policy, entry_offset=5, max_hold=60):
    """Deterministic bar-by-bar walk-forward trade simulation with real 0.35% round-trip cost."""
    rows = stock.get("rows") or []
    t0_pos = stock.get("t0Pos")
    if t0_pos is None:
        return None
    entry_idx = int(t0_pos) + int(entry_offset)
    if entry_idx < 20 or entry_idx >= len(rows) - 3:
        return None

    ep = float(rows[entry_idx].get("c") or 0.0)
    if ep <= 0:
        return None

    # Pre-entry 20-day average daily range (%) as ATR proxy
    win = rows[entry_idx - 20:entry_idx]
    rngs = []
    for r in win:
        h, l, c = float(r.get("h") or 0), float(r.get("l") or 0), float(r.get("c") or 0)
        if h > 0 and l > 0 and c > 0:
            rngs.append(((h - l) / c) * 100.0)
    atr_pct = max(1.5, min(6.5, (sum(rngs) / len(rngs)) if rngs else 3.0))

    sl_pct = float(exit_policy["stopLossPct"])
    p1_pct = float(exit_policy["partial1ActivatePct"])
    trail_mult = float(exit_policy["atrTrailMult"])
    zombie_days = int(exit_policy["zombieCheckDays"])

    trail_drop_pct = max(4.0, min(11.0, atr_pct * trail_mult))
    partial1_taken = False
    partial1_ret = 0.0
    max_px = ep
    rem_ratio = 1.0
    final_ret = None
    hold_days = 0
    exit_reason = "MAX_HOLD"

    end_idx = min(len(rows) - 1, entry_idx + max_hold)
    for i in range(entry_idx + 1, end_idx + 1):
        hold_days = i - entry_idx
        bar = rows[i]
        c_px = float(bar.get("c") or 0.0)
        l_px = float(bar.get("l") or c_px)
        h_px = float(bar.get("h") or c_px)
        if c_px <= 0:
            continue

        if h_px > max_px:
            max_px = h_px

        # Compute effective stop (hard stop -> breakeven lock -> ATR trailing)
        hard_stop = ep * (1.0 + sl_pct / 100.0)
        be_stop = ep * 1.005 if partial1_taken else 0.0
        max_ret_pct = ((max_px - ep) / ep) * 100.0
        trail_stop = max_px * (1.0 - trail_drop_pct / 100.0) if max_ret_pct >= 8.0 else 0.0
        eff_stop = max(hard_stop, be_stop, trail_stop)

        # 1) Stop hit check
        if l_px <= eff_stop:
            exit_px = min(c_px, eff_stop)
            rem_ret = compute_net_return_pct(ep, exit_px)
            final_ret = (partial1_ret * 0.35 + rem_ret * 0.65) if partial1_taken else rem_ret
            exit_reason = "TRAIL_STOP" if eff_stop == trail_stop and trail_stop > hard_stop else ("BE_LOCK" if eff_stop == be_stop and be_stop > hard_stop else "HARD_STOP")
            break

        # 2) Partial 1st profit-taking (+p1_pct -> sell 35%, lock breakeven on 65%)
        gross_hi = ((h_px - ep) / ep) * 100.0
        if not partial1_taken and gross_hi >= p1_pct:
            partial1_taken = True
            partial1_ret = compute_net_return_pct(ep, ep * (1.0 + p1_pct / 100.0))
            rem_ratio = 0.65

        # 3) Conditional zombie time-stop
        gross_c = ((c_px - ep) / ep) * 100.0
        if hold_days >= zombie_days and gross_c < 3.0 and not partial1_taken:
            final_ret = compute_net_return_pct(ep, c_px)
            exit_reason = "ZOMBIE_TIME_STOP"
            break

    if final_ret is None:
        last_c = float(rows[end_idx].get("c") or ep)
        rem_ret = compute_net_return_pct(ep, last_c)
        final_ret = (partial1_ret * 0.35 + rem_ret * rem_ratio) if partial1_taken else rem_ret

    return {
        "code": stock.get("code"),
        "t0Date": stock.get("t0Date"),
        "finalRetPct": round(float(final_ret), 2),
        "holdDays": int(hold_days),
        "exitReason": exit_reason,
    }


def evaluate_exit_policy_subset(stocks, exit_policy):
    trades = [t for s in stocks if (t := simulate_stock_trade(s, exit_policy)) is not None]
    if not trades:
        return {"trades": 0, "winRatePct": 0.0, "avgRetPct": 0.0, "profitFactor": 0.0, "mddPct": 0.0, "score": -99.0}

    rets = [t["finalRetPct"] for t in trades]
    wins = [r for r in rets if r > 0]
    losses = [abs(r) for r in rets if r < 0]
    pf = (sum(wins) / sum(losses)) if losses else (3.0 if wins else 0.0)
    avg_ret = sum(rets) / len(rets)
    win_rate = len(wins) / len(rets) * 100.0

    # Equity curve MDD (assuming 20% portfolio allocation per trade)
    eq = 100.0
    peak = 100.0
    mdd = 0.0
    for r in rets:
        eq *= (1.0 + (r / 100.0) * 0.20)
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < mdd:
            mdd = dd

    score = avg_ret * min(3.0, pf) - 0.12 * abs(mdd)
    return {
        "trades": len(trades),
        "winRatePct": round(win_rate, 1),
        "avgRetPct": round(avg_ret, 2),
        "profitFactor": round(pf, 2),
        "mddPct": round(mdd, 2),
        "score": round(score, 3),
    }


def backtest_exit_policy_walkforward(stocks, exit_policy):
    """Chronological 60% Train / 40% Purged OOS split across dated historical trajectories."""
    if len(stocks) < 30:
        full = evaluate_exit_policy_subset(stocks, exit_policy)
        return full, full
    split_idx = int(len(stocks) * 0.60)
    dates = [s.get("t0Date") for s in stocks]
    train_idx = ae.embargo_train_indices(dates, range(split_idx), range(split_idx, len(stocks)))
    train_res = evaluate_exit_policy_subset([stocks[i] for i in train_idx], exit_policy)
    oos_res = evaluate_exit_policy_subset(stocks[split_idx:], exit_policy)
    return train_res, oos_res


def propose_model_challengers(champ_cfg, tested_sigs, rng, count=3):
    """Generate diverse, untested ML hyperparameter challengers around current Champion."""
    base = ae.normalize_model_cfg(champ_cfg)
    pool = []

    # Structured neighborhood search (weights, regularization, tree depth/leaf, SVC C)
    weight_opts = [
        [0.50, 0.30, 0.20], [0.45, 0.35, 0.20], [0.40, 0.35, 0.25],
        [0.55, 0.25, 0.20], [0.35, 0.40, 0.25], [0.45, 0.25, 0.30],
        [0.50, 0.25, 0.25], [0.40, 0.40, 0.20], [0.60, 0.25, 0.15],
    ]
    alpha_opts = [2.0, 3.5, 5.0, 7.5, 10.0, 14.0]
    depth_opts = [3, 4, 5, 6]
    leaf_opts = [3, 4, 5, 6, 8]
    svc_opts = [0.4, 0.6, 0.8, 1.2, 1.8]

    # Single-axis & coupled perturbations
    for w in weight_opts:
        c = dict(base, weights=w)
        pool.append((f"앙상블 비중 탐색 LR/ET/SVC={w}", c))
    for a in alpha_opts:
        if abs(a - base["lrAlpha"]) > 0.2:
            pool.append((f"RobustLR L2 규제 alpha={a} 탐색", dict(base, lrAlpha=a)))
    for d in depth_opts:
        if d != base["etMaxDepth"]:
            pool.append((f"ExtraTrees max_depth={d} 탐색", dict(base, etMaxDepth=d)))
    for lf in leaf_opts:
        if lf != base["etMinLeaf"]:
            pool.append((f"ExtraTrees min_samples_leaf={lf} 탐색", dict(base, etMinLeaf=lf)))
    for sc in svc_opts:
        if abs(sc - base["svcC"]) > 0.05:
            pool.append((f"CalibRBF-SVC C={sc} 탐색", dict(base, svcC=sc)))

    # Add random coupled mutations for later generations after grid neighbors are explored
    for _ in range(12):
        c = ae.normalize_model_cfg({
            "weights": rng.choice(weight_opts),
            "lrAlpha": rng.choice(alpha_opts),
            "etMaxDepth": rng.choice(depth_opts),
            "etMinLeaf": rng.choice(leaf_opts),
            "svcC": rng.choice(svc_opts),
        })
        pool.append((f"복합 하이퍼파라미터 탐색(α={c['lrAlpha']}, d={c['etMaxDepth']}, C={c['svcC']})", c))

    rng.shuffle(pool)
    picked = []
    seen_local = set(tested_sigs)
    for hyp, cfg in pool:
        norm = ae.normalize_model_cfg(cfg)
        sig = config_signature(norm)
        if sig in seen_local:
            continue
        seen_local.add(sig)
        picked.append((hyp, norm, sig))
        if len(picked) >= count:
            break
    return picked


def propose_exit_challengers(champ_exit, tested_sigs, rng, count=3):
    """Generate untested exit-strategy challengers within safe risk boundaries."""
    base = dict(champ_exit)
    sl_opts = [-6.0, -6.5, -7.0, -7.5, -8.0]
    p1_opts = [10.0, 12.0, 14.0, 16.0]
    tr_opts = [2.0, 2.3, 2.5, 2.8, 3.2]
    zb_opts = [15, 18, 20, 25]

    pool = []
    for sl in sl_opts:
        if sl != base["stopLossPct"]:
            pool.append((f"손절폭 {sl}% 조정 검증", dict(base, stopLossPct=sl)))
    for p1 in p1_opts:
        if p1 != base["partial1ActivatePct"]:
            pool.append((f"1차 분할익절 +{p1:.0f}% 조정 검증", dict(base, partial1ActivatePct=p1)))
    for tr in tr_opts:
        if tr != base["atrTrailMult"]:
            pool.append((f"ATR 트레일링 {tr}x 조정 검증", dict(base, atrTrailMult=tr)))
    for zb in zb_opts:
        if zb != base["zombieCheckDays"]:
            pool.append((f"타임스탑 {zb}거래일 조정 검증", dict(base, zombieCheckDays=zb)))
    for _ in range(10):
        c = {
            "stopLossPct": rng.choice(sl_opts),
            "partial1ActivatePct": rng.choice(p1_opts),
            "atrTrailMult": rng.choice(tr_opts),
            "zombieCheckDays": rng.choice(zb_opts),
        }
        pool.append((f"복합 청산전략(SL {c['stopLossPct']}%, P1 +{c['partial1ActivatePct']:.0f}%, ATR×{c['atrTrailMult']})", c))

    rng.shuffle(pool)
    picked = []
    seen_local = set(tested_sigs)
    for hyp, cfg in pool:
        sig = config_signature(cfg)
        if sig in seen_local:
            continue
        seen_local.add(sig)
        picked.append((hyp, cfg, sig))
        if len(picked) >= count:
            break
    return picked


def build_discovery_brief(sim_data, duo_bridge, news_snap, trade_memory):
    """Synthesize multi-signal next-day actionable watchlist for pre-market readiness."""
    duo_buy = (duo_bridge or {}).get("buyConsensusMap") or {}
    duo_peak = (duo_bridge or {}).get("peakExitAlertMap") or {}
    news_map = (news_snap or {}).get("byCode") or {}

    picks = []
    for it in (sim_data or {}).get("items") or []:
        if it.get("tier") not in ("A_DOUBLE_PASS", "B_PRICE_READY"):
            continue
        if it.get("riskBlocked") or (it.get("bullBear") or {}).get("valueTrapBlocked"):
            continue
        code = str(it.get("code") or "")
        ns = news_map.get(code) or it.get("newsSentiment") or {}
        if ns.get("riskBlocked"):
            continue
        pk = duo_peak.get(code) or it.get("aiDuoPeakExit") or {}
        if float(pk.get("peakRiskScore") or 0.0) >= 50.0:
            continue

        score = float(it.get("aiRankScore") or it.get("actionScore") or 0.0)
        badges = []
        if code in duo_buy or it.get("aiDuoConsensus"):
            score += 3.0
            badges.append("🤝AI-Duo")
        if ns.get("grade") == "CATALYST":
            score += 1.5
            badges.append("📰호재")
        if it.get("aiOodFlag"):
            score -= 3.0
            badges.append("⚠️OOD")
        mem = recall_trade_lessons(it, trade_memory)
        if mem.get("rankDelta"):
            score += float(mem["rankDelta"])
            badges.append("🧠" + mem["signal"])

        picks.append({
            "code": code,
            "name": it.get("name") or code,
            "market": it.get("market") or "KOSPI",
            "tier": it.get("tier"),
            "actionScore": it.get("actionScore"),
            "aiWinProbPct": it.get("aiWinProbPct"),
            "researchScore": round(score, 1),
            "badges": badges,
            "preMortem": (it.get("bullBear") or {}).get("preMortem") or "",
        })

    picks.sort(key=lambda x: (0 if x["tier"] == "A_DOUBLE_PASS" else 1, -x["researchScore"]))
    return picks[:8]


def send_telegram_research(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        res = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3900], "disable_web_page_preview": True},
            timeout=10,
        )
        return bool(res.ok)
    except Exception:
        return False


def run_research_session(now_kst=None, rounds=3, force_allow=False, save_state=True):
    """Execute one off-hours autonomous research session.
    Strictly blocks during KRX market hours (08:50~15:39 KST on trading weekdays).
    """
    dt = now_kst if now_kst is not None else datetime.now(KST)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    else:
        dt = dt.astimezone(KST)

    allowed, window_mode, window_note = get_research_window_status(dt)
    prev = load_json(RESEARCH_STATE_JSON, {})
    now_str = dt.strftime("%Y-%m-%d %H:%M:%S KST")

    if not allowed and not force_allow:
        print(f"🛑 [AUTONOMOUS LAB] {window_mode}: {window_note} ({now_str})")
        return {
            "ran": False,
            "windowMode": window_mode,
            "windowNote": window_note,
            "checkedAt": now_str,
            "promotedCount": 0,
        }

    cycle_no = int(prev.get("cycleCount") or 0) + 1
    rng = random.Random(int(dt.strftime("%Y%m%d%H")) + cycle_no * 37)

    # Never compare or promote on labels that condition on the future (any older target version).
    data_valid = ae.get_bootstrap_target_version() == ae.BOOTSTRAP_TARGET_VERSION
    if prev.get("targetVersion") != ae.BOOTSTRAP_TARGET_VERSION:
        prev = {k: prev[k] for k in ("cycleCount", "experimentHistory") if k in prev}

    champ_model = ae.normalize_model_cfg(prev.get("activeChampionModel"))
    champ_exit = dict(DEFAULT_EXIT_POLICY)
    if isinstance(prev.get("activeChampionExitPolicy"), dict):
        champ_exit.update(prev["activeChampionExitPolicy"])

    tested_model_sigs = list(prev.get("testedModelSignatures") or [])
    tested_exit_sigs = list(prev.get("testedExitSignatures") or [])
    if config_signature(champ_model) not in tested_model_sigs:
        tested_model_sigs.append(config_signature(champ_model))
    if config_signature(champ_exit) not in tested_exit_sigs:
        tested_exit_sigs.append(config_signature(champ_exit))

    experiments = list(prev.get("experimentHistory") or [])
    session_promoted = []

    # ── 1) ML Model Evolution Lab (Purged Date-Grouped CV + OOS AUC + Brier) ──
    X_boot, y_boot, w_boot, d_boot = ae.extract_bootstrap_dataset()
    champ_model_metrics = prev.get("championModelMetrics") or {}
    if data_valid and len(X_boot) >= 30:
        X_np = np.array(X_boot, dtype=float)
        y_np = np.array(y_boot, dtype=int)
        w_np = np.array(w_boot, dtype=float)

        champ_cv = ae.evaluate_ensemble_cv(X_np, y_np, w_np, dates=d_boot, model_cfg=champ_model)
        champ_m_score = model_composite_score(champ_cv)
        champ_model_metrics = {**champ_cv, "compositeScore": champ_m_score}

        challengers = propose_model_challengers(champ_model, tested_model_sigs, rng, count=max(1, int(rounds)))
        for hyp, cand_cfg, sig in challengers:
            tested_model_sigs.append(sig)
            cand_cv = ae.evaluate_ensemble_cv(X_np, y_np, w_np, dates=d_boot, model_cfg=cand_cfg)
            cand_score = model_composite_score(cand_cv)
            passes_floors = ae.model_validation_ready(cand_cv, ae.BOOTSTRAP_TARGET_VERSION)
            delta = round(cand_score - champ_m_score, 5)
            promoted = bool(passes_floors and delta >= 0.0015)

            if promoted:
                champ_model = cand_cfg
                champ_cv = cand_cv
                champ_m_score = cand_score
                champ_model_metrics = {**cand_cv, "compositeScore": champ_m_score}
                reason = f"Purged {cand_cv['purgedAuc']:.4f} / OOS {cand_cv['ensembleAuc']:.4f} / Brier {cand_cv['brierScore']:.4f} (Δ{delta:+.4f} 승격)"
                session_promoted.append(f"ML모델: {hyp} → {reason}")
            else:
                reason = (
                    f"하한 미달(OOS {cand_cv['ensembleAuc']:.4f}, Purged {cand_cv['purgedAuc']}, Brier {cand_cv['brierScore']:.4f})"
                    if not passes_floors
                    else f"챔피언 대비 개선 미달(Δ{delta:+.4f}, OOS {cand_cv['ensembleAuc']:.4f}, Purged {cand_cv['purgedAuc']})"
                )

            experiments.append({
                "cycle": cycle_no,
                "timestamp": now_str,
                "windowMode": window_mode,
                "domain": "ML_MODEL",
                "hypothesis": hyp,
                "signature": sig,
                "oosMetrics": {
                    "ensembleAuc": cand_cv.get("ensembleAuc"),
                    "purgedAuc": cand_cv.get("purgedAuc"),
                    "brierScore": cand_cv.get("brierScore"),
                    "compositeScore": cand_score,
                },
                "verdict": "PROMOTED" if promoted else "REJECTED",
                "reason": reason,
            })

    # ── 2) Walk-Forward Exit-Policy Strategy Lab (60% Train / 40% Purged OOS) ──
    stocks = load_historical_stocks()
    champ_exit_metrics = prev.get("championExitMetrics") or {}
    if data_valid and len(stocks) >= 30:
        tr_c, oos_c = backtest_exit_policy_walkforward(stocks, champ_exit)
        champ_exit_metrics = {"train": tr_c, "oos": oos_c}

        exit_cands = propose_exit_challengers(champ_exit, tested_exit_sigs, rng, count=max(1, int(rounds)))
        for hyp, cand_exit, sig in exit_cands:
            tested_exit_sigs.append(sig)
            tr_k, oos_k = backtest_exit_policy_walkforward(stocks, cand_exit)
            tr_imp = tr_k["score"] > tr_c["score"]
            oos_delta = round(oos_k["score"] - oos_c["score"], 3)
            oos_ok = (oos_k["trades"] >= 20 and oos_k["mddPct"] >= -35.0 and oos_delta >= 0.15)
            promoted = bool(tr_imp and oos_ok)

            if promoted:
                champ_exit = cand_exit
                tr_c, oos_c = tr_k, oos_k
                champ_exit_metrics = {"train": tr_c, "oos": oos_c}
                reason = f"Train {tr_k['score']:.2f} & OOS {oos_k['score']:.2f} (승률 {oos_k['winRatePct']}%, 평균 {oos_k['avgRetPct']:+.2f}%, PF {oos_k['profitFactor']}, MDD {oos_k['mddPct']}%)"
                session_promoted.append(f"매매전략: {hyp} → OOS {oos_k['avgRetPct']:+.2f}% / PF {oos_k['profitFactor']}")
            else:
                reason = f"OOS 검증 기각(Train {tr_k['score']:.2f} vs {tr_c['score']:.2f}, OOS Δ{oos_delta:+.2f}, MDD {oos_k['mddPct']}%)"

            experiments.append({
                "cycle": cycle_no,
                "timestamp": now_str,
                "windowMode": window_mode,
                "domain": "EXIT_STRATEGY",
                "hypothesis": hyp,
                "signature": sig,
                "oosMetrics": oos_k,
                "verdict": "PROMOTED" if promoted else "REJECTED",
                "reason": reason,
            })

    # ── 3) Multi-Signal Candidate Discovery Brief ──
    sim_data = load_json(SIM_JSON, {})
    duo_bridge = load_json(AI_DUO_JSON, {})
    news_snap = load_json(NEWS_JSON, {})
    trade_mem = load_json(MEMORY_JSON, {})
    discovery_brief = build_discovery_brief(sim_data, duo_bridge, news_snap, trade_mem)

    # ── 4) Next-Cycle Auto Hypotheses Queue ──
    next_queue = [
        f"ML 앙상블 다음 탐색: 현재 챔피언(LR α={champ_model['lrAlpha']}, ET d={champ_model['etMaxDepth']}/leaf={champ_model['etMinLeaf']}, SVC C={champ_model['svcC']}) 인접 변이",
        f"청산전략 다음 탐색: 현재 OOS 챔피언(SL {champ_exit['stopLossPct']}%, P1 +{champ_exit['partial1ActivatePct']:.0f}%, ATR×{champ_exit['atrTrailMult']}, 타임스탑 {champ_exit['zombieCheckDays']}일) 검증",
        f"실전 회고 반영 대기: 현재 청산 표본 {(trade_mem.get('summary') or {}).get('totalEpisodes', 0)}건 (KIS {(trade_mem.get('summary') or {}).get('kisEpisodes', 0)}건)",
    ]

    total_exp = len(experiments)
    total_promoted = sum(1 for e in experiments if e.get("verdict") == "PROMOTED")

    state_out = {
        "updatedAt": now_str,
        "cycleCount": cycle_no,
        "windowMode": window_mode,
        "windowNote": window_note,
        "targetVersion": ae.BOOTSTRAP_TARGET_VERSION,
        "validationNote": None if data_valid else "과거 표본이 사후 확정 저점 기준이라 성과 검증·승격을 중단했습니다. 당시 시점 기준 데이터로 재수집되면 재개합니다.",
        "tradingHoursBlocked": "08:50~15:40 KST (평일 정규장)",
        "stats": {
            "totalExperiments": total_exp,
            "totalPromoted": total_promoted,
            "testedModelConfigs": len(tested_model_sigs),
            "testedExitConfigs": len(tested_exit_sigs),
            "sessionPromotedCount": len(session_promoted),
        },
        "activeChampionModel": champ_model,
        "championModelMetrics": champ_model_metrics,
        "activeChampionExitPolicy": champ_exit,
        "championExitMetrics": champ_exit_metrics,
        "discoveryBrief": discovery_brief,
        "nextHypothesesQueue": next_queue,
        "testedModelSignatures": tested_model_sigs[-400:],
        "testedExitSignatures": tested_exit_sigs[-400:],
        "experimentHistory": experiments[-80:],
    }

    if save_state:
        os.makedirs(os.path.dirname(RESEARCH_STATE_JSON), exist_ok=True)
        with open(RESEARCH_STATE_JSON, "w", encoding="utf-8") as f:
            json.dump(state_out, f, ensure_ascii=False, indent=2)

    print(
        f"[AUTONOMOUS LAB] cycle={cycle_no} mode={window_mode} | "
        f"ML_OOS={champ_model_metrics.get('ensembleAuc')} Purged={champ_model_metrics.get('purgedAuc')} Brier={champ_model_metrics.get('brierScore')} | "
        f"EXIT_OOS={(champ_exit_metrics.get('oos') or {}).get('avgRetPct')}% PF={(champ_exit_metrics.get('oos') or {}).get('profitFactor')} | "
        f"promotedNow={len(session_promoted)} totalExp={total_exp} discovery={len(discovery_brief)}"
    )

    if session_promoted and save_state:
        msg = (
            f"🔬 [자율 퀀트 연구소] Cycle #{cycle_no} ({window_mode}) 신규 챔피언 승격!\n"
            + "\n".join(f"✅ {line}" for line in session_promoted)
            + f"\n📌 다음 훈련(ai_self_evolver)에 자동 반영됩니다. (발굴 후보 {len(discovery_brief)}종목)"
        )
        send_telegram_research(msg)

    return {
        "ran": True,
        "windowMode": window_mode,
        "cycleCount": cycle_no,
        "promotedCount": len(session_promoted),
        "state": state_out,
    }


def main():
    parser = argparse.ArgumentParser(description="Autonomous Off-Hours Quant Research Lab")
    parser.add_argument("--rounds", type=int, default=3, help="Challenger experiments per domain")
    args = parser.parse_args()
    run_research_session(rounds=max(1, min(6, args.rounds)))


if __name__ == "__main__":
    main()
