import json
import math
import os
import statistics
from datetime import datetime, timedelta, timezone

HIGH52_BACKTEST_PATH = "data/high52_backtest.json"
LOW52_SIGNALS_PATH = "data/low52_signals.json"
OUT_PATH = "data/low52_hypothesis_report.json"

KST = timezone(timedelta(hours=9))

MIN_POST_DAYS = 5
SUCCESS_MIN_RALLY_PCT = 30.0
SUCCESS_MIN_FROM_LOW_PCT = 30.0
CONTROL_MAX_FROM_LOW_PCT = 25.0
SHORT_RALLY_MAX_DAYS = 40
MID_RALLY_MIN_DAYS = 60

METRICS = [
    ("preForeignRate", "저점 전 외인 매수비율(%)", "pre"),
    ("preInstRate", "저점 전 기관 매수비율(%)", "pre"),
    ("preCombinedRate", "저점 전 외인·기관 합산비율(%)", "pre"),
    ("preDualIntensity", "저점 전 수급강도", "pre"),
    ("postForeignRate", "저점 후 외인 매수비율(%)", "post"),
    ("postInstRate", "저점 후 기관 매수비율(%)", "post"),
    ("postCombinedRate", "저점 후 외인·기관 합산비율(%)", "post"),
    ("postDualIntensity", "저점 후 수급강도", "post"),
    ("deltaForeignRate", "외인 매수비율 전환(Δ%p)", "delta"),
    ("deltaInstRate", "기관 매수비율 전환(Δ%p)", "delta"),
    ("deltaDualIntensity", "수급강도 전환(Δ강도)", "delta"),
]


def to_num(val, default=None):
    try:
        n = float(val)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        return json.loads(raw) if raw else default
    except (OSError, json.JSONDecodeError):
        return default


def is_excluded_instrument(raw):
    if raw.get("isSpac") or raw.get("isPreferred") or raw.get("isReit") or raw.get("isEtf"):
        return True
    name = str(raw.get("name") or "")
    if any(k in name for k in ("스팩", "SPAC", "리츠", "REIT")):
        return True
    return False


def is_flat_or_halted(raw):
    if raw.get("isHalted") or raw.get("isHalt") or raw.get("halted"):
        return True
    sp = [to_num(x) for x in (raw.get("sparkline") or [])]
    sp = [x for x in sp if x is not None and x > 0]
    if len(sp) >= 5 and min(sp) == max(sp):
        return True
    ch = to_num(raw.get("changePct"), 0.0)
    if len(sp) >= 5 and min(sp[-5:]) == max(sp[-5:]) and ch == 0.0:
        return True
    return False


def extract_record(raw):
    code = str(raw.get("code") or "").strip().zfill(6)
    if not code.isdigit():
        return None
    price = to_num(raw.get("price"))
    if price is None or price <= 0:
        return None

    ew = raw.get("eventWindow") or {}
    pre_days = int(to_num(ew.get("preDays"), 0) or 0)
    post_days = int(to_num(ew.get("postDays"), 0) or 0)

    pre_f = to_num(ew.get("preForeignRate"))
    pre_i = to_num(ew.get("preInstRate"))
    post_f = to_num(ew.get("postForeignRate"))
    post_i = to_num(ew.get("postInstRate"))
    pre_int = to_num(ew.get("preDualIntensity"))
    post_int = to_num(ew.get("postDualIntensity"))
    delta_int = to_num(ew.get("deltaDualIntensity"))
    if delta_int is None and pre_int is not None and post_int is not None:
        delta_int = post_int - pre_int

    if None in (pre_f, pre_i, post_f, post_i, pre_int, post_int, delta_int):
        return None

    pre_comb = (pre_f + pre_i) / 2.0
    post_comb = (post_f + post_i) / 2.0
    delta_f = post_f - pre_f
    delta_i = post_i - pre_i

    sp = [to_num(x) for x in (raw.get("sparkline") or [])]
    sp = [x for x in sp if x is not None and x > 0][-20:]

    ret5d = to_num(raw.get("ret5d"))
    if ret5d is None and len(sp) >= 6 and sp[-6] > 0:
        ret5d = ((sp[-1] - sp[-6]) / sp[-6]) * 100.0

    return {
        "code": code,
        "name": str(raw.get("name") or ""),
        "market": str(raw.get("market") or ""),
        "price": price,
        "changePct": round(to_num(raw.get("changePct"), 0.0), 2),
        "pctFromLow": round(to_num(raw.get("pctFromLow"), 999.0), 2),
        "rallyPct": round(to_num(raw.get("rallyPct"), 0.0), 2),
        "daysLowToHigh": int(to_num(raw.get("daysLowToHigh"), 0) or 0),
        "daysSinceLow": int(to_num(ew.get("daysSinceLow"), 0) or 0),
        "preDays": pre_days,
        "postDays": post_days,
        "ret5d": round(ret5d, 2) if ret5d is not None else None,
        "dualIntensityPct": round(to_num(raw.get("dualIntensityPct"), 0.0), 2),
        "sparkline": sp,
        "metrics": {
            "preForeignRate": round(pre_f, 2),
            "preInstRate": round(pre_i, 2),
            "preCombinedRate": round(pre_comb, 2),
            "preDualIntensity": round(pre_int, 2),
            "postForeignRate": round(post_f, 2),
            "postInstRate": round(post_i, 2),
            "postCombinedRate": round(post_comb, 2),
            "postDualIntensity": round(post_int, 2),
            "deltaForeignRate": round(delta_f, 2),
            "deltaInstRate": round(delta_i, 2),
            "deltaDualIntensity": round(delta_int, 2),
        },
    }


def sample_variance(vals, mean_v):
    if len(vals) < 2:
        return 0.0
    return sum((x - mean_v) ** 2 for x in vals) / (len(vals) - 1)


def compute_auc_high(pos, neg):
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def find_best_threshold(pos, neg, direction):
    combined = sorted(set(pos + neg))
    if len(combined) < 2:
        return None
    if len(combined) > 80:
        step = max(1, len(combined) // 80)
        grid = combined[::step]
    else:
        grid = combined

    base_rate = len(pos) / (len(pos) + len(neg))
    best = None
    for thr in grid:
        if direction == "higher":
            tp = sum(1 for x in pos if x >= thr)
            fp = sum(1 for x in neg if x >= thr)
        else:
            tp = sum(1 for x in pos if x <= thr)
            fp = sum(1 for x in neg if x <= thr)
        tpr = tp / len(pos)
        fpr = fp / len(neg)
        youden = tpr - fpr
        hit_total = tp + fp
        precision = (tp / hit_total) if hit_total > 0 else 0.0
        lift = (precision / base_rate) if base_rate > 0 else 1.0
        cand = (youden, lift, thr, tpr, fpr, precision)
        if best is None or (cand[0], cand[1]) > (best[0], best[1]):
            best = cand

    if best is None:
        return None
    youden, lift, thr, tpr, fpr, precision = best
    return {
        "threshold": round(thr, 2),
        "youdenJ": round(youden, 3),
        "tprPct": round(tpr * 100.0, 1),
        "fprPct": round(fpr * 100.0, 1),
        "precisionPct": round(precision * 100.0, 1),
        "lift": round(lift, 2),
    }


def analyze_cohort(success_rows, control_rows):
    results = []
    if len(success_rows) < 3 or len(control_rows) < 10:
        return results

    for key, label, phase in METRICS:
        pos = [r["metrics"][key] for r in success_rows]
        neg = [r["metrics"][key] for r in control_rows]

        m_pos = statistics.fmean(pos)
        m_neg = statistics.fmean(neg)
        med_pos = statistics.median(pos)
        med_neg = statistics.median(neg)
        v_pos = sample_variance(pos, m_pos)
        v_neg = sample_variance(neg, m_neg)

        df_pool = max(1, len(pos) + len(neg) - 2)
        pooled_sd = math.sqrt(((len(pos) - 1) * v_pos + (len(neg) - 1) * v_neg) / df_pool)
        cohen_d = (m_pos - m_neg) / pooled_sd if pooled_sd > 1e-9 else 0.0

        se_welch = math.sqrt((v_pos / len(pos)) + (v_neg / len(neg)))
        welch_t = (m_pos - m_neg) / se_welch if se_welch > 1e-9 else 0.0

        auc_high = compute_auc_high(pos, neg)
        direction = "higher" if auc_high >= 0.5 else "lower"
        sep_auc = auc_high if direction == "higher" else (1.0 - auc_high)
        thr_info = find_best_threshold(pos, neg, direction)

        if sep_auc >= 0.65 and abs(cohen_d) >= 0.35:
            verdict = "ADOPT"
        elif sep_auc >= 0.58:
            verdict = "SUB"
        else:
            verdict = "REJECT"

        results.append({
            "key": key,
            "label": label,
            "phase": phase,
            "direction": direction,
            "successMean": round(m_pos, 2),
            "controlMean": round(m_neg, 2),
            "meanDiff": round(m_pos - m_neg, 2),
            "successMedian": round(med_pos, 2),
            "controlMedian": round(med_neg, 2),
            "cohenD": round(cohen_d, 2),
            "welchT": round(welch_t, 2),
            "auc": round(sep_auc, 3),
            "verdict": verdict,
            **(thr_info or {}),
        })

    results.sort(key=lambda x: (x["auc"], abs(x["cohenD"])), reverse=True)
    return results


def select_validated_rules(metric_rows):
    adopted = [m for m in metric_rows if m["verdict"] == "ADOPT" and m.get("threshold") is not None]
    if len(adopted) >= 2:
        return adopted[:4], "VALIDATED"
    sub = [m for m in metric_rows if m["verdict"] in ("ADOPT", "SUB") and m.get("threshold") is not None]
    if sub:
        return sub[:3], "WEAK_SIGNAL"
    return metric_rows[:3], "NO_CLEAR_EDGE"


def score_control_candidates(control_rows, rules):
    if not rules:
        return []
    scored = []
    total_w = sum(max(0.05, r["auc"] - 0.5) for r in rules)

    for row in control_rows:
        matched = []
        w_score = 0.0
        for rule in rules:
            val = row["metrics"][rule["key"]]
            thr = rule["threshold"]
            ok = (val >= thr) if rule["direction"] == "higher" else (val <= thr)
            if ok:
                matched.append(f"{rule['label']} {'≥' if rule['direction'] == 'higher' else '≤'} {thr}")
                w_score += max(0.05, rule["auc"] - 0.5)

        if not matched:
            continue

        match_ratio = w_score / total_w if total_w > 0 else 0.0
        divergence = (row["ret5d"] is not None and row["ret5d"] < 0 and row["metrics"]["deltaDualIntensity"] > 0)
        final_score = round(min(100.0, match_ratio * 88.0 + (8.0 if divergence else 0.0) + max(0.0, min(4.0, row["metrics"]["deltaDualIntensity"] * 0.15))), 1)

        scored.append({
            "code": row["code"],
            "name": row["name"],
            "market": row["market"],
            "price": row["price"],
            "changePct": row["changePct"],
            "pctFromLow": row["pctFromLow"],
            "ret5d": row["ret5d"],
            "postDays": row["postDays"],
            "daysSinceLow": row["daysSinceLow"],
            "preDualIntensity": row["metrics"]["preDualIntensity"],
            "postDualIntensity": row["metrics"]["postDualIntensity"],
            "deltaDualIntensity": row["metrics"]["deltaDualIntensity"],
            "postForeignRate": row["metrics"]["postForeignRate"],
            "postInstRate": row["metrics"]["postInstRate"],
            "isDivergence": divergence,
            "passCount": len(matched),
            "ruleCount": len(rules),
            "matchedRules": matched,
            "labScore": final_score,
            "sparkline": row["sparkline"],
        })

    scored.sort(key=lambda x: (x["passCount"], x["labScore"], x["deltaDualIntensity"]), reverse=True)
    return scored[:40]


def main():
    now_kst = datetime.now(KST)
    high52_bt = load_json(HIGH52_BACKTEST_PATH, {})
    low52_sig = load_json(LOW52_SIGNALS_PATH, {})

    updated_at = (
        (low52_sig.get("summary") or {}).get("updatedAt")
        or (high52_bt.get("summary") or {}).get("updatedAt")
        or now_kst.strftime("%Y-%m-%d %H:%M:%S KST")
    )

    stats = {
        "rawSuccess": 0,
        "rawControl": 0,
        "droppedHaltedOrFlat": 0,
        "droppedImmaturePost": 0,
        "droppedInstrument": 0,
    }

    success_map = {}
    for raw in high52_bt.get("items") or []:
        stats["rawSuccess"] += 1
        if is_excluded_instrument(raw):
            stats["droppedInstrument"] += 1
            continue
        if is_flat_or_halted(raw):
            stats["droppedHaltedOrFlat"] += 1
            continue
        rec = extract_record(raw)
        if not rec:
            continue
        if rec["postDays"] < MIN_POST_DAYS:
            stats["droppedImmaturePost"] += 1
            continue
        if rec["rallyPct"] >= SUCCESS_MIN_RALLY_PCT and rec["pctFromLow"] >= SUCCESS_MIN_FROM_LOW_PCT:
            success_map[rec["code"]] = rec

    control_map = {}
    for raw in (low52_sig.get("candidates") or []) + (high52_bt.get("similarStocks") or []):
        stats["rawControl"] += 1
        code = str(raw.get("code") or "").strip().zfill(6)
        if code in success_map or code in control_map:
            continue
        if is_excluded_instrument(raw):
            stats["droppedInstrument"] += 1
            continue
        if is_flat_or_halted(raw):
            stats["droppedHaltedOrFlat"] += 1
            continue
        rec = extract_record(raw)
        if not rec:
            continue
        if rec["postDays"] < MIN_POST_DAYS:
            stats["droppedImmaturePost"] += 1
            continue
        if rec["pctFromLow"] <= CONTROL_MAX_FROM_LOW_PCT:
            control_map[code] = rec

    success_all = list(success_map.values())
    success_short = [r for r in success_all if 0 < r["daysLowToHigh"] <= SHORT_RALLY_MAX_DAYS]
    success_mid = [r for r in success_all if r["daysLowToHigh"] >= MID_RALLY_MIN_DAYS]
    control_all = list(control_map.values())

    overall_metrics = analyze_cohort(success_all, control_all)
    short_metrics = analyze_cohort(success_short, control_all)
    mid_metrics = analyze_cohort(success_mid, control_all)

    active_rules, signal_grade = select_validated_rules(overall_metrics)
    matched_candidates = score_control_candidates(control_all, active_rules)

    payload = {
        "updatedAt": updated_at,
        "signalGrade": signal_grade,
        "config": {
            "minPostDays": MIN_POST_DAYS,
            "successMinRallyPct": SUCCESS_MIN_RALLY_PCT,
            "controlMaxFromLowPct": CONTROL_MAX_FROM_LOW_PCT,
            "shortRallyMaxDays": SHORT_RALLY_MAX_DAYS,
            "midRallyMinDays": MID_RALLY_MIN_DAYS,
        },
        "counts": {
            "successAll": len(success_all),
            "successShort": len(success_short),
            "successMid": len(success_mid),
            "controlAll": len(control_all),
            "matchedCandidates": len(matched_candidates),
            **stats,
        },
        "cohorts": {
            "overall": overall_metrics,
            "short": short_metrics,
            "mid": mid_metrics,
        },
        "activeRules": active_rules,
        "matchedCandidates": matched_candidates,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    top_m = overall_metrics[0] if overall_metrics else None
    top_desc = f"{top_m['key']} AUC={top_m['auc']} d={top_m['cohenD']}" if top_m else "none"
    print(
        f"[OK] {OUT_PATH} saved | grade={signal_grade} | "
        f"success={len(success_all)} (short={len(success_short)}, mid={len(success_mid)}), "
        f"control={len(control_all)}, top={top_desc}, picks={len(matched_candidates)}"
    )


if __name__ == "__main__":
    main()

