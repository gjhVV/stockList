import json
import math
import os
import re
from datetime import datetime, timedelta, timezone

LOW52_PATH = "data/low52_signals.json"
HIGH52_BACKTEST_PATH = "data/high52_backtest.json"
HIGH52_SIGNAL_PATH = "data/high52_signals.json"
SNAPSHOTS_PATH = "data/quant_snapshots.json"
HISTORY_PATH = "data/momentum_history.json"
OUT_PATH = "data/ai_momentum_picks.json"

KST = timezone(timedelta(hours=9))
GAINERS_TOP_N = 20
TOP_N = 20
MIN_MATURED_DAYS = 5
MIN_TRAIN_SAMPLES = 60
MIN_VAL_ACC = 52.0


def to_num(val, default=0.0):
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
        if not raw:
            return default
        return json.loads(raw)
    except (json.JSONDecodeError, OSError):
        return default


def extract_date_key(updated_at, now_kst):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(updated_at or ""))
    return m.group(1) if m else now_kst.strftime("%Y-%m-%d")


def elapsed_days(date_str, now_kst):
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(date_str or ""))
    if not m:
        return 0
    dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=KST)
    return max(0, (now_kst.date() - dt.date()).days)


def build_high52_ref_map(high52_bt, high52_sig):
    ref_map = {}
    for src in (high52_sig, high52_bt):
        if not isinstance(src, dict):
            continue
        for key in ("items", "similarStocks", "candidates", "leaders", "breakouts"):
            for raw in src.get(key) or []:
                code = str(raw.get("code") or "").strip().zfill(6)
                h52 = to_num(raw.get("high52Price"), 0.0)
                if code.isdigit() and h52 > 0:
                    ref_map[code] = max(ref_map.get(code, 0.0), h52)
    return ref_map


def normalize_stock(s, high52_ref_map):
    code = str(s.get("code") or "").strip().zfill(6)
    if not code or not code.isdigit():
        return None
    price = to_num(s.get("price"), 0.0)
    if price <= 0:
        return None

    sp = [to_num(x, 0.0) for x in (s.get("sparkline") or []) if to_num(x, 0.0) > 0]
    high52_price = max(to_num(s.get("high52Price"), 0.0), high52_ref_map.get(code, 0.0))
    high52_missing = high52_price <= 0

    if high52_price > 0:
        pct_from_high = round(((price - high52_price) / high52_price) * 100.0, 2)
    else:
        pct_from_high = None

    ret5d = s.get("ret5d")
    if ret5d is None and len(sp) >= 6 and sp[-6] > 0:
        ret5d = ((price - sp[-6]) / sp[-6]) * 100.0
    ret10d = s.get("ret10d")
    if ret10d is None and len(sp) >= 11 and sp[-11] > 0:
        ret10d = ((price - sp[-11]) / sp[-11]) * 100.0

    ew = s.get("eventWindow") or {}
    pre_int = to_num(ew.get("preDualIntensity"), 0.0)
    post_int = to_num(ew.get("postDualIntensity"), 0.0)
    delta_int = to_num(ew.get("deltaDualIntensity"), post_int - pre_int)

    return {
        "code": code,
        "name": str(s.get("name") or ""),
        "market": str(s.get("market") or ""),
        "price": price,
        "changePct": to_num(s.get("changePct") or s.get("diffPct"), 0.0),
        "high52Price": high52_price if high52_price > 0 else None,
        "high52Missing": high52_missing,
        "pctFromHigh": pct_from_high,
        "pctFromLow": round(to_num(s.get("pctFromLow"), 999.0), 2),
        "ret5d": round(to_num(ret5d, 0.0), 2) if ret5d is not None else None,
        "ret10d": round(to_num(ret10d, 0.0), 2) if ret10d is not None else None,
        "dualIntensityPct": to_num(s.get("dualIntensityPct"), 0.0),
        "deltaDualIntensity": round(delta_int, 2),
        "flowNet10": to_num(s.get("foreignNet10"), 0.0) + to_num(s.get("instNet10"), 0.0),
        "sparkline": sp[-20:],
    }


def build_pools(low52, high52_bt, high52_sig, high52_ref_map):
    high52_pool = {}
    gainers_pool = {}

    for src in (high52_bt, high52_sig):
        if not isinstance(src, dict):
            continue
        for key in ("items", "candidates", "leaders", "breakouts"):
            for raw in src.get(key) or []:
                item = normalize_stock(raw, high52_ref_map)
                if not item or item["pctFromHigh"] is None:
                    continue
                if item["pctFromHigh"] >= -15.0 or key in ("items", "breakouts"):
                    high52_pool[item["code"]] = item

    gainer_candidates = []
    if isinstance(low52, dict):
        for raw in low52.get("upperLimitSamples") or []:
            item = normalize_stock(raw, high52_ref_map)
            if item:
                gainer_candidates.append(item)

        norm_cands = [normalize_stock(raw, high52_ref_map) for raw in (low52.get("candidates") or [])]
        norm_cands = [x for x in norm_cands if x is not None]
        top_gainers = sorted(norm_cands, key=lambda x: x["changePct"], reverse=True)[:GAINERS_TOP_N]
        gainer_candidates.extend(top_gainers)

    gainer_candidates.sort(key=lambda x: x["changePct"], reverse=True)
    for item in gainer_candidates:
        if len(gainers_pool) >= GAINERS_TOP_N:
            break
        gainers_pool.setdefault(item["code"], item)

    return high52_pool, gainers_pool


def update_history(date_key, high52_pool, gainers_pool):
    history = load_json(HISTORY_PATH, {"days": []})
    days = [d for d in (history.get("days") or []) if isinstance(d, dict) and d.get("date")]
    days = [d for d in days if d["date"] != date_key]

    def compact_pool(pool):
        return {
            code: {
                "name": v["name"],
                "price": v["price"],
                "changePct": v["changePct"],
                "pctFromHigh": v["pctFromHigh"],
                "pctFromLow": v["pctFromLow"],
                "dualIntensityPct": v["dualIntensityPct"],
                "deltaDualIntensity": v["deltaDualIntensity"],
            }
            for code, v in pool.items()
        }

    days.insert(0, {
        "date": date_key,
        "high52": compact_pool(high52_pool),
        "gainers": compact_pool(gainers_pool),
    })
    days.sort(key=lambda d: d["date"], reverse=True)
    days = days[:30]

    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({"updatedAt": date_key, "days": days}, f, ensure_ascii=False, indent=2)
    return days


def pool_stats(code, days, pool_key):
    win5 = days[:5]
    win10 = days[:10]
    hit5 = sum(1 for d in win5 if code in (d.get(pool_key) or {}))
    hit10 = sum(1 for d in win10 if code in (d.get(pool_key) or {}))
    streak = 0
    for d in days:
        if code in (d.get(pool_key) or {}):
            streak += 1
        else:
            break
    return hit5, hit10, streak


def score_high52(feat):
    pct_h = feat["pctFromHigh"] if feat["pctFromHigh"] is not None else -30.0
    freq = min(35.0, feat["high52Hits10d"] * 4.5 + feat["high52Hits5d"] * 3.0)
    streak = min(15.0, feat["high52Streak"] * 4.0)
    prox = 20.0 if pct_h >= -5.0 else max(0.0, 20.0 + (pct_h + 5.0) * 0.8)
    flow = max(0.0, min(20.0, (feat["dualIntensityPct"] + 2.0) * 2.2))
    low_turn_bonus = 10.0 if (feat["pctFromLow"] <= 25.0 and feat["deltaDualIntensity"] > 0) else 0.0
    chase_penalty = max(0.0, (feat["ret5d"] - 35.0) * 0.6)
    return round(max(0.0, min(100.0, freq + streak + prox + flow + low_turn_bonus - chase_penalty)), 1)


def score_gainer(feat):
    freq = min(30.0, feat["gainerHits10d"] * 4.0 + feat["gainerHits5d"] * 2.5)
    streak = min(15.0, feat["gainerStreak"] * 3.5)
    flow = max(0.0, min(25.0, (feat["dualIntensityPct"] + 2.0) * 2.5))
    chase_penalty = max(0.0, (feat["ret5d"] - 35.0) * 0.7)
    base = 22.0 if -15.0 <= feat["ret5d"] <= 25.0 else 12.0
    rebound_bonus = 8.0 if (feat["ret5d"] < 0 and feat["deltaDualIntensity"] > 0) else 0.0
    return round(max(0.0, min(100.0, base + freq + streak + flow + rebound_bonus - chase_penalty)), 1)


def build_feature_vector(feat, change_pct, in_h, in_g):
    pct_h = feat["pctFromHigh"] if feat["pctFromHigh"] is not None else -30.0
    return [
        pct_h,
        feat["pctFromLow"] if feat["pctFromLow"] < 900 else 50.0,
        feat["ret5d"],
        feat["dualIntensityPct"],
        feat["deltaDualIntensity"],
        change_pct,
        1.0 if in_h else 0.0,
        1.0 if in_g else 0.0,
        1.0 if (in_h and in_g) else 0.0,
    ]


def fit_time_split_model(snapshots, latest_price_map, day_index, now_kst):
    matured = [
        s for s in (snapshots or [])
        if isinstance(s, dict) and s.get("date") and elapsed_days(s.get("date"), now_kst) >= MIN_MATURED_DAYS
    ]
    matured.sort(key=lambda s: s["date"])
    if len(matured) < 2:
        return None

    ordered_snaps = sorted(
        [s for s in (snapshots or []) if isinstance(s, dict) and s.get("date")],
        key=lambda s: s["date"],
    )
    snap_price_series = {}
    for s in ordered_snaps:
        for b in (s.get("benchmark") or []):
            c = str(b.get("code") or "").zfill(6)
            p = to_num(b.get("entryPrice"), 0.0)
            if c and p > 0:
                snap_price_series.setdefault(c, []).append((s["date"], p))

    def future_ref_price(code, s_date):
        for d, p in snap_price_series.get(code) or []:
            if d > s_date:
                return p
        return latest_price_map.get(code)

    X, y = [], []
    for snap in matured:
        s_date = snap["date"]
        d_map = day_index.get(s_date, {})
        h_map = d_map.get("high52", {})
        g_map = d_map.get("gainers", {})
        for bucket in ("newItems", "legacyItems"):
            for it in snap.get(bucket) or []:
                code = str(it.get("code") or "").zfill(6)
                entry = to_num(it.get("entryPrice"), 0.0)
                ref_price = future_ref_price(code, s_date)
                if entry <= 0 or not ref_price or ref_price <= 0:
                    continue
                ret = (ref_price - entry) / entry * 100.0
                st = h_map.get(code) or g_map.get(code) or {}
                in_h = 1.0 if code in h_map else 0.0
                in_g = 1.0 if code in g_map else 0.0
                feat = {
                    "pctFromHigh": to_num(st.get("pctFromHigh"), -30.0),
                    "pctFromLow": to_num(st.get("pctFromLow"), to_num(it.get("pctFromLow"), 50.0)),
                    "ret5d": 0.0,
                    "dualIntensityPct": to_num(st.get("dualIntensityPct"), 0.0),
                    "deltaDualIntensity": to_num(st.get("deltaDualIntensity"), 0.0),
                }
                X.append(build_feature_vector(feat, to_num(st.get("changePct"), 0.0), in_h, in_g))
                y.append(1 if ret > 0 else 0)

    if len(X) < MIN_TRAIN_SAMPLES or len(set(y)) < 2:
        return None

    split = int(len(X) * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    if not X_va or len(set(y_tr)) < 2:
        return None

    candidates = []
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=60, min_samples_leaf=12, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = float(clf.score(X_va, y_va)) * 100.0
        candidates.append((clf, "HistGradientBoosting", acc))
    except Exception:
        pass

    try:
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = float(clf.score(X_va, y_va)) * 100.0
        candidates.append((clf, "DecisionTree", acc))
    except Exception:
        pass

    if not candidates:
        return None

    best_clf, best_name, best_acc = max(candidates, key=lambda x: x[2])
    if best_acc < MIN_VAL_ACC:
        return None
    return best_clf, best_name, round(best_acc, 1)


def main():
    now_kst = datetime.now(KST)
    low52 = load_json(LOW52_PATH, {})
    high52_bt = load_json(HIGH52_BACKTEST_PATH, {})
    high52_sig = load_json(HIGH52_SIGNAL_PATH, {})
    snapshots = (load_json(SNAPSHOTS_PATH, {}) or {}).get("snapshots") or []

    updated_at = str(((low52.get("summary") or {}).get("updatedAt")) or now_kst.strftime("%Y-%m-%d %H:%M KST"))
    date_key = extract_date_key(updated_at, now_kst)

    high52_ref_map = build_high52_ref_map(high52_bt, high52_sig)
    high52_pool, gainers_pool = build_pools(low52, high52_bt, high52_sig, high52_ref_map)
    all_codes = sorted(set(high52_pool.keys()) | set(gainers_pool.keys()))
    if not all_codes:
        print("[SKIP] No pool records found")
        return

    days = update_history(date_key, high52_pool, gainers_pool)
    day_index = {d["date"]: d for d in days}
    latest_price_map = {
        code: (high52_pool.get(code) or gainers_pool.get(code))["price"]
        for code in all_codes
    }
    model_bundle = fit_time_split_model(snapshots, latest_price_map, day_index, now_kst)

    rows = []
    for code in all_codes:
        src = high52_pool.get(code) or gainers_pool.get(code)
        in_h = code in high52_pool
        in_g = code in gainers_pool
        overlap_type = "BOTH" if (in_h and in_g) else ("HIGH52_ONLY" if in_h else "GAINERS_ONLY")

        h5, h10, h_streak = pool_stats(code, days, "high52")
        g5, g10, g_streak = pool_stats(code, days, "gainers")

        feat = {
            "overlapType": overlap_type,
            "inHigh52Pool": in_h,
            "inGainersPool": in_g,
            "high52Hits5d": h5,
            "high52Hits10d": h10,
            "high52Streak": h_streak,
            "gainerHits5d": g5,
            "gainerHits10d": g10,
            "gainerStreak": g_streak,
            "pctFromHigh": src["pctFromHigh"],
            "pctFromLow": src["pctFromLow"],
            "ret5d": src["ret5d"] if src["ret5d"] is not None else 0.0,
            "ret10d": src["ret10d"] if src["ret10d"] is not None else 0.0,
            "dualIntensityPct": src["dualIntensityPct"],
            "deltaDualIntensity": src["deltaDualIntensity"],
            "flowNet10": src["flowNet10"],
        }

        h_score = score_high52(feat)
        g_score = score_gainer(feat)
        overlap_bonus = 12.0 if overlap_type == "BOTH" else 0.0
        base_score = round(min(100.0, max(h_score, g_score) * 0.7 + ((h_score + g_score) / 2.0) * 0.3 + overlap_bonus), 1)

        ml_prob = None
        ai_score = base_score
        if model_bundle is not None:
            clf, _, _ = model_bundle
            vec = [build_feature_vector(feat, src["changePct"], in_h, in_g)]
            ml_prob = round(float(clf.predict_proba(vec)[0][1]) * 100.0, 1)
            ai_score = round(base_score * 0.7 + ml_prob * 0.3, 1)

        rows.append({
            "code": code,
            "name": src["name"],
            "market": src["market"],
            "price": src["price"],
            "changePct": src["changePct"],
            "high52Price": src["high52Price"],
            "high52Missing": src["high52Missing"],
            "sparkline": src["sparkline"],
            "high52Score": h_score,
            "gainerScore": g_score,
            "aiScore": ai_score,
            "mlWinProb": ml_prob,
            **feat,
        })

    overlap_picks = sorted(
        [r for r in rows if r["overlapType"] == "BOTH"],
        key=lambda x: (x["aiScore"], x["high52Hits10d"] + x["gainerHits10d"]),
        reverse=True,
    )[:TOP_N]
    high52_picks = sorted(
        [r for r in rows if r["inHigh52Pool"]],
        key=lambda x: (x["high52Score"], x["high52Hits10d"]),
        reverse=True,
    )[:TOP_N]
    gainer_picks = sorted(
        [r for r in rows if r["inGainersPool"]],
        key=lambda x: (x["gainerScore"], x["gainerHits10d"]),
        reverse=True,
    )[:TOP_N]

    payload = {
        "updatedAt": updated_at,
        "date": date_key,
        "gainersPoolCap": GAINERS_TOP_N,
        "historyDaysCount": len(days),
        "modelStatus": (
            f"{model_bundle[1]}(timeSplitValAcc={model_bundle[2]}%) + SeparatePools"
            if model_bundle is not None
            else f"SeparateHeuristicOnly(need>={MIN_TRAIN_SAMPLES}_matured_samples_or_acc>={MIN_VAL_ACC}%)"
        ),
        "counts": {
            "high52Pool": len(high52_pool),
            "gainersPool": len(gainers_pool),
            "overlap": sum(1 for r in rows if r["overlapType"] == "BOTH"),
        },
        "overlapPicks": overlap_picks,
        "high52Picks": high52_picks,
        "gainerPicks": gainer_picks,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] {OUT_PATH} saved ({payload['modelStatus']}) | "
        f"high52={len(high52_pool)}, gainers={len(gainers_pool)} (cap={GAINERS_TOP_N}), overlap={payload['counts']['overlap']}"
    )


if __name__ == "__main__":
    main()
