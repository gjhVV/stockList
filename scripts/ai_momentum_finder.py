import json
import math
import os
import re
from datetime import datetime, timedelta, timezone

LOW52_PATH = "data/low52_signals.json"
HIGH52_PATH = "data/high52_signals.json"
SNAPSHOTS_PATH = "data/quant_snapshots.json"
HISTORY_PATH = "data/momentum_history.json"
OUT_PATH = "data/ai_momentum_picks.json"

KST = timezone(timedelta(hours=9))
TOP_N = 20
MIN_MATURED_DAYS = 5
MIN_TRAIN_SAMPLES = 60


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


def normalize_stock(s):
    code = str(s.get("code") or "").strip().zfill(6)
    if not code or not code.isdigit():
        return None
    price = to_num(s.get("price"), 0.0)
    if price <= 0:
        return None
    high_ref = max(
        to_num(s.get("high52Price"), 0.0),
        to_num(s.get("recentHigh"), 0.0),
        to_num(s.get("prevHigh"), 0.0),
        price,
    )
    pct_from_high = ((price - high_ref) / high_ref) * 100.0 if high_ref > 0 else -99.0
    sp = [to_num(x, 0.0) for x in (s.get("sparkline") or []) if to_num(x, 0.0) > 0]

    ret5d = s.get("ret5d")
    if ret5d is None and len(sp) >= 6 and sp[-6] > 0:
        ret5d = ((price - sp[-6]) / sp[-6]) * 100.0
    ret10d = s.get("ret10d")
    if ret10d is None and len(sp) >= 11 and sp[-11] > 0:
        ret10d = ((price - sp[-11]) / sp[-11]) * 100.0

    return {
        "code": code,
        "name": str(s.get("name") or ""),
        "market": str(s.get("market") or ""),
        "price": price,
        "changePct": to_num(s.get("changePct") or s.get("diffPct"), 0.0),
        "pctFromHigh": round(pct_from_high, 2),
        "pctFromLow": round(to_num(s.get("pctFromLow"), 999.0), 2),
        "ret5d": round(to_num(ret5d, 0.0), 2) if ret5d is not None else None,
        "ret10d": round(to_num(ret10d, 0.0), 2) if ret10d is not None else None,
        "dualIntensityPct": to_num(s.get("dualIntensityPct"), 0.0),
        "flowNet10": to_num(s.get("foreignNet10"), 0.0) + to_num(s.get("instNet10"), 0.0),
    }


def build_pools(low52, high52):
    high52_pool = {}
    gainers_pool = {}

    if isinstance(high52, dict):
        for key in ("candidates", "leaders", "items", "breakouts", "upperLimitSamples"):
            for raw in high52.get(key) or []:
                item = normalize_stock(raw)
                if item and (item["pctFromHigh"] >= -5.0 or key == "breakouts"):
                    high52_pool[item["code"]] = item

    low_items = []
    if isinstance(low52, dict):
        for raw in low52.get("upperLimitSamples") or []:
            item = normalize_stock(raw)
            if item:
                low_items.append(item)
                if item["pctFromHigh"] >= -5.0:
                    high52_pool.setdefault(item["code"], item)

        candidates = [normalize_stock(raw) for raw in (low52.get("candidates") or [])]
        candidates = [x for x in candidates if x is not None]
        for item in candidates:
            if item["pctFromHigh"] >= -3.0:
                high52_pool.setdefault(item["code"], item)
        top_gainers = sorted(candidates, key=lambda x: x["changePct"], reverse=True)[:40]
        low_items.extend(top_gainers)

    for item in low_items:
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
    freq = min(40.0, feat["high52Hits10d"] * 5.0 + feat["high52Hits5d"] * 3.5)
    streak = min(20.0, feat["high52Streak"] * 5.0)
    prox = 20.0 if feat["pctFromHigh"] >= -2.0 else max(0.0, 20.0 + feat["pctFromHigh"] * 1.2)
    flow = max(0.0, min(20.0, (feat["dualIntensityPct"] + 2.0) * 2.5))
    return round(min(100.0, freq + streak + prox + flow), 1)


def score_gainer(feat):
    freq = min(35.0, feat["gainerHits10d"] * 4.5 + feat["gainerHits5d"] * 3.0)
    streak = min(15.0, feat["gainerStreak"] * 4.0)
    flow = max(0.0, min(25.0, (feat["dualIntensityPct"] + 2.0) * 2.8))
    # 단기 과열 추격 감점(ret5d > 35%)
    chase_penalty = max(0.0, (feat["ret5d"] - 35.0) * 0.7)
    base = 25.0 if -15.0 <= feat["ret5d"] <= 25.0 else 12.0
    return round(max(0.0, min(100.0, base + freq + streak + flow - chase_penalty)), 1)


def fit_time_split_model(snapshots, price_lookup, day_index, now_kst):
    # 미래 누수 방지: 경과 5일 이상 지난 스냅샷만 시간순 정렬 후 80/20 분할
    matured = [
        s for s in (snapshots or [])
        if isinstance(s, dict) and s.get("date") and elapsed_days(s.get("date"), now_kst) >= MIN_MATURED_DAYS
    ]
    matured.sort(key=lambda s: s["date"])

    X, y = [], []
    for snap in matured:
        d_map = day_index.get(snap["date"], {})
        h_map = d_map.get("high52", {})
        g_map = d_map.get("gainers", {})
        for bucket in ("newItems", "legacyItems"):
            for it in snap.get(bucket) or []:
                code = str(it.get("code") or "").zfill(6)
                entry = to_num(it.get("entryPrice"), 0.0)
                cur = to_num(price_lookup.get(code), entry)
                if entry <= 0 or cur <= 0:
                    continue
                ret = (cur - entry) / entry * 100.0
                in_h = 1.0 if code in h_map else 0.0
                in_g = 1.0 if code in g_map else 0.0
                pct_h = to_num((h_map.get(code) or g_map.get(code) or {}).get("pctFromHigh"), -15.0)
                chg = to_num((h_map.get(code) or g_map.get(code) or {}).get("changePct"), 0.0)
                X.append([pct_h, chg, in_h, in_g, in_h * in_g])
                y.append(1 if ret > 0 else 0)

    if len(X) < MIN_TRAIN_SAMPLES or len(set(y)) < 2:
        return None

    split = int(len(X) * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    if not X_va or len(set(y_tr)) < 2:
        return None

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=60, min_samples_leaf=12, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = float(clf.score(X_va, y_va)) * 100.0
        return clf, "HistGradientBoosting", round(acc, 1)
    except Exception:
        pass

    try:
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = float(clf.score(X_va, y_va)) * 100.0
        return clf, "DecisionTree", round(acc, 1)
    except Exception:
        return None


def main():
    now_kst = datetime.now(KST)
    low52 = load_json(LOW52_PATH, {})
    high52 = load_json(HIGH52_PATH, {})
    snapshots = (load_json(SNAPSHOTS_PATH, {}) or {}).get("snapshots") or []

    updated_at = str(((low52.get("summary") or {}).get("updatedAt")) or now_kst.strftime("%Y-%m-%d %H:%M KST"))
    date_key = extract_date_key(updated_at, now_kst)

    high52_pool, gainers_pool = build_pools(low52, high52)
    all_codes = sorted(set(high52_pool.keys()) | set(gainers_pool.keys()))
    if not all_codes:
        print("[SKIP] No pool records found")
        return

    days = update_history(date_key, high52_pool, gainers_pool)
    day_index = {d["date"]: d for d in days}
    price_lookup = {
        code: (high52_pool.get(code) or gainers_pool.get(code))["price"]
        for code in all_codes
    }
    model_bundle = fit_time_split_model(snapshots, price_lookup, day_index, now_kst)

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
            vec = [[feat["pctFromHigh"], src["changePct"], 1.0 if in_h else 0.0, 1.0 if in_g else 0.0, 1.0 if (in_h and in_g) else 0.0]]
            ml_prob = round(float(clf.predict_proba(vec)[0][1]) * 100.0, 1)
            ai_score = round(base_score * 0.65 + ml_prob * 0.35, 1)

        rows.append({
            "code": code,
            "name": src["name"],
            "market": src["market"],
            "price": src["price"],
            "changePct": src["changePct"],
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
        "historyDaysCount": len(days),
        "modelStatus": (
            f"{model_bundle[1]}(timeSplitValAcc={model_bundle[2]}%) + SeparatePools"
            if model_bundle is not None
            else f"SeparateHeuristicOnly(need>={MIN_TRAIN_SAMPLES}_matured_samples)"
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
        f"high52={len(high52_pool)}, gainers={len(gainers_pool)}, overlap={payload['counts']['overlap']}"
    )


if __name__ == "__main__":
    main()

