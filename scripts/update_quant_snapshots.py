import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone

LOW52_PATH = "data/low52_signals.json"
OUT_PATH = "data/quant_snapshots.json"
SNAP_LIMIT = 20
MAX_DAYS = 120
KST = timezone(timedelta(hours=9))

RATE_RE = re.compile(
    r"(CD금리|KOFR|머니마켓|단기채|통안채|회사채|국고채|초단기|스팩|기업인수|SPAC|리츠|REIT)",
    re.IGNORECASE,
)


def to_num(val, fallback=0.0):
    try:
        n = float(val)
        return n if n == n else fallback
    except (TypeError, ValueError):
        return fallback


def is_halted_or_flat(s):
    sp = [to_num(v) for v in (s.get("sparkline") or []) if to_num(v) > 0]
    if len(sp) >= 10 and min(sp) == max(sp):
        return True
    if len(sp) >= 5:
        tail5 = sp[-5:]
        if min(tail5) == max(tail5) and to_num(s.get("diff"), 0.0) == 0.0:
            return True
    return False


def is_excluded_type(s):
    name = str(s.get("name") or "")
    code = str(s.get("code") or "")
    if s.get("isSpac") or s.get("isPreferred") or s.get("isReit") or s.get("isEtf"):
        return True
    if RATE_RE.search(name):
        return True
    if re.search(r"(\d*우[A-Z]?|우선주)$", name):
        return True
    if len(code) == 6 and code.isdigit() and code[5] != "0":
        return True
    return False


def compute_new_score(s):
    ew = s.get("eventWindow") or {}
    pre_int = to_num(ew.get("preDualIntensity"), 0.0)
    post_int = to_num(ew.get("postDualIntensity"), 0.0)
    delta_int = to_num(ew.get("deltaDualIntensity"), post_int - pre_int)
    cur_dual_int = to_num(s.get("dualIntensityPct"), 0.0)
    net_sum10 = to_num(s.get("foreignNet10"), 0.0) + to_num(s.get("instNet10"), 0.0)

    is_meaningful = (
        abs(net_sum10) >= 10000
        or abs(cur_dual_int) >= 1.0
        or abs(delta_int) >= 3.0
    )

    delta_score = max(0.0, min(45.0, (delta_int + 5.0) * 1.4))
    capitulation_score = (
        max(0.0, min(20.0, abs(pre_int) * 1.1)) if pre_int < 0 else 0.0
    )
    cur_int_score = max(0.0, min(25.0, (cur_dual_int + 3.0) * 1.6))
    prox_score = max(0.0, min(10.0, (25.0 - to_num(s.get("pctFromLow"), 50.0)) * 0.45))

    total = round(min(100.0, delta_score + capitulation_score + cur_int_score + prox_score), 1)
    return total, delta_int, is_meaningful


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            return default
        data = json.loads(raw)
        return data if isinstance(data, dict) else default
    except (json.JSONDecodeError, OSError):
        return default


def parse_kst_date(updated_at, now_kst):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(updated_at or ""))
    if m:
        return datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=KST)
    return now_kst


def snapshot_signature(new_items, legacy_items, benchmark):
    payload = {"newItems": new_items, "legacyItems": legacy_items, "benchmark": benchmark}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def main():
    now_kst = datetime.now(KST)
    low52 = load_json(LOW52_PATH, None)
    if not low52:
        raise FileNotFoundError(f"{LOW52_PATH} 파일이 없습니다.")

    updated_at = str((low52.get("summary") or {}).get("updatedAt") or "").strip()
    ref_dt = parse_kst_date(updated_at, now_kst)
    date_key = ref_dt.strftime("%Y-%m-%d")

    store = load_json(OUT_PATH, {"updatedAt": "", "snapshots": []})
    snapshots = list(store.get("snapshots") or [])

    if ref_dt.weekday() >= 5 or now_kst.weekday() >= 5:
        print(f"[SKIP] Weekend detected (ref={date_key}, now={now_kst.strftime('%Y-%m-%d %H:%M KST')})")
        return

    if snapshots and updated_at and snapshots[0].get("tag") == updated_at:
        print(f"[SKIP] Duplicate updatedAt tag: {updated_at}")
        return

    merged = {}
    for s in (low52.get("candidates") or []) + (low52.get("upperLimitSamples") or []):
        code = str(s.get("code") or "").strip().zfill(6)
        if not code or code in merged:
            continue
        merged[code] = s

    clean_pool = []
    for code, s in merged.items():
        if is_excluded_type(s) or is_halted_or_flat(s):
            continue
        price = to_num(s.get("price"), 0.0)
        if price <= 0:
            continue
        new_score, delta_int, is_meaningful = compute_new_score(s)
        clean_pool.append({
            "code": code,
            "name": str(s.get("name") or ""),
            "price": price,
            "pctFromLow": to_num(s.get("pctFromLow"), 999.0),
            "newScore": new_score,
            "deltaInt": delta_int,
            "isMeaningful": is_meaningful,
            "legacyScore": to_num(
                s.get("score") if s.get("score") is not None else s.get("similarityScore"),
                0.0,
            ),
        })

    if not clean_pool:
        print("[SKIP] No valid clean stocks in low52_signals.json")
        return

    new_candidates = [
        x for x in clean_pool
        if x["pctFromLow"] <= 25.0 and x["isMeaningful"] and x["deltaInt"] > 0
    ]
    new_candidates.sort(key=lambda x: x["newScore"], reverse=True)
    ranked_new = new_candidates if new_candidates else sorted(
        clean_pool, key=lambda x: x["newScore"], reverse=True
    )
    new_items = [
        {
            "code": x["code"],
            "name": x["name"],
            "entryPrice": x["price"],
            "score": x["newScore"],
            "pctFromLow": round(x["pctFromLow"], 2),
        }
        for x in ranked_new[:SNAP_LIMIT]
    ]

    legacy_sorted = sorted(clean_pool, key=lambda x: x["legacyScore"], reverse=True)
    legacy_items = [
        {
            "code": x["code"],
            "name": x["name"],
            "entryPrice": x["price"],
            "score": round(x["legacyScore"], 1),
            "pctFromLow": round(x["pctFromLow"], 2),
        }
        for x in legacy_sorted[:SNAP_LIMIT]
    ]

    benchmark_map = {}
    for x in clean_pool:
        if x["code"] not in benchmark_map:
            benchmark_map[x["code"]] = {
                "code": x["code"],
                "entryPrice": x["price"],
                "pctFromLow": round(x["pctFromLow"], 2),
            }
    benchmark = list(benchmark_map.values())

    new_sig = snapshot_signature(new_items, legacy_items, benchmark)
    if snapshots:
        prev = snapshots[0]
        prev_sig = snapshot_signature(
            prev.get("newItems") or [],
            prev.get("legacyItems") or [],
            prev.get("benchmark") or [],
        )
        if prev_sig == new_sig:
            print(f"[SKIP] Identical snapshot content for {date_key}")
            return

    snapshots = [s for s in snapshots if s.get("date") != date_key]
    snapshots.insert(0, {
        "date": date_key,
        "tag": updated_at or date_key,
        "recordedAtKst": now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
        "auto": True,
        "newItems": new_items,
        "legacyItems": legacy_items,
        "benchmark": benchmark,
    })
    snapshots = snapshots[:MAX_DAYS]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updatedAt": updated_at or now_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "snapshots": snapshots,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"[OK] {OUT_PATH} updated for {date_key}: "
        f"new={len(new_items)}, legacy={len(legacy_items)}, bench={len(benchmark)}"
    )


if __name__ == "__main__":
    main()
