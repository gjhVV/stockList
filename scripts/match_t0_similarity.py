import gzip
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

RAW_52W_GZ = "data/raw_52w_daily.json.gz"
WATCHLIST_JSON = "data/low52_watchlist.json"
LOW52_SIG_JSON = "data/low52_signals.json"
OUT_JSON = "data/low52_t0_similarity.json"

KST = timezone(timedelta(hours=9))
FCHART_COUNT = 200
LOOKBACK_52W = 120
SPARK_LEN = 60
MIN_CAND_AVG_VAL_20D_KRW = 200_000_000
FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')

FEATURES = [
    ("pre60_avg_range_pct", "60일 평균 변동폭(%)", 1.0),
    ("pre20_avg_range_pct", "20일 평균 변동폭(%)", 1.1),
    ("pre20_vol_ratio_vs60", "거래량 비율(20/60일)", 1.2),
    ("pre10_vol_ratio_vs60", "거래량 비율(10/60일)", 1.1),
    ("pre10_ret_pct", "최근 10일 등락률(%)", 0.9),
    ("pre20_ret_pct", "최근 20일 등락률(%)", 0.8),
    ("pre60_rs_pct", "60일 상대강도(%)", 1.15),
]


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
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def iqr(vals):
    if len(vals) < 4:
        return max(1e-6, (max(vals) - min(vals)) if vals else 1.0)
    s = sorted(vals)
    q1 = s[len(s) // 4]
    q3 = s[(len(s) * 3) // 4]
    return max(1e-6, q3 - q1)


def mean_safe(vals):
    return sum(vals) / len(vals) if vals else 0.0


def build_index_map(index_series):
    out = {}
    for mkt, rows in (index_series or {}).items():
        m = {}
        for r in (rows or []):
            d = r.get("d")
            c = r.get("c")
            if d and c:
                m[d] = float(c)
        out[mkt.upper()] = m
    return out


def calc_rs_pct(rows, end_idx, idx_map, market):
    m = idx_map.get((market or "KOSPI").upper()) or {}
    if not m or end_idx < 60:
        return 0.0
    d_now = rows[end_idx]["d"]
    d_prev = rows[end_idx - 60]["d"]
    c_now = rows[end_idx]["c"]
    c_prev = rows[end_idx - 60]["c"]
    if c_prev <= 0:
        return 0.0
    stock_ret = (c_now - c_prev) / c_prev * 100.0

    dates = sorted(m.keys())
    idx_now = m.get(d_now)
    idx_prev = m.get(d_prev)
    if not idx_now or not idx_prev:
        # 가장 가까운 날짜 매칭
        prev_dates = [d for d in dates if d <= d_now]
        if len(prev_dates) > 60:
            idx_now = m[prev_dates[-1]]
            idx_prev = m[prev_dates[-61]]
    if not idx_now or not idx_prev or idx_prev <= 0:
        return stock_ret
    mkt_ret = (idx_now - idx_prev) / idx_prev * 100.0
    return round(stock_ret - mkt_ret, 2)


def calc_window_features(rows, end_idx, idx_map=None, market="KOSPI"):
    if end_idx < 60:
        return None
    s60 = rows[end_idx - 59:end_idx + 1]
    s20 = rows[end_idx - 19:end_idx + 1]
    s10 = rows[end_idx - 9:end_idx + 1]

    def avg_range_pct(seg):
        arr = []
        for r in seg:
            c = r.get("c", 0)
            if c > 0:
                arr.append((r.get("h", c) - r.get("l", c)) / c * 100.0)
        return mean_safe(arr)

    v60 = max(1.0, mean_safe([r.get("v", 0) for r in s60]))
    v20 = mean_safe([r.get("v", 0) for r in s20])
    v10 = mean_safe([r.get("v", 0) for r in s10])

    c_end = rows[end_idx].get("c", 0)
    c_10 = rows[end_idx - 10].get("c", c_end)
    c_20 = rows[end_idx - 20].get("c", c_end)
    if c_end <= 0 or c_10 <= 0 or c_20 <= 0:
        return None

    rs_pct = calc_rs_pct(rows, end_idx, idx_map or {}, market)

    return {
        "pre60_avg_range_pct": round(avg_range_pct(s60), 3),
        "pre20_avg_range_pct": round(avg_range_pct(s20), 3),
        "pre20_vol_ratio_vs60": round(v20 / v60, 3),
        "pre10_vol_ratio_vs60": round(v10 / v60, 3),
        "pre10_ret_pct": round((c_end - c_10) / c_10 * 100.0, 2),
        "pre20_ret_pct": round((c_end - c_20) / c_20 * 100.0, 2),
        "pre60_rs_pct": rs_pct,
    }


def fetch_ohlcv(code):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count={FCHART_COUNT}&requestType=0"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code != 200:
            return []
        rows = []
        for m in FCHART_ROW_RE.finditer(res.text):
            d8, o_s, h_s, l_s, c_s, v_s = m.groups()
            c = float(c_s)
            if c <= 0:
                continue
            rows.append({
                "d": f"{d8[:4]}.{d8[4:6]}.{d8[6:8]}",
                "o": float(o_s),
                "h": float(h_s),
                "l": float(l_s),
                "c": c,
                "v": max(0, int(float(v_s))),
            })
        rows.sort(key=lambda x: x["d"])
        return rows
    except Exception:
        return []


def collect_candidates():
    cands = {}
    wl = load_json(WATCHLIST_JSON, {})
    for key in ("signals", "watchlist"):
        for r in (wl.get(key) or []):
            if not isinstance(r, dict):
                continue
            code = str(r.get("code") or "").strip().zfill(6)
            if len(code) == 6:
                cands[code] = {
                    "code": code,
                    "name": r.get("name") or code,
                    "market": r.get("market") or "KOSPI",
                    "source": "watchlist",
                    "t0Date": r.get("t0Date") or "",
                    "pctFromT0": r.get("pctFromT0"),
                    "watchlistStatus": r.get("status") or ("SIGNAL" if key == "signals" else "WATCHING"),
                    "adoptsMatched": r.get("adoptsMatched") or "",
                }

    sig = load_json(LOW52_SIG_JSON, {})
    for key in ("items", "picks", "candidates", "signals"):
        for r in (sig.get(key) or []):
            if not isinstance(r, dict):
                continue
            code = str(r.get("code") or r.get("itemCode") or "").strip().zfill(6)
            if len(code) == 6 and code not in cands:
                cands[code] = {
                    "code": code,
                    "name": r.get("name") or r.get("stockName") or code,
                    "market": r.get("market") or "KOSPI",
                    "source": "low52_sig",
                    "t0Date": r.get("t0Date") or "",
                    "pctFromT0": r.get("pctFromT0"),
                    "watchlistStatus": "CANDIDATE",
                    "adoptsMatched": "",
                }
    return list(cands.values())


def similarity_score(vec, center, scale):
    num = 0.0
    den = 0.0
    details = []
    for key, label, w in FEATURES:
        d = abs(vec[key] - center[key]) / max(scale[key], 1e-6)
        item_sim = math.exp(-0.55 * d) * 100.0
        num += item_sim * w
        den += w
        details.append({
            "key": key,
            "label": label,
            "value": vec[key],
            "targetMedian": round(center[key], 3),
            "sim": round(item_sim, 1),
        })
    details.sort(key=lambda x: -x["sim"])
    return round(num / den, 1), details


def days_age_factor(days_from_t0):
    """T0 경과일이 너무 길거나 0일 직후일 때 과신 방지용 완만한 보정 (0.88~1.03)"""
    if 3 <= days_from_t0 <= 35:
        return 1.03
    if days_from_t0 <= 60:
        return 1.0
    excess = days_from_t0 - 60
    return max(0.88, 1.0 - excess * 0.002)


def main():
    if not os.path.exists(RAW_52W_GZ):
        print(f"[ERROR] Missing {RAW_52W_GZ}")
        return

    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    idx_map = build_index_map(raw.get("indexSeries"))
    success_profiles = []
    for st in (raw.get("stocks") or []):
        if st.get("label") != 1:
            continue
        rows = st.get("rows") or []
        t0_pos = int(st.get("t0Pos", 65))
        mkt = st.get("market") or "KOSPI"
        feats = calc_window_features(rows, t0_pos, idx_map=idx_map, market=mkt)
        if feats:
            success_profiles.append({
                "code": st.get("code"),
                "name": st.get("name"),
                "market": mkt,
                "t0Date": st.get("t0Date"),
                "maxRallyPct": st.get("maxRallyPct"),
                "feats": feats,
            })

    if len(success_profiles) < 5:
        print(f"[ERROR] Not enough success profiles: {len(success_profiles)}")
        return

    center = {}
    scale = {}
    for key, _, _ in FEATURES:
        vals = [p["feats"][key] for p in success_profiles]
        center[key] = median(vals)
        scale[key] = iqr(vals) * 1.1

    candidates = collect_candidates()
    results = []
    dropped_low_liq = 0

    def process_cand(cand):
        nonlocal dropped_low_liq
        rows = fetch_ohlcv(cand["code"])
        if len(rows) < 70:
            return None

        recent20 = rows[-20:]
        avg_val_20d = sum(r["c"] * r["v"] for r in recent20) / len(recent20)
        if avg_val_20d < MIN_CAND_AVG_VAL_20D_KRW:
            dropped_low_liq += 1
            return None

        w_start = max(0, len(rows) - LOOKBACK_52W)
        t0_idx = min(range(w_start, len(rows)), key=lambda i: rows[i]["c"])
        eval_idx = len(rows) - 1
        feats = calc_window_features(rows, eval_idx, idx_map=idx_map, market=cand["market"])
        if not feats:
            return None

        raw_score, details = similarity_score(feats, center, scale)
        days_from_t0 = len(rows) - 1 - t0_idx
        adj_score = round(min(99.9, raw_score * days_age_factor(days_from_t0)), 1)

        best_peer = None
        best_peer_sim = -1.0
        for p in success_profiles:
            p_sim, _ = similarity_score(feats, p["feats"], scale)
            if p_sim > best_peer_sim:
                best_peer_sim = p_sim
                best_peer = p

        t0_close = rows[t0_idx]["c"]
        curr_close = rows[-1]["c"]
        pct_from_t0 = round((curr_close - t0_close) / t0_close * 100.0, 2) if t0_close > 0 else 0.0

        spark_rows = rows[-SPARK_LEN:]
        spark_closes = [round(r["c"], 1) for r in spark_rows]
        t0_pos_spark = t0_idx - (len(rows) - len(spark_rows))

        return {
            "code": cand["code"],
            "name": cand["name"],
            "market": cand["market"],
            "source": cand["source"],
            "watchlistStatus": cand["watchlistStatus"],
            "adoptsMatched": cand["adoptsMatched"],
            "avgVal20dEok": round(avg_val_20d / 1e8, 2),
            "t0Date": cand["t0Date"] or rows[t0_idx]["d"],
            "daysFromT0": days_from_t0,
            "currClose": int(curr_close),
            "pctFromT0": pct_from_t0,
            "similarityScore": adj_score,
            "rawSimilarityScore": raw_score,
            "spark60": spark_closes,
            "t0PosInSpark": t0_pos_spark if 0 <= t0_pos_spark < len(spark_closes) else None,
            "nearestPeer": {
                "code": best_peer["code"],
                "name": best_peer["name"],
                "t0Date": best_peer["t0Date"],
                "maxRallyPct": best_peer["maxRallyPct"],
                "peerSim": best_peer_sim,
            } if best_peer else None,
            "topMatches": details[:3],
            "features": feats,
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        for rec in ex.map(process_cand, candidates):
            if rec is not None:
                results.append(rec)

    results.sort(key=lambda x: -x["similarityScore"])

    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "chartWindowDays": SPARK_LEN,
        "successCount": len(success_profiles),
        "candidateCount": len(results),
        "droppedLowLiq": dropped_low_liq,
        "targetProfile": {
            key: {"label": label, "median": round(center[key], 3), "iqr": round(scale[key], 3)}
            for key, label, _ in FEATURES
        },
        "items": results,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[T0 SIMILARITY] saved {OUT_JSON} | success={len(success_profiles)} | "
        f"matched={len(results)} | dropped_low_liq={dropped_low_liq}"
    )


if __name__ == "__main__":
    main()
