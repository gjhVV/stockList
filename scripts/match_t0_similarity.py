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
FCHART_COUNT = 320
LOOKBACK_52W = 240
SPARK_LEN = 60
MAX_DAYS_FROM_T0 = 45
MIN_CAND_AVG_VAL_20D_KRW = 200_000_000
FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')

FEATURES = [
    ("pre60_avg_range_pct", "60일 변동폭", 1.0),
    ("pre20_avg_range_pct", "20일 변동폭", 1.1),
    ("pre20_vol_ratio_vs60", "거래량 20/60", 1.25),
    ("pre10_vol_ratio_vs60", "거래량 10/60", 1.15),
    ("pre10_ret_pct", "10일 등락", 0.9),
    ("pre20_ret_pct", "20일 등락", 0.8),
    ("pre60_rs_pct", "60일 상대강도", 1.2),
]


def normalize_market(mkt):
    s = str(mkt or "KOSPI").strip().upper()
    if s in ("코스피", "KOSPI", "KS", "STK"):
        return "KOSPI"
    if s in ("코스닥", "KOSDAQ", "KQ", "KSQ"):
        return "KOSDAQ"
    return s or "KOSPI"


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


def fetch_ohlcv(symbol, count=FCHART_COUNT):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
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


def build_index_map(index_series):
    out = {"KOSPI": {}, "KOSDAQ": {}}
    for mkt, rows in (index_series or {}).items():
        nm = normalize_market(mkt)
        m = out.setdefault(nm, {})
        for r in (rows or []):
            d = r.get("d")
            c = r.get("c")
            if d and c:
                m[d] = float(c)

    # 평일에도 최신 지수 상대강도(RS)가 밀리지 않도록 fchart 지수를 병합
    for mkt in ("KOSPI", "KOSDAQ"):
        live_rows = fetch_ohlcv(mkt, count=360)
        if live_rows:
            m = out.setdefault(mkt, {})
            for r in live_rows:
                m[r["d"]] = float(r["c"])
    return out


def calc_rs_pct(rows, end_idx, idx_map, market):
    m = idx_map.get(normalize_market(market)) or {}
    if not m or end_idx < 60:
        return 0.0
    d_now = rows[end_idx]["d"]
    d_prev = rows[end_idx - 60]["d"]
    c_now = rows[end_idx]["c"]
    c_prev = rows[end_idx - 60]["c"]
    if c_prev <= 0:
        return 0.0
    stock_ret = (c_now - c_prev) / c_prev * 100.0

    idx_now = m.get(d_now)
    idx_prev = m.get(d_prev)
    if not idx_now or not idx_prev:
        dates = sorted(m.keys())
        prev_dates = [d for d in dates if d <= d_now]
        if len(prev_dates) > 60:
            idx_now = m[prev_dates[-1]]
            idx_prev = m[prev_dates[-61]]
    if not idx_now or not idx_prev or idx_prev <= 0:
        return round(stock_ret, 2)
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

    return {
        "pre60_avg_range_pct": round(avg_range_pct(s60), 3),
        "pre20_avg_range_pct": round(avg_range_pct(s20), 3),
        "pre20_vol_ratio_vs60": round(v20 / v60, 3),
        "pre10_vol_ratio_vs60": round(v10 / v60, 3),
        "pre10_ret_pct": round((c_end - c_10) / c_10 * 100.0, 2),
        "pre20_ret_pct": round((c_end - c_20) / c_20 * 100.0, 2),
        "pre60_rs_pct": calc_rs_pct(rows, end_idx, idx_map or {}, market),
    }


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
                    "market": normalize_market(r.get("market")),
                    "source": "watchlist",
                    "watchlistStatus": str(r.get("status") or ("SIGNAL" if key == "signals" else "WATCHING")).upper(),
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
                    "market": normalize_market(r.get("market")),
                    "source": "low52_sig",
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
        item_sim = math.exp(-1.15 * d) * 100.0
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


def calc_rebound_metrics(rows, t0_idx):
    curr_close = rows[-1]["c"]
    ma20 = mean_safe([r["c"] for r in rows[-20:]])
    ma20_reclaim_pct = round((curr_close - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0

    pre_seg = rows[max(0, t0_idx - 19):t0_idx + 1]
    post_seg = rows[t0_idx + 1:] if t0_idx + 1 < len(rows) else rows[-1:]
    pre_vol = max(1.0, mean_safe([r["v"] for r in pre_seg]))
    post_vol = mean_safe([r["v"] for r in post_seg])
    vol_rebound_ratio = round(post_vol / pre_vol, 2)

    score = 50.0
    if ma20_reclaim_pct >= 0:
        score += min(25.0, ma20_reclaim_pct * 2.5)
    else:
        score += max(-20.0, ma20_reclaim_pct * 1.5)

    if vol_rebound_ratio >= 1.2:
        score += min(25.0, (vol_rebound_ratio - 1.0) * 18.0)
    else:
        score += max(-15.0, (vol_rebound_ratio - 1.0) * 15.0)

    return round(max(0.0, min(100.0, score)), 1), vol_rebound_ratio, ma20_reclaim_pct


def days_age_factor(days_from_t0):
    if 2 <= days_from_t0 <= 30:
        return 1.03
    if days_from_t0 <= 45:
        return 0.96
    return 0.80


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
        mkt = normalize_market(st.get("market"))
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
        scale[key] = iqr(vals) * 1.05

    candidates = collect_candidates()
    results = []
    dropped_low_liq = 0
    dropped_stale_t0 = 0
    dropped_short_hist = 0

    def process_cand(cand):
        nonlocal dropped_low_liq, dropped_stale_t0, dropped_short_hist
        rows = fetch_ohlcv(cand["code"], count=FCHART_COUNT)
        if len(rows) < 70:
            dropped_short_hist += 1
            return None

        recent20 = rows[-20:]
        avg_val_20d = sum(r["c"] * r["v"] for r in recent20) / len(recent20)
        if avg_val_20d < MIN_CAND_AVG_VAL_20D_KRW:
            dropped_low_liq += 1
            return None

        # 진짜 52주(240거래일) 내 종가 최저점을 T0로 탐색
        w_start = max(0, len(rows) - LOOKBACK_52W)
        t0_idx = min(range(w_start, len(rows)), key=lambda i: rows[i]["c"])
        days_from_t0 = len(rows) - 1 - t0_idx
        if days_from_t0 > MAX_DAYS_FROM_T0:
            dropped_stale_t0 += 1
            return None
        if t0_idx < 60:
            dropped_short_hist += 1
            return None

        # 성공군(t0_pos)과 동일하게 후보도 T0 시점 피처로 비교
        feats = calc_window_features(rows, t0_idx, idx_map=idx_map, market=cand["market"])
        if not feats:
            return None

        raw_score, details = similarity_score(feats, center, scale)
        sim_score = round(min(99.9, raw_score * days_age_factor(days_from_t0)), 1)

        # T0 이후 구간은 별도 2차 반전 점수로 평가
        rebound_score, vol_rebound_ratio, ma20_reclaim_pct = calc_rebound_metrics(rows, t0_idx)
        status_bonus = 6.0 if cand["watchlistStatus"] == "SIGNAL" else (2.5 if cand["watchlistStatus"].startswith("WATCH") else 0.0)
        action_score = round(sim_score * 0.55 + rebound_score * 0.45 + status_bonus, 1)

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
            "t0Date": rows[t0_idx]["d"],
            "t0Close": int(t0_close),
            "daysFromT0": days_from_t0,
            "currClose": int(curr_close),
            "pctFromT0": pct_from_t0,
            "actionScore": action_score,
            "similarityScore": sim_score,
            "rawSimilarityScore": raw_score,
            "reboundScore": rebound_score,
            "volReboundRatio": vol_rebound_ratio,
            "ma20ReclaimPct": ma20_reclaim_pct,
            "spark60": spark_closes,
            "t0PosInSpark": t0_pos_spark if 0 <= t0_pos_spark < len(spark_closes) else None,
            "nearestPeer": {
                "code": best_peer["code"],
                "name": best_peer["name"],
                "t0Date": best_peer["t0Date"],
                "maxRallyPct": best_peer["maxRallyPct"],
                "peerSim": best_peer_sim,
            } if best_peer else None,
            "topMatches": details[:2],
            "features": feats,
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        for rec in ex.map(process_cand, candidates):
            if rec is not None:
                results.append(rec)

    results.sort(key=lambda x: (-x["actionScore"], -x["similarityScore"]))

    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "chartWindowDays": SPARK_LEN,
        "lookback52wDays": LOOKBACK_52W,
        "maxDaysFromT0": MAX_DAYS_FROM_T0,
        "featureEvalPoint": "T0_AT_BOTTOM",
        "successCount": len(success_profiles),
        "candidateCount": len(results),
        "droppedLowLiq": dropped_low_liq,
        "droppedStaleT0": dropped_stale_t0,
        "droppedShortHist": dropped_short_hist,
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
        f"matched={len(results)} | dropped_liq={dropped_low_liq} | "
        f"dropped_stale={dropped_stale_t0} | dropped_short={dropped_short_hist}"
    )


if __name__ == "__main__":
    main()
