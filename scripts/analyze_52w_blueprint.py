import csv
import gzip
import json
import math
import os
import random
from collections import Counter
from datetime import datetime, timedelta, timezone

RAW_GZ_PATH = "data/raw_52w_daily.json.gz"
OUT_REPORT_JSON = "data/blueprint_52w_report.json"
OUT_FEATURES_CSV = "data/blueprint_52w_features.csv"

KST = timezone(timedelta(hours=9))
PRE_WINDOWS = (5, 10, 20, 40, 60)
POST_WINDOWS = (3, 5, 10, 20, 30)
DELTA_WINDOWS = (5, 10, 20)

MIN_REAL_BUY_KRW = 20_000_000
MIN_REAL_BUY_VOL_RATIO = 0.01

PRICE_CONFIRM_TAGS = ("ret_pct", "rs_pct", "reclaim_ma20", "min_low_break")


def to_num(v, default=None):
    try:
        n = float(v)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return (s[m - 1] + s[m]) / 2.0 if len(s) % 2 == 0 else s[m]


def variance(vals):
    if len(vals) < 2:
        return 0.0
    mu = mean(vals)
    return sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)


def std_safe(vals):
    sd = math.sqrt(variance(vals))
    return sd if sd > 1e-9 else 1.0


def cohen_d(pos_vals, neg_vals):
    if len(pos_vals) < 2 or len(neg_vals) < 2:
        return 0.0
    n1, n2 = len(pos_vals), len(neg_vals)
    v1, v2 = variance(pos_vals), variance(neg_vals)
    pooled = (((n1 - 1) * v1) + ((n2 - 1) * v2)) / max(1, n1 + n2 - 2)
    if pooled <= 1e-12:
        return 0.0
    return (mean(pos_vals) - mean(neg_vals)) / math.sqrt(pooled)


def roc_auc_raw(pos_vals, neg_vals):
    if not pos_vals or not neg_vals:
        return 0.5
    wins = 0.0
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_vals) * len(neg_vals))


def best_threshold_lift(pos_vals, neg_vals, direction):
    all_pairs = [(v, 1) for v in pos_vals] + [(v, 0) for v in neg_vals]
    total = len(all_pairs)
    base_rate = len(pos_vals) / max(1, total)
    uniq = sorted({v for v, _ in all_pairs})
    if len(uniq) > 40:
        step = max(1, len(uniq) // 40)
        cands = uniq[::step]
    else:
        cands = uniq

    best = {"threshold": None, "lift": 1.0, "hitRatePct": round(base_rate * 100.0, 1), "coveragePct": 100.0}
    best_j = -1.0
    min_cnt = max(5, int(total * 0.15))

    for thr in cands:
        matched = [y for v, y in all_pairs if (v >= thr if direction == "higher" else v <= thr)]
        if len(matched) < min_cnt or len(matched) == total:
            continue
        pos_hit = sum(matched)
        neg_hit = len(matched) - pos_hit
        tpr = pos_hit / max(1, len(pos_vals))
        fpr = neg_hit / max(1, len(neg_vals))
        j = tpr - fpr
        if j > best_j:
            best_j = j
            prec = pos_hit / len(matched)
            best = {
                "threshold": round(thr, 3),
                "lift": round(prec / max(1e-6, base_rate), 2),
                "hitRatePct": round(prec * 100.0, 1),
                "coveragePct": round((len(matched) / total) * 100.0, 1),
            }
    return best


def is_real_buy(qty, val, vol):
    if qty is None or val is None or vol is None or qty <= 0 or vol <= 0:
        return False
    return (val >= MIN_REAL_BUY_KRW) or ((qty / vol) >= MIN_REAL_BUY_VOL_RATIO)


def summarize_flow_slice(rows):
    valid = [r for r in rows if r.get("fq") is not None and r.get("iq") is not None and (r.get("tv") or 0) > 0]
    if not valid:
        return None
    n = len(valid)
    f_days = sum(1 for r in valid if is_real_buy(r["fq"], r["fv"], r["v"]))
    i_days = sum(1 for r in valid if is_real_buy(r["iq"], r["iv"], r["v"]))
    dual_pos = sum(1 for r in valid if (r["fv"] + r["iv"]) > 0)
    sum_f = sum(r["fv"] for r in valid)
    sum_i = sum(r["iv"] for r in valid)
    sum_tv = sum(r["tv"] for r in valid)
    return {
        "f_rate": (f_days / n) * 100.0,
        "i_rate": (i_days / n) * 100.0,
        "dual_pos_rate": (dual_pos / n) * 100.0,
        "f_int": (sum_f / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "i_int": (sum_i / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "dual_int": ((sum_f + sum_i) / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "cov": n / max(1, len(rows)),
    }


def lookup_idx_ret(idx_dates, idx_close_map, d_start, d_end):
    def closest_close(target_d):
        if target_d in idx_close_map:
            return idx_close_map[target_d]
        prev = None
        for d in idx_dates:
            if d <= target_d:
                prev = idx_close_map[d]
            else:
                break
        return prev

    c0 = closest_close(d_start)
    c1 = closest_close(d_end)
    if c0 and c1 and c0 > 0:
        return ((c1 - c0) / c0) * 100.0
    return None


def extract_stock_features(stock, idx_pack):
    rows = stock.get("rows") or []
    t0 = stock.get("t0Pos", 65)
    if t0 < 60 or (len(rows) - 1 - t0) < 30:
        return None

    idx_key = stock.get("market") or "KOSPI"
    idx_dates, idx_map = idx_pack.get(idx_key) or idx_pack["KOSPI"]

    feat = {
        "code": stock["code"],
        "name": stock["name"],
        "market": idx_key,
        "label": int(stock["label"]),
        "t0Date": stock["t0Date"],
        "maxRallyPct": stock["maxRallyPct"],
        "currFromT0Pct": stock["currFromT0Pct"],
        "avgValT0Eok": stock["avgValT0Eok"],
        "avgVal20dEok": stock["avgVal20dEok"],
        "daysAfterT0": stock["daysAfterT0"],
    }

    pre60_val = mean([r["tvAdj"] for r in rows[t0 - 60:t0]]) or 1.0
    pre20_val = mean([r["tvAdj"] for r in rows[t0 - 20:t0]]) or 1.0
    t0_row = rows[t0]

    # 1) PRE 구간 (t0 - K .. t0 - 1): 저점 직전 완전 독립 구간
    for k in PRE_WINDOWS:
        sl = rows[t0 - k:t0]
        c0, c1 = sl[0]["c"], sl[-1]["c"]
        ret_p = ((c1 - c0) / c0) * 100.0 if c0 > 0 else 0.0
        idx_ret = lookup_idx_ret(idx_dates, idx_map, sl[0]["d"], sl[-1]["d"])
        feat[f"pre{k}_ret_pct"] = round(ret_p, 3)
        feat[f"pre{k}_rs_pct"] = round(ret_p - idx_ret, 3) if idx_ret is not None else None
        feat[f"pre{k}_avg_range_pct"] = round(mean([(r["h"] - r["l"]) / max(r["c"], 1e-6) * 100.0 for r in sl]), 3)
        if k < 60:
            feat[f"pre{k}_vol_ratio_vs60"] = round(mean([r["tvAdj"] for r in sl]) / pre60_val, 3)

        fl = summarize_flow_slice(sl)
        if fl and fl["cov"] >= 0.65:
            feat[f"pre{k}_f_rate"] = round(fl["f_rate"], 2)
            feat[f"pre{k}_i_rate"] = round(fl["i_rate"], 2)
            feat[f"pre{k}_dual_pos_rate"] = round(fl["dual_pos_rate"], 2)
            feat[f"pre{k}_f_int"] = round(fl["f_int"], 3)
            feat[f"pre{k}_i_int"] = round(fl["i_int"], 3)
            feat[f"pre{k}_dual_int"] = round(fl["dual_int"], 3)
        else:
            for suffix in ("f_rate", "i_rate", "dual_pos_rate", "f_int", "i_int", "dual_int"):
                feat[f"pre{k}_{suffix}"] = None

    # 2) T0 바닥 당일 (투매 클라이맥스 / 아래꼬리 / 당일 받아먹기)
    feat["t0_vol_ratio_vs20"] = round(t0_row["tvAdj"] / pre20_val, 3)
    rng_t0 = t0_row["h"] - t0_row["l"]
    feat["t0_lower_wick_pct"] = round(((min(t0_row["o"], t0_row["c"]) - t0_row["l"]) / rng_t0) * 100.0, 2) if rng_t0 > 0 else 0.0
    if t0_row.get("fv") is not None and t0_row.get("iv") is not None and (t0_row.get("tv") or 0) > 0:
        feat["t0_dual_int"] = round(((t0_row["fv"] + t0_row["iv"]) / t0_row["tv"]) * 100.0, 3)
    else:
        feat["t0_dual_int"] = None

    # 3) POST 구간 (t0 + 1 .. t0 + H)
    t0_close = t0_row["c"]
    t0_low = t0_row["l"]
    for h in POST_WINDOWS:
        sl = rows[t0 + 1:t0 + 1 + h]
        end_idx = t0 + h
        ret_h = ((sl[-1]["c"] - t0_close) / t0_close) * 100.0 if t0_close > 0 else 0.0
        idx_ret = lookup_idx_ret(idx_dates, idx_map, t0_row["d"], sl[-1]["d"])
        min_low = min(r["l"] for r in sl)
        ma20_sl = rows[max(0, end_idx - 19):end_idx + 1]
        ma20 = mean([r["c"] for r in ma20_sl])

        feat[f"post{h}_ret_pct"] = round(ret_h, 3)
        feat[f"post{h}_rs_pct"] = round(ret_h - idx_ret, 3) if idx_ret is not None else None
        feat[f"post{h}_min_low_break_pct"] = round(((min_low - t0_low) / max(t0_low, 1e-6)) * 100.0, 3)
        feat[f"post{h}_vol_ratio_vs_pre20"] = round(mean([r["tvAdj"] for r in sl]) / pre20_val, 3)
        feat[f"post{h}_reclaim_ma20_pct"] = round(((sl[-1]["c"] - ma20) / max(ma20, 1e-6)) * 100.0, 3)

        fl = summarize_flow_slice(sl)
        if fl and fl["cov"] >= 0.65:
            feat[f"post{h}_f_rate"] = round(fl["f_rate"], 2)
            feat[f"post{h}_i_rate"] = round(fl["i_rate"], 2)
            feat[f"post{h}_dual_pos_rate"] = round(fl["dual_pos_rate"], 2)
            feat[f"post{h}_f_int"] = round(fl["f_int"], 3)
            feat[f"post{h}_i_int"] = round(fl["i_int"], 3)
            feat[f"post{h}_dual_int"] = round(fl["dual_int"], 3)
        else:
            for suffix in ("f_rate", "i_rate", "dual_pos_rate", "f_int", "i_int", "dual_int"):
                feat[f"post{h}_{suffix}"] = None

    # 4) 전환 (DELTA = POST_H - PRE_H)
    for h in DELTA_WINDOWS:
        for suf in ("dual_int", "f_int", "i_int", "f_rate", "i_rate"):
            pv = feat.get(f"pre{h}_{suf}")
            qv = feat.get(f"post{h}_{suf}")
            feat[f"delta{h}_{suf}"] = round(qv - pv, 3) if (pv is not None and qv is not None) else None

    return feat


def is_price_confirm_feature(name):
    return any(tag in name for tag in PRICE_CONFIRM_TAGS)


def phase_of_feature(name):
    if name.startswith("pre"):
        return "PRE"
    if name.startswith("t0_"):
        return "T0"
    if name.startswith("post"):
        return "POST"
    if name.startswith("delta"):
        return "DELTA"
    return "META"


def evaluate_feature(feat_rows, fname):
    pos_vals = [to_num(r.get(fname)) for r in feat_rows if r["label"] == 1 and to_num(r.get(fname)) is not None]
    neg_vals = [to_num(r.get(fname)) for r in feat_rows if r["label"] == 0 and to_num(r.get(fname)) is not None]
    if len(pos_vals) < 10 or len(neg_vals) < 10:
        return None

    auc_r = roc_auc_raw(pos_vals, neg_vals)
    direction = "higher" if auc_r >= 0.5 else "lower"
    auc = auc_r if auc_r >= 0.5 else (1.0 - auc_r)
    d_val = cohen_d(pos_vals, neg_vals)
    tl = best_threshold_lift(pos_vals, neg_vals, direction)

    verdict = "ADOPT" if (auc >= 0.65 and abs(d_val) >= 0.35) else ("SUB" if auc >= 0.58 else "REJECT")
    return {
        "feature": fname,
        "phase": phase_of_feature(fname),
        "kind": "price_confirm" if is_price_confirm_feature(fname) else "flow_vol_struct",
        "direction": direction,
        "successMean": round(mean(pos_vals), 3),
        "successMedian": round(median(pos_vals), 3),
        "controlMean": round(mean(neg_vals), 3),
        "controlMedian": round(median(neg_vals), 3),
        "meanDiff": round(mean(pos_vals) - mean(neg_vals), 3),
        "cohenD": round(d_val, 3),
        "auc": round(auc, 3),
        "nPos": len(pos_vals),
        "nNeg": len(neg_vals),
        "threshold": tl["threshold"],
        "lift": tl["lift"],
        "hitRatePct": tl["hitRatePct"],
        "coveragePct": tl["coveragePct"],
        "verdict": verdict,
    }


def make_stratified_folds(feat_rows, k=5, seed=42):
    rng = random.Random(seed)
    pos = [r for r in feat_rows if r["label"] == 1]
    neg = [r for r in feat_rows if r["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds = [[] for _ in range(k)]
    for i, r in enumerate(pos):
        folds[i % k].append(r)
    for i, r in enumerate(neg):
        folds[i % k].append(r)
    return folds


def allowed_by_horizon(fname, max_post_h, include_price):
    if not include_price and is_price_confirm_feature(fname):
        return False
    if fname.startswith("pre") or fname.startswith("t0_"):
        return True
    if max_post_h == 0:
        return False
    if fname.startswith("post"):
        h = int(fname[4:].split("_")[0])
        return h <= max_post_h
    if fname.startswith("delta"):
        h = int(fname[5:].split("_")[0])
        return h <= max_post_h
    return False


def cv_evaluate_horizon(feat_rows, feature_names, max_post_h, include_price=False):
    """5-Fold OOS 교차검증: 순수 학습 폴드에서 상위 5개 지표·방향·평균/표준편차 선택 후 검증 폴드 채점"""
    eligible = [f for f in feature_names if allowed_by_horizon(f, max_post_h, include_price)]
    if not eligible:
        return None
    folds = make_stratified_folds(feat_rows, k=5, seed=42)
    oof_pos, oof_neg = [], []

    for fi in range(5):
        val_set = folds[fi]
        train_set = [r for j, fl in enumerate(folds) if j != fi for r in fl]

        scored = []
        for f in eligible:
            pv = [to_num(r.get(f)) for r in train_set if r["label"] == 1 and to_num(r.get(f)) is not None]
            nv = [to_num(r.get(f)) for r in train_set if r["label"] == 0 and to_num(r.get(f)) is not None]
            if len(pv) < 10 or len(nv) < 10:
                continue
            auc_r = roc_auc_raw(pv, nv)
            dir_sign = 1.0 if auc_r >= 0.5 else -1.0
            auc = auc_r if auc_r >= 0.5 else (1.0 - auc_r)
            all_v = pv + nv
            scored.append((auc, f, dir_sign, mean(all_v), std_safe(all_v)))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_feats = [x for x in scored if x[0] >= 0.55][:5]
        if not top_feats:
            top_feats = scored[:3]
        if not top_feats:
            continue

        for r in val_set:
            parts = []
            for auc, f, dir_sign, mu, sd in top_feats:
                v = to_num(r.get(f))
                if v is None:
                    continue
                z = max(-3.0, min(3.0, (v - mu) / sd)) * dir_sign
                parts.append(z * max(0.01, auc - 0.5))
            sc = mean(parts) if parts else 0.0
            if r["label"] == 1:
                oof_pos.append(sc)
            else:
                oof_neg.append(sc)

    return round(roc_auc_raw(oof_pos, oof_neg), 3) if (oof_pos and oof_neg) else 0.5


def main():
    if not os.path.exists(RAW_GZ_PATH):
        print(f"[ERROR] {RAW_GZ_PATH} not found. Run collect_52w_history.py first.")
        return

    with gzip.open(RAW_GZ_PATH, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    idx_pack = {}
    for k in ("KOSPI", "KOSDAQ"):
        ser = (raw.get("indexSeries") or {}).get(k) or []
        dates = [x["d"] for x in ser]
        cmap = {x["d"]: x["c"] for x in ser}
        idx_pack[k] = (dates, cmap)

    feat_rows = []
    for st in (raw.get("stocks") or []):
        fr = extract_stock_features(st, idx_pack)
        if fr is not None:
            feat_rows.append(fr)

    n_pos = sum(1 for r in feat_rows if r["label"] == 1)
    n_neg = sum(1 for r in feat_rows if r["label"] == 0)
    if n_pos < 10 or n_neg < 10:
        print(f"[ERROR] Too few usable samples (success={n_pos}, control={n_neg}).")
        return

    meta_cols = {
        "code", "name", "market", "label", "t0Date",
        "maxRallyPct", "currFromT0Pct", "avgValT0Eok", "avgVal20dEok", "daysAfterT0",
    }
    feature_names = [k for k in feat_rows[0].keys() if k not in meta_cols]

    # CSV 저장 (Excel 호환 UTF-8-SIG)
    os.makedirs(os.path.dirname(OUT_FEATURES_CSV), exist_ok=True)
    fieldnames = list(feat_rows[0].keys())
    with open(OUT_FEATURES_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(feat_rows)

    # 전체 지표 평가
    results = []
    for fn in feature_names:
        ev = evaluate_feature(feat_rows, fn)
        if ev is not None:
            results.append(ev)

    flow_results = sorted(
        [r for r in results if r["kind"] == "flow_vol_struct"],
        key=lambda x: (x["auc"], abs(x["cohenD"])),
        reverse=True,
    )
    price_results = sorted(
        [r for r in results if r["kind"] == "price_confirm"],
        key=lambda x: (x["auc"], abs(x["cohenD"])),
        reverse=True,
    )

    # 사전 기간(K)별 순수 수급/변동성 변별력 비교
    pre_window_scores = []
    for k in PRE_WINDOWS:
        sub = sorted([r for r in flow_results if r["feature"].startswith(f"pre{k}_")], key=lambda x: x["auc"], reverse=True)
        if sub:
            pre_window_scores.append({
                "windowDays": k,
                "bestFeature": sub[0]["feature"],
                "bestAuc": sub[0]["auc"],
                "top3AvgAuc": round(mean([x["auc"] for x in sub[:3]]), 3),
            })
    pre_window_scores.sort(key=lambda x: (x["top3AvgAuc"], x["bestAuc"]), reverse=True)

    # 사후 확인 시점(H)별 5-Fold OOS 교차검증
    horizon_cv = []
    for h in (0, 3, 5, 10, 20, 30):
        auc_flow_only = cv_evaluate_horizon(feat_rows, feature_names, max_post_h=h, include_price=False)
        auc_with_price = cv_evaluate_horizon(feat_rows, feature_names, max_post_h=h, include_price=True)
        horizon_cv.append({
            "horizon": f"T0+{h}d" if h > 0 else "PRE+T0",
            "postDays": h,
            "cvAucFlowVolOnly": auc_flow_only,
            "cvAucFlowAndPrice": auc_with_price,
        })

    # 편향 감사 (유동성 자체 AUC, T0 월별 분포)
    liq_audit = evaluate_feature(feat_rows, "avgValT0Eok")
    days_audit = evaluate_feature(feat_rows, "daysAfterT0")
    s_months = dict(sorted(Counter(r["t0Date"][:7] for r in feat_rows if r["label"] == 1).items()))
    c_months = dict(sorted(Counter(r["t0Date"][:7] for r in feat_rows if r["label"] == 0).items()))

    best_pre_k = pre_window_scores[0]["windowDays"] if pre_window_scores else 20
    best_post_row = max(horizon_cv, key=lambda x: x["cvAucFlowVolOnly"] or 0.0)

    report = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "sourceRawUpdatedAt": raw.get("updatedAt"),
        "samples": {"success": n_pos, "control": n_neg, "total": len(feat_rows)},
        "recommendedStep2Config": {
            "optimalPreWindowK": best_pre_k,
            "optimalPostWatchH": best_post_row["postDays"],
            "reason": f"PRE K={best_pre_k}d top3_avg_auc={pre_window_scores[0]['top3AvgAuc'] if pre_window_scores else '-'} | POST+{best_post_row['postDays']}d flow_cv_auc={best_post_row['cvAucFlowVolOnly']}",
        },
        "confoundingAudit": {
            "t0LiquidityAuc": liq_audit["auc"] if liq_audit else None,
            "t0LiquidityMedians": {
                "successEok": liq_audit["successMedian"] if liq_audit else None,
                "controlEok": liq_audit["controlMedian"] if liq_audit else None,
            },
            "daysAfterT0Auc": days_audit["auc"] if days_audit else None,
            "successT0Months": s_months,
            "controlT0Months": c_months,
        },
        "preWindowComparison": pre_window_scores,
        "horizonCvComparison": horizon_cv,
        "topFlowVolSignals": flow_results[:15],
        "topPriceConfirmSignals": price_results[:10],
        "allMetricsCount": len(results),
    }

    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # GitHub Actions 로그 요약 출력
    print("=" * 72)
    print(f"[BLUEPRINT 52W] success={n_pos}, control={n_neg} | saved: {OUT_REPORT_JSON}, {OUT_FEATURES_CSV}")
    print(f"[AUDIT] T0 liquidity AUC={report['confoundingAudit']['t0LiquidityAuc']} "
          f"(med S={report['confoundingAudit']['t0LiquidityMedians']['successEok']}억 vs "
          f"C={report['confoundingAudit']['t0LiquidityMedians']['controlEok']}억) | "
          f"T0 timing AUC={report['confoundingAudit']['daysAfterT0Auc']}")
    print("[PRE WINDOW RANKING (Pure Flow/Vol)]")
    for p in pre_window_scores:
        print(f"  K={p['windowDays']:2d}d | top3AvgAUC={p['top3AvgAuc']:.3f} | best={p['bestFeature']} ({p['bestAuc']:.3f})")
    print("[5-FOLD OOS CV BY HORIZON]")
    for h in horizon_cv:
        print(f"  {h['horizon']:6s} | Flow/Vol CV-AUC={h['cvAucFlowVolOnly']:.3f} | Flow+Price CV-AUC={h['cvAucFlowAndPrice']:.3f}")
    print("[TOP 10 PURE FLOW/VOL/DELTA SIGNALS]")
    for r in flow_results[:10]:
        sym = ">=" if r["direction"] == "higher" else "<="
        print(f"  [{r['verdict']:6s}] {r['feature']:24s} | AUC={r['auc']:.3f} d={r['cohenD']:+.2f} | "
              f"S={r['successMedian']:6.2f} C={r['controlMedian']:6.2f} | {sym} {r['threshold']} (Lift {r['lift']}x)")
    print("[TOP 5 PRICE CONFIRM SIGNALS]")
    for r in price_results[:5]:
        sym = ">=" if r["direction"] == "higher" else "<="
        print(f"  [{r['verdict']:6s}] {r['feature']:24s} | AUC={r['auc']:.3f} d={r['cohenD']:+.2f} | "
              f"S={r['successMedian']:6.2f} C={r['controlMedian']:6.2f} | {sym} {r['threshold']} (Lift {r['lift']}x)")
    print(f"[RECOMMENDED STEP 2] preWindowK={best_pre_k}d | postWatchH={best_post_row['postDays']}d")
    print("=" * 72)


if __name__ == "__main__":
    main()
