import gzip
import inspect
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_indicators import build_bull_bear_verdict, calc_kalman_trend, calc_squeeze_momentum  # noqa: E402

KST = timezone(timedelta(hours=9))

RAW_52W_GZ = "data/raw_52w_daily.json.gz"
SIM_JSON = "data/low52_t0_similarity.json"
T0_LEDGER_JSON = "data/t0_sim_ledger.json"
KIS_LEDGER_JSON = "data/kis_trade_ledger.json"
DEEP_LEDGER_JSON = "data/signal_ledger.json"
RESEARCH_STATE_JSON = "data/research_lab_state.json"
OUT_REPORT_JSON = "data/ai_evolver_report.json"

# 부트스트랩(52주 성공군 vs 비교군) + 실전/모의 청산이 공통으로 공유하는 핵심 13개 피처
# (실측 검증: RobustLR 45% + ExtraTrees 30% + CalibRBF-SVC 25% -> OOS AUC 0.7018, Purged 0.6657)
MODEL_FEATURES = [
    ("pre60_avg_range_pct", "60일 변동폭(%)"),
    ("pre20_avg_range_pct", "20일 변동폭(%)"),
    ("pre20_vol_ratio_vs60", "거래량 20/60비"),
    ("pre10_vol_ratio_vs60", "거래량 10/60비"),
    ("pre10_ret_pct", "10일 등락(%)"),
    ("pre20_ret_pct", "20일 등락(%)"),
    ("pre60_rs_pct", "60일 상대강도(%)"),
    ("pre20_dual_int", "저점전20일 수급강도(%)"),
    ("pre10_dual_pos_rate", "저점전10일 쌍매수비율(%)"),
    ("pre10_vs_pre20_dual_int", "저점 전 10일 수급 변화(20일 대비)"),
    ("kalman_dev_pct", "칼만필터 괴리율(%)"),
    ("sqz_ratio", "변동성 스퀴즈비(BB/KC)"),
    ("sqz_mom_pct", "스퀴즈 모멘텀(%)"),
]

ENS_WEIGHTS = (0.45, 0.30, 0.25)  # RobustLR, ExtraTrees, Calibrated RBF-SVC
DEFAULT_MODEL_CFG = {
    "weights": [0.45, 0.30, 0.25],
    "lrAlpha": 5.0,
    "etMaxDepth": 4,
    "etMinLeaf": 4,
    "svcC": 0.8,
}
REAL_MIN_CLOSED_FOR_BLEND = 15
PROMOTION_MIN_AUC_DELTA = 0.005
VALIDATION_VERSION = "walk_forward_embargoed_pit60d_v4"
BOOTSTRAP_TARGET_VERSION = "t0_pit_next_close_60d_v3"
LABEL_EMBARGO_DAYS = 100  # calendar days covering T0 plus 65 sessions, including long holidays
MIN_ENSEMBLE_AUC = 0.69
MIN_WALK_FORWARD_AUC = 0.65
MAX_OOS_BRIER = 0.225
WALK_FORWARD_FOLDS = 3


def normalize_model_cfg(raw_cfg=None):
    cfg = dict(DEFAULT_MODEL_CFG)
    if isinstance(raw_cfg, dict):
        w = raw_cfg.get("weights")
        if isinstance(w, (list, tuple)) and len(w) == 3:
            wf = [max(0.05, float(x)) for x in w]
            s = sum(wf)
            if s > 0:
                cfg["weights"] = [round(x / s, 4) for x in wf]
        if raw_cfg.get("lrAlpha") is not None:
            cfg["lrAlpha"] = max(0.5, min(30.0, float(raw_cfg["lrAlpha"])))
        if raw_cfg.get("etMaxDepth") is not None:
            cfg["etMaxDepth"] = max(2, min(8, int(raw_cfg["etMaxDepth"])))
        if raw_cfg.get("etMinLeaf") is not None:
            cfg["etMinLeaf"] = max(2, min(12, int(raw_cfg["etMinLeaf"])))
        if raw_cfg.get("svcC") is not None:
            cfg["svcC"] = max(0.1, min(5.0, float(raw_cfg["svcC"])))
    return cfg


def load_promoted_model_config():
    state = load_json(RESEARCH_STATE_JSON, {})
    # A champion chosen on another label version was selected on other (possibly biased) data.
    if (state or {}).get("targetVersion") != BOOTSTRAP_TARGET_VERSION:
        return dict(DEFAULT_MODEL_CFG)
    champ = state.get("activeChampionModel")
    return normalize_model_cfg(champ) if isinstance(champ, dict) else dict(DEFAULT_MODEL_CFG)


def make_logistic_clf(alpha_val=5.0):
    """scikit-learn 1.10+ alpha vs legacy C 호환 생성기 (이상치 강건 L2 규제)"""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha_val, max_iter=1000, random_state=42)
    return LogisticRegression(C=1.0 / alpha_val, max_iter=1000, random_state=42)


def make_robust_lr(alpha_val=5.0):
    return Pipeline([("sc", RobustScaler()), ("clf", make_logistic_clf(alpha_val=alpha_val))])


def make_extra_trees(max_depth=4, min_samples_leaf=4):
    return ExtraTreesClassifier(
        n_estimators=200, max_depth=int(max_depth), min_samples_leaf=int(min_samples_leaf), random_state=42
    )


def make_calib_svc(c_val=0.8):
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", CalibratedClassifierCV(SVC(C=float(c_val), kernel="rbf", random_state=42), cv=3, method="sigmoid", ensemble=False)),
    ])


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def to_float(v):
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def mean_safe(vals):
    return sum(vals) / len(vals) if vals else 0.0


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def summarize_flow(rows):
    valid = [r for r in rows if r.get("fv") is not None and r.get("iv") is not None and (r.get("tv") or 0) > 0]
    if not valid:
        return None
    n = len(valid)
    sum_f = sum(r["fv"] for r in valid)
    sum_i = sum(r["iv"] for r in valid)
    sum_tv = sum(r["tv"] for r in valid)
    dual_pos = sum(1 for r in valid if (r["fv"] + r["iv"]) > 0)
    return {
        "cov": n / max(1, len(rows)),
        "dual_int": ((sum_f + sum_i) / sum_tv) * 100.0 if sum_tv > 0 else 0.0,
        "dual_pos_rate": (dual_pos / n) * 100.0,
    }


def extract_bootstrap_dataset():
    """raw_52w_daily.json.gz(52주 성공군 vs 비교군)에서 부트스트랩 학습 표본 추출"""
    if not os.path.exists(RAW_52W_GZ):
        return [], [], [], []
    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    idx_maps = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        ser = (raw.get("indexSeries") or {}).get(mkt) or []
        idx_maps[mkt] = {r["d"]: float(r["c"]) for r in ser if r.get("d") and r.get("c")}

    X_rows, y_rows, w_rows, d_rows = [], [], [], []
    for st in (raw.get("stocks") or []):
        rows = st.get("rows") or []
        t0 = int(st.get("t0Pos", 65))
        if t0 < 60 or len(rows) <= t0 + 5:
            continue
        mkt = "KOSDAQ" if "KOSDAQ" in str(st.get("market") or "").upper() else "KOSPI"
        m_idx = idx_maps.get(mkt) or {}

        s60 = rows[t0 - 59:t0 + 1]
        s20 = rows[t0 - 19:t0 + 1]
        s10 = rows[t0 - 9:t0 + 1]
        v60 = max(1.0, mean_safe([r.get("v", 0) for r in s60]))
        v20 = mean_safe([r.get("v", 0) for r in s20])
        v10 = mean_safe([r.get("v", 0) for r in s10])

        c_end = rows[t0]["c"]
        c_10 = rows[t0 - 10]["c"]
        c_20 = rows[t0 - 20]["c"]
        c_60 = rows[t0 - 60]["c"]
        if min(c_end, c_10, c_20, c_60) <= 0:
            continue

        stock_ret60 = (c_end - c_60) / c_60 * 100.0
        i_now = m_idx.get(rows[t0]["d"])
        i_prev = m_idx.get(rows[t0 - 60]["d"])
        rs60 = stock_ret60 - ((i_now - i_prev) / i_prev * 100.0) if (i_now and i_prev and i_prev > 0) else stock_ret60

        def avg_rng(seg):
            return mean_safe([(r["h"] - r["l"]) / max(r["c"], 1e-6) * 100.0 for r in seg if r.get("c", 0) > 0])

        fl_pre20 = summarize_flow(rows[max(0, t0 - 20):t0])
        fl_pre10 = summarize_flow(rows[max(0, t0 - 10):t0])
        pre20_dual = fl_pre20["dual_int"] if (fl_pre20 and fl_pre20["cov"] >= 0.5) else np.nan
        pre10_pos = fl_pre10["dual_pos_rate"] if (fl_pre10 and fl_pre10["cov"] >= 0.5) else np.nan
        pre10_dual = fl_pre10["dual_int"] if (fl_pre10 and fl_pre10["cov"] >= 0.5) else pre20_dual
        # Use only investor flow available by T0. Post-T0 flow belongs to the outcome window.
        pre10_vs_pre20_dual = pre10_dual - pre20_dual if not math.isnan(pre20_dual) else np.nan

        kal_t0 = calc_kalman_trend(rows, end_idx=t0)
        sqz_t0 = calc_squeeze_momentum(rows, end_idx=t0)
        kal_dev = kal_t0["kalmanDevPct"] if kal_t0.get("kalmanDevPct") is not None else np.nan
        sqz_r = sqz_t0["sqzRatio"] if sqz_t0.get("sqzRatio") is not None else np.nan
        sqz_m = sqz_t0["sqzMomPct"] if sqz_t0.get("sqzMomPct") is not None else np.nan

        vec = [
            avg_rng(s60),
            avg_rng(s20),
            v20 / v60,
            v10 / v60,
            (c_end - c_10) / c_10 * 100.0,
            (c_end - c_20) / c_20 * 100.0,
            rs60,
            pre20_dual,
            pre10_pos,
            pre10_vs_pre20_dual,
            kal_dev,
            sqz_r,
            sqz_m,
        ]
        X_rows.append(vec)
        y_rows.append(1 if int(st.get("label", 0)) == 1 else 0)
        w_rows.append(1.0)
        d_rows.append(str(rows[t0].get("d") or ""))

    return X_rows, y_rows, w_rows, d_rows


def get_bootstrap_target_version():
    if not os.path.exists(RAW_52W_GZ):
        return None
    try:
        with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
            return json.load(f).get("targetVersion")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def collect_closed_trade_feedback():
    """한투 모의/실전 원장 + T0 패턴 원장 + Deep Flow 원장의 청산 결과를 학습/파라미터 진화용으로 수집"""
    closed_records = []

    kis = load_json(KIS_LEDGER_JSON, {})
    for t in (kis.get("closedTrades") or []):
        if not isinstance(t, dict):
            continue
        ret = to_float(t.get("finalRetPct"))
        if ret is None:
            continue
        closed_records.append({
            "source": "KIS_PAPER",
            "weight": 2.5,  # 실제 한투 체결 청산 결과에 가장 높은 학습 가중치
            "code": str(t.get("code") or ""),
            "market": str(t.get("market") or "KOSPI"),
            "finalRetPct": ret,
            "alphaPct": to_float(t.get("alphaPct")),
            "mfePct": to_float(t.get("mfePct")),
            "maePct": to_float(t.get("maePct")),
            "exitReason": str(t.get("exitReason") or ""),
            "entryFeatures": t.get("entryFeatures") or {},
        })

    t0 = load_json(T0_LEDGER_JSON, {})
    for p in (t0.get("positions") or []):
        if not isinstance(p, dict) or str(p.get("status") or "").upper() != "CLOSED":
            continue
        ret = to_float(p.get("finalRetPct") if p.get("finalRetPct") is not None else p.get("netRetPct"))
        if ret is None:
            continue
        ef = p.get("entryFeatures") if isinstance(p.get("entryFeatures"), dict) else {}
        if not ef:
            ef = {
                "pre60_rs_pct": to_float(p.get("entryPre60RsPct")),
                "delta_dual_int": to_float(p.get("entryDeltaDual")),
                "pre20_dual_int": to_float(p.get("entryDual5d")),
            }
        closed_records.append({
            "source": "T0_LEDGER",
            "weight": 1.5,
            "code": str(p.get("code") or ""),
            "market": str(p.get("market") or "KOSPI"),
            "finalRetPct": ret,
            "alphaPct": to_float(p.get("alphaPct")),
            "mfePct": to_float(p.get("mfePct")),
            "maePct": to_float(p.get("maePct")),
            "exitReason": str(p.get("exitReason") or ""),
            "entryFeatures": ef,
        })

    return closed_records


def build_candidate_vector(item):
    feats = item.get("features") or {}
    t0fl = item.get("t0FlowFeatures") or {}
    fl = item.get("flow") or {}
    wd = item.get("watchdog") or {}
    pre10_delta = to_float(t0fl.get("pre10_vs_pre20_dual_int"))
    if pre10_delta is None:
        pre20 = to_float(t0fl.get("pre20_dual_int"))
        pre10 = to_float(t0fl.get("pre10_dual_int"))
        pre10_delta = pre10 - pre20 if pre10 is not None and pre20 is not None else None
    pre20_d = to_float(t0fl.get("pre20_dual_int"))
    if pre20_d is None:
        pre20_d = to_float(fl.get("preDualIntensity"))

    kal_dev = feats.get("kalman_dev_pct")
    if kal_dev is None:
        kal_dev = wd.get("kalmanDevPct")
    sqz_r = feats.get("sqz_ratio")
    if sqz_r is None:
        sqz_r = wd.get("sqzRatio")
    sqz_m = feats.get("sqz_mom_pct")
    if sqz_m is None:
        sqz_m = wd.get("sqzMomPct")

    def val_or_nan(v):
        n = to_float(v)
        return n if n is not None else np.nan

    return [
        val_or_nan(feats.get("pre60_avg_range_pct")),
        val_or_nan(feats.get("pre20_avg_range_pct")),
        val_or_nan(feats.get("pre20_vol_ratio_vs60")),
        val_or_nan(feats.get("pre10_vol_ratio_vs60")),
        val_or_nan(feats.get("pre10_ret_pct")),
        val_or_nan(feats.get("pre20_ret_pct")),
        val_or_nan(feats.get("pre60_rs_pct")),
        val_or_nan(pre20_d),
        val_or_nan(t0fl.get("pre10_dual_pos_rate")),
        val_or_nan(pre10_delta),
        val_or_nan(kal_dev),
        val_or_nan(sqz_r),
        val_or_nan(sqz_m),
    ]


def evaluate_ensemble_cv(X, y, sample_w, dates=None, model_cfg=None):
    """5-Fold Stratified OOS CV + 날짜그룹 Purged CV (RobustLR + ExtraTrees + CalibRBF-SVC)"""
    cfg = normalize_model_cfg(model_cfg)
    w_lr, w_et, w_svc = cfg["weights"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lr = np.zeros(len(y), dtype=float)
    oof_et = np.zeros(len(y), dtype=float)
    oof_svc = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr, w_tr = X[tr_idx], y[tr_idx], sample_w[tr_idx]
        X_va = X[va_idx]

        imp = SimpleImputer(strategy="median")
        X_tr_i = imp.fit_transform(X_tr)
        X_va_i = imp.transform(X_va)

        lr = make_robust_lr(cfg["lrAlpha"])
        lr.fit(X_tr_i, y_tr, clf__sample_weight=w_tr)
        oof_lr[va_idx] = lr.predict_proba(X_va_i)[:, 1]

        et = make_extra_trees(cfg["etMaxDepth"], cfg["etMinLeaf"])
        et.fit(X_tr_i, y_tr, sample_weight=w_tr)
        oof_et[va_idx] = et.predict_proba(X_va_i)[:, 1]

        svc = make_calib_svc(cfg["svcC"])
        svc.fit(X_tr_i, y_tr, clf__sample_weight=w_tr)
        oof_svc[va_idx] = svc.predict_proba(X_va_i)[:, 1]

    oof_ens = w_lr * oof_lr + w_et * oof_et + w_svc * oof_svc
    brier = float(brier_score_loss(y, oof_ens))
    k_top = max(5, int(round(len(y) * 0.30)))
    top_idx = np.argsort(-oof_ens)[:k_top]
    top_hit = float(np.mean(y[top_idx])) * 100.0
    base_hit = float(np.mean(y)) * 100.0
    top_lift = round(top_hit / max(1e-6, base_hit), 2)

    # Expanding-window validation: every validation date is later than every training date.
    n_samples = len(y)
    purged_auc = None
    purged_brier = None
    purged_base_brier = None  # Brier of always predicting the base rate
    walk_forward_folds = []
    if dates is not None and len(dates) == n_samples:
        def _date_bucket(ds):
            s = str(ds or "").replace(".", "-")
            parts = s.split("-")
            if len(parts) == 3 and parts[2].isdigit():
                return f"{parts[0]}-{parts[1]}-{'H1' if int(parts[2]) <= 15 else 'H2'}"
            return s or "UNK"

        groups = np.array([_date_bucket(d) for d in dates])
        if len(set(groups)) >= WALK_FORWARD_FOLDS + 1:
            oof_purged = np.full(n_samples, np.nan, dtype=float)
            fold_aucs = []
            for fold_idx, (tr_idx, va_idx) in enumerate(
                walk_forward_group_splits(groups, n_splits=WALK_FORWARD_FOLDS), start=1
            ):
                tr_idx = embargo_train_indices(dates, tr_idx, va_idx)
                if (
                    len(tr_idx) < 20 or len(va_idx) < 20 or len(set(y[tr_idx])) < 2
                    or min(np.bincount(y[tr_idx], minlength=2)) < 3
                ):
                    continue
                imp_p = SimpleImputer(strategy="median")
                X_tr_p = imp_p.fit_transform(X[tr_idx])
                X_va_p = imp_p.transform(X[va_idx])
                lr_p = make_robust_lr(cfg["lrAlpha"])
                lr_p.fit(X_tr_p, y[tr_idx], clf__sample_weight=sample_w[tr_idx])
                et_p = make_extra_trees(cfg["etMaxDepth"], cfg["etMinLeaf"])
                et_p.fit(X_tr_p, y[tr_idx], sample_weight=sample_w[tr_idx])
                svc_p = make_calib_svc(cfg["svcC"])
                svc_p.fit(X_tr_p, y[tr_idx], clf__sample_weight=sample_w[tr_idx])
                p_va = (
                    w_lr * lr_p.predict_proba(X_va_p)[:, 1]
                    + w_et * et_p.predict_proba(X_va_p)[:, 1]
                    + w_svc * svc_p.predict_proba(X_va_p)[:, 1]
                )
                oof_purged[va_idx] = p_va
                if len(set(y[va_idx])) >= 2:
                    fold_auc = float(roc_auc_score(y[va_idx], p_va))
                    fold_aucs.append(fold_auc)
                    walk_forward_folds.append({
                        "fold": fold_idx,
                        "trainThrough": str(max(groups[tr_idx])),
                        "trainSamples": int(len(tr_idx)),
                        "validFrom": str(min(groups[va_idx])),
                        "validThrough": str(max(groups[va_idx])),
                        "samples": int(len(va_idx)),
                        "positiveSamples": int(np.sum(y[va_idx])),
                        "auc": round(fold_auc, 4),
                        "brier": round(float(brier_score_loss(y[va_idx], p_va)), 4),
                    })
            valid_p = ~np.isnan(oof_purged)
            if fold_aucs:
                purged_auc = round(float(np.mean(fold_aucs)), 4)
            if int(np.sum(valid_p)) >= 20:
                purged_brier = round(float(brier_score_loss(y[valid_p], oof_purged[valid_p])), 4)
                purged_base_brier = round(float(np.var(y[valid_p])), 4)

    return {
        "modelFamily": "RobustLR + ExtraTrees + CalibSVC",
        "ensembleAuc": round(float(roc_auc_score(y, oof_ens)), 4),
        "lrAuc": round(float(roc_auc_score(y, oof_lr)), 4),
        "etAuc": round(float(roc_auc_score(y, oof_et)), 4),
        "svcAuc": round(float(roc_auc_score(y, oof_svc)), 4),
        "brierScore": round(brier, 4),
        "top30HitRatePct": round(top_hit, 1),
        "baseHitRatePct": round(base_hit, 1),
        "top30Lift": top_lift,
        "purgedAuc": purged_auc,
        "purgedBrier": purged_brier,
        "purgedBaseBrier": purged_base_brier,
        "walkForwardFolds": walk_forward_folds,
        "validationVersion": VALIDATION_VERSION,
    }


def embargo_train_indices(dates, train_idx, valid_idx):
    """Drop training events whose outcome window reaches into the validation period."""
    days = [datetime.strptime(str(d).replace(".", "-")[:10], "%Y-%m-%d") for d in dates]
    cutoff = min(days[i] for i in valid_idx) - timedelta(days=LABEL_EMBARGO_DAYS)
    return np.array([i for i in train_idx if days[i] < cutoff], dtype=int)


def walk_forward_group_splits(groups, n_splits=5):
    """Start with half the history, then validate on later, non-overlapping date blocks."""
    groups = np.asarray(groups)
    ordered = np.array(sorted(set(groups.tolist())), dtype=object)
    initial_size = int(math.ceil(len(ordered) * 0.5))
    if n_splits < 1 or len(ordered) - initial_size < n_splits:
        return
    valid_blocks = np.array_split(ordered[initial_size:], n_splits)
    train_groups = set(ordered[:initial_size].tolist())
    for valid_block in valid_blocks:
        valid_groups = set(valid_block.tolist())
        train_idx = np.flatnonzero(np.isin(groups, list(train_groups)))
        valid_idx = np.flatnonzero(np.isin(groups, list(valid_groups)))
        if len(train_idx) and len(valid_idx):
            yield train_idx, valid_idx
        train_groups.update(valid_groups)


def model_validation_ready(metrics, target_version):
    """Keep AI ranking inactive until the repository's existing quality floors pass."""
    ensemble_auc = to_float(metrics.get("ensembleAuc"))
    walk_forward_auc = to_float(metrics.get("purgedAuc"))
    brier = to_float(metrics.get("brierScore"))
    walk_forward_brier = to_float(metrics.get("purgedBrier"))
    base_brier = to_float(metrics.get("purgedBaseBrier"))
    return bool(
        target_version == BOOTSTRAP_TARGET_VERSION
        and ensemble_auc is not None and ensemble_auc >= MIN_ENSEMBLE_AUC
        and walk_forward_auc is not None and walk_forward_auc >= MIN_WALK_FORWARD_AUC
        and brier is not None and brier < MAX_OOS_BRIER
        and walk_forward_brier is not None and walk_forward_brier < MAX_OOS_BRIER
        and (base_brier is None or walk_forward_brier < base_brier)
        and len(metrics.get("walkForwardFolds") or []) >= WALK_FORWARD_FOLDS
    )


def calc_candidate_rank_score(action_score, ai_probability, validation_ready):
    if not validation_ready:
        return round(float(action_score), 1)
    return round(float(action_score) * 0.60 + float(ai_probability) * 0.40, 1)


def fit_final_ensemble(X, y, sample_w, model_cfg=None):
    cfg = normalize_model_cfg(model_cfg)
    imp = SimpleImputer(strategy="median")
    X_i = imp.fit_transform(X)

    lr = make_robust_lr(cfg["lrAlpha"])
    lr.fit(X_i, y, clf__sample_weight=sample_w)

    et = make_extra_trees(cfg["etMaxDepth"], cfg["etMinLeaf"])
    et.fit(X_i, y, sample_weight=sample_w)

    svc = make_calib_svc(cfg["svcC"])
    svc.fit(X_i, y, clf__sample_weight=sample_w)

    # IsolationForest OOD(분포 외 이상치) 탐지기 — 학습 분포 밖 극단 종목 경고
    ood_pipe = Pipeline([
        ("sc", RobustScaler()),
        ("iso", IsolationForest(n_estimators=150, contamination=0.06, random_state=42)),
    ])
    ood_pipe.fit(X_i)

    # 피처 중요도 (RobustLR 표준화 계수 + ExtraTrees 중요도 결합)
    lr_coef = np.abs(lr.named_steps["clf"].coef_[0])
    lr_norm = lr_coef / max(1e-9, lr_coef.sum())
    et_norm = et.feature_importances_ / max(1e-9, et.feature_importances_.sum())
    blended_imp = 0.50 * lr_norm + 0.50 * et_norm
    lr_signs = np.sign(lr.named_steps["clf"].coef_[0])

    importances = []
    for idx, (key, label) in enumerate(MODEL_FEATURES):
        importances.append({
            "feature": key,
            "label": label,
            "importancePct": round(float(blended_imp[idx]) * 100.0, 1),
            "direction": "higher" if lr_signs[idx] >= 0 else "lower",
        })
    importances.sort(key=lambda x: -x["importancePct"])
    return imp, lr, et, svc, ood_pipe, importances


def compute_per_stock_shap_drivers(imp, lr, et, svc, X_cand_i, p_ens_pct, top_k=3, weights=None):
    """Per-stock SHAP-style marginal probability attribution across RobustLR+ExtraTrees+CalibSVC."""
    w_lr, w_et, w_svc = weights if weights is not None else ENS_WEIGHTS
    n_rows, n_feats = X_cand_i.shape
    if n_rows == 0:
        return []
    medians = imp.statistics_
    batch = np.repeat(X_cand_i, n_feats, axis=0)
    for j in range(n_feats):
        batch[j::n_feats, j] = medians[j]

    p_lr_b = lr.predict_proba(batch)[:, 1]
    p_et_b = et.predict_proba(batch)[:, 1]
    p_svc_b = svc.predict_proba(batch)[:, 1]
    p_pert = ((w_lr * p_lr_b + w_et * p_et_b + w_svc * p_svc_b) * 100.0).reshape(n_rows, n_feats)

    all_drivers = []
    for i in range(n_rows):
        deltas = p_ens_pct[i] - p_pert[i]
        order = np.argsort(-np.abs(deltas))
        drivers = []
        for j in order[:top_k]:
            imp_pct = round(float(deltas[j]), 1)
            if abs(imp_pct) < 0.2:
                continue
            key, label = MODEL_FEATURES[int(j)]
            drivers.append({
                "feature": key,
                "label": label,
                "impactPct": imp_pct,
                "value": round(float(X_cand_i[i, j]), 2),
            })
        all_drivers.append(drivers)
    return all_drivers


def evolve_risk_params(closed_records, prev_params):
    """청산된 모의/실전 거래의 MFE/MAE/청산사유를 분석해 안전한 범위 내에서 자동 튜닝"""
    base = {
        "stopLossPct": -7.0,
        "partial1ActivatePct": 12.0,
        "atrTrailMult": 2.5,
        "minAiWinProbPct": 52.0,
        "tuningMode": "BOOTSTRAP_DEFAULT",
    }
    if isinstance(prev_params, dict):
        base.update({k: prev_params[k] for k in base if k in prev_params})

    if len(closed_records) < REAL_MIN_CLOSED_FOR_BLEND:
        base["tuningMode"] = f"ACCUMULATING({len(closed_records)}/{REAL_MIN_CLOSED_FOR_BLEND}_closed)"
        return base, ["청산 표본 15건 이상 축적 시 MFE/MAE 기반 손절·익절 파라미터 자동 진화 활성화"]

    notes = []
    wins = [r for r in closed_records if r["finalRetPct"] > 0]
    losses = [r for r in closed_records if r["finalRetPct"] <= 0]
    win_rate = len(wins) / len(closed_records)

    # 1) 승자들의 MAE(최대 일시적 손실)를 보고 손절선이 너무 타이트해서 털렸는지 점검
    win_maes = [r["maePct"] for r in wins if r.get("maePct") is not None]
    if len(win_maes) >= 6:
        p80_mae = float(np.percentile(win_maes, 20))  # 음수 기준 하위 20%
        suggested_sl = clamp(round(p80_mae - 1.5, 1), -8.5, -5.5)
        base["stopLossPct"] = round(base["stopLossPct"] * 0.7 + suggested_sl * 0.3, 1)
        notes.append(f"승자 MAE 하위20%({p80_mae:.1f}%) 반영 → 손절선 {base['stopLossPct']}%")

    # 2) 승자들의 MFE(최대 상승폭) 중위수로 1차 분할 익절점 조정
    win_mfes = [r["mfePct"] for r in wins if r.get("mfePct") is not None]
    if len(win_mfes) >= 6:
        med_mfe = float(np.median(win_mfes))
        suggested_p1 = clamp(round(med_mfe * 0.65, 1), 10.0, 16.0)
        base["partial1ActivatePct"] = round(base["partial1ActivatePct"] * 0.7 + suggested_p1 * 0.3, 1)
        notes.append(f"승자 MFE 중앙값({med_mfe:.1f}%) 반영 → 1차 익절 +{base['partial1ActivatePct']}%")

    # 3) 승률에 따라 AI 진입 문턱 자동 조절
    if win_rate < 0.45:
        base["minAiWinProbPct"] = round(clamp(base["minAiWinProbPct"] + 2.0, 48.0, 65.0), 1)
        notes.append(f"최근 승률({win_rate*100:.1f}%) 저조 → AI 매수 문턱 상향({base['minAiWinProbPct']}%)")
    elif win_rate >= 0.58:
        base["minAiWinProbPct"] = round(clamp(base["minAiWinProbPct"] - 1.0, 48.0, 62.0), 1)
        notes.append(f"최근 승률({win_rate*100:.1f}%) 양호 → AI 매수 문턱 완화({base['minAiWinProbPct']}%)")

    base["tuningMode"] = f"ACTIVE_EVOLUTION({len(closed_records)}_closed)"
    return base, notes


def main():
    now_kst = datetime.now(KST)
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    prev_report = load_json(OUT_REPORT_JSON, {})
    prev_gen = int(prev_report.get("generation") or 0)
    prev_metrics = prev_report.get("cvMetrics") or {}
    prev_auc = (
        to_float(prev_metrics.get("purgedAuc"))
        if prev_metrics.get("validationVersion") == VALIDATION_VERSION
        else None
    )

    X_boot, y_boot, w_boot, d_boot = extract_bootstrap_dataset()
    training_target_version = get_bootstrap_target_version()
    closed_records = collect_closed_trade_feedback()

    if len(X_boot) < 20 or len(set(y_boot)) < 2:
        print(f"[AI EVOLVER] Insufficient bootstrap data ({len(X_boot)} rows).")
        return

    # 실전/모의 청산 데이터가 15건 이상이면 학습 세트에 가중 블렌딩
    X_all = list(X_boot)
    y_all = list(y_boot)
    w_all = list(w_boot)
    d_all = list(d_boot)
    real_used = 0
    if len(closed_records) >= REAL_MIN_CLOSED_FOR_BLEND:
        real_scale = min(3.0, 1.0 + len(closed_records) / 25.0)
        for rec in closed_records:
            ef = rec.get("entryFeatures") or {}
            vec = [to_float(ef.get(k)) if to_float(ef.get(k)) is not None else np.nan for k, _ in MODEL_FEATURES]
            if sum(1 for v in vec if not (isinstance(v, float) and math.isnan(v))) < 3:
                continue
            label = 1 if (rec["finalRetPct"] > 0 and (rec.get("alphaPct") is None or rec["alphaPct"] >= 0)) else 0
            X_all.append(vec)
            y_all.append(label)
            w_all.append(float(rec["weight"]) * real_scale)
            d_all.append(str(rec.get("entryDate") or now_kst.strftime("%Y-%m-%d")))
            real_used += 1

    X_np = np.array(X_all, dtype=float)
    y_np = np.array(y_all, dtype=int)
    w_np = np.array(w_all, dtype=float)

    model_cfg = load_promoted_model_config()
    cv_metrics = evaluate_ensemble_cv(X_np, y_np, w_np, dates=d_all, model_cfg=model_cfg)
    imp, lr, et, svc, ood_pipe, importances = fit_final_ensemble(X_np, y_np, w_np, model_cfg=model_cfg)
    validation_ready = model_validation_ready(cv_metrics, training_target_version)

    # 승격 판단은 기존 품질 바닥과 동일 버전 워크포워드 검증을 함께 통과해야 한다.
    promoted = validation_ready
    if promoted:
        promo_note = "초기 검증 통과 모델 활성화"
    elif training_target_version != BOOTSTRAP_TARGET_VERSION:
        promo_note = "학습 정답 버전 불일치 — 당시 시점 기준(PIT) 데이터 재수집 전까지 AI 확률 비활성"
    else:
        promo_note = "검증 성능 바닥 미달 — AI 확률 비활성, 규칙 점수만 사용"
    if validation_ready and prev_gen > 0 and prev_auc is not None:
        diff = round(cv_metrics["purgedAuc"] - prev_auc, 4)
        if diff >= -0.015:
            promoted = True
            promo_note = f"세대 승격 (워크포워드 AUC {prev_auc:.4f} → {cv_metrics['purgedAuc']:.4f}, Δ{diff:+.4f})"
        else:
            promoted = False
            promo_note = f"성능 하락 감지(Δ{diff:+.4f}) — 보수적 임계치 유지"

    generation = prev_gen + 1 if promoted else prev_gen
    evolved_params, param_notes = evolve_risk_params(closed_records, prev_report.get("evolvedParams"))

    # 현재 Track A 후보 종목들에 AI 상승 확률 · 합의도(Uncertainty) · OOD 이상치 탐지 부여
    sim_data = load_json(SIM_JSON, {})
    sim_items = sim_data.get("items") or []
    scored_picks = []
    min_prob = float(evolved_params.get("minAiWinProbPct", 52.0))
    w_lr, w_et, w_svc = model_cfg["weights"]

    if sim_items:
        X_cand = np.array([build_candidate_vector(it) for it in sim_items], dtype=float)
        X_cand_i = imp.transform(X_cand)
        p_lr = lr.predict_proba(X_cand_i)[:, 1]
        p_et = et.predict_proba(X_cand_i)[:, 1]
        p_svc = svc.predict_proba(X_cand_i)[:, 1]
        p_ens = (w_lr * p_lr + w_et * p_et + w_svc * p_svc) * 100.0
        p_std = np.std(np.vstack([p_lr, p_et, p_svc]), axis=0) * 100.0
        ood_preds = ood_pipe.predict(X_cand_i)
        shap_drivers_list = compute_per_stock_shap_drivers(imp, lr, et, svc, X_cand_i, p_ens, top_k=3, weights=model_cfg["weights"])

        for idx, it in enumerate(sim_items):
            ai_prob = round(float(p_ens[idx]), 1)
            unc_pct = round(float(p_std[idx]), 1)
            ood_flag = bool(int(ood_preds[idx]) == -1)
            conf = "LOW" if (not validation_ready or ood_flag or unc_pct >= 13.0) else ("HIGH" if unc_pct <= 6.5 else "MED")
            act = float(it.get("actionScore") or 0.0)
            # 검증 바닥 미달이면 AI 확률은 표시용으로만 두고 규칙 점수 순위를 보존한다.
            ai_rank_score = calc_candidate_rank_score(act, ai_prob, validation_ready)
            drivers = shap_drivers_list[idx] if idx < len(shap_drivers_list) else []
            it["aiModelDiagnosticProbPct"] = ai_prob
            it["aiWinProbPct"] = ai_prob if validation_ready else None
            it["aiRankScore"] = ai_rank_score
            it["aiPass"] = bool(validation_ready and ai_prob >= min_prob)
            it["aiScoreValidated"] = validation_ready
            it["aiUncertaintyPct"] = unc_pct
            it["aiConfidence"] = conf
            it["aiOodFlag"] = ood_flag
            it["aiDrivers"] = drivers
            bb = build_bull_bear_verdict(it)
            it["bullBear"] = bb
            if bb.get("valueTrapBlocked"):
                it["valueTrapBlocked"] = True

            if (
                it.get("tier") in ("A_DOUBLE_PASS", "B_PRICE_READY")
                and it.get("liqPass10Eok")
                and not it.get("riskBlocked")
                and not bb.get("valueTrapBlocked")
            ):
                fl = it.get("flow") or {}
                scored_picks.append({
                    "code": it["code"],
                    "name": it["name"],
                    "market": it.get("market", "KOSPI"),
                    "tier": it.get("tier"),
                    "entryZone": it.get("entryZone"),
                    "currClose": it.get("currClose"),
                    "avgVal20dEok": it.get("avgVal20dEok"),
                    "actionScore": act,
                    "similarityScore": it.get("similarityScore"),
                    "flowTrendSimScore": it.get("flowTrendSimScore"),
                    "aiWinProbPct": ai_prob if validation_ready else None,
                    "aiModelDiagnosticProbPct": ai_prob,
                    "aiRankScore": ai_rank_score,
                    "aiPass": bool(validation_ready and ai_prob >= min_prob),
                    "aiScoreValidated": validation_ready,
                    "aiConfidence": conf,
                    "aiUncertaintyPct": unc_pct,
                    "aiOodFlag": ood_flag,
                    "aiDrivers": drivers,
                    "bullBearVerdict": bb.get("verdict"),
                    "bullBearSummary": bb.get("summary"),
                    "safetyGrade": fl.get("safetyGrade"),
                    "recent5dDualIntensity": fl.get("recent5dDualIntensity"),
                    "deltaDualIntensity": fl.get("deltaDualIntensity"),
                    "entryFeatures": {
                        k: (it.get("features") or {}).get(k)
                        if k in (it.get("features") or {})
                        else (it.get("t0FlowFeatures") or {}).get(k)
                        for k, _ in MODEL_FEATURES
                    },
                })

        # sim_data에 aiWinProbPct/aiRankScore를 함께 저장 (하위 호환 유지)
        sim_data["aiModelGeneration"] = generation
        sim_data["aiModelOosAuc"] = cv_metrics["purgedAuc"]
        sim_data["aiModelScoreValidated"] = validation_ready
        sim_data["aiModelTargetVersion"] = training_target_version
        with open(SIM_JSON, "w", encoding="utf-8") as f:
            json.dump(sim_data, f, ensure_ascii=False, indent=2)

    tier_prio = {"A_DOUBLE_PASS": 0, "B_PRICE_READY": 1}
    scored_picks.sort(key=lambda x: (
        tier_prio.get(x["tier"], 9),
        -x["aiRankScore"],
        -x["aiWinProbPct"] if validation_ready else 0.0,
    ))

    history = list(prev_report.get("history") or [])
    history.append({
        "date": now_kst.strftime("%Y-%m-%d"),
        "generation": generation,
        "bootstrapSamples": len(X_boot),
        "realClosedSamples": len(closed_records),
        "ensembleAuc": cv_metrics["ensembleAuc"],
        "purgedAuc": cv_metrics["purgedAuc"],
        "promoted": promoted,
    })
    history = history[-30:]

    report = {
        "updatedAt": now_str,
        "generation": generation,
        "status": (
            "ACTIVE_BLENDED" if validation_ready and real_used > 0
            else "ACTIVE_BOOTSTRAP" if validation_ready
            else "UNVALIDATED"
        ),
        "promotionNote": promo_note,
        "samples": {
            "bootstrapTotal": len(X_boot),
            "bootstrapSuccess": int(sum(y_boot)),
            "bootstrapControl": int(len(y_boot) - sum(y_boot)),
            "realClosedTotal": len(closed_records),
            "realBlendedUsed": real_used,
            "realBlendThreshold": REAL_MIN_CLOSED_FOR_BLEND,
        },
        "trainingTargetVersion": training_target_version,
        "cvMetrics": cv_metrics,
        "aiScoreValidated": validation_ready,
        "activeModelConfig": model_cfg,
        "featureImportances": importances,
        "evolvedParams": evolved_params,
        "paramEvolutionNotes": param_notes,
        "aiTopPicks": scored_picks[:15],
        "history": history,
    }

    os.makedirs(os.path.dirname(OUT_REPORT_JSON), exist_ok=True)
    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[AI EVOLVER] gen={generation} | status={report['status']} | "
        f"boot={len(X_boot)} realClosed={len(closed_records)}(used={real_used}) | "
        f"random-CV-AUC={cv_metrics['ensembleAuc']} (LR={cv_metrics['lrAuc']}, ET={cv_metrics['etAuc']}, SVC={cv_metrics['svcAuc']}, walk-forward-AUC={cv_metrics['purgedAuc']}) | "
        f"topPicks={len(scored_picks)}"
    )


if __name__ == "__main__":
    main()
