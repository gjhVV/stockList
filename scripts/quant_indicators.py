"""
Shared advanced time-series quant indicators inspired by Watchdog v4.63:
- Wavelet Regime Ratio (trend vs choppy/noise regime detection)
- Squeeze Momentum (Bollinger vs Keltner compression & breakout momentum)
- Adaptive Kalman Filter (zero-lag equilibrium price & slope)
- Dynamic ATR Box (box2_upper / box2_lower adaptive volatility support/resistance)
- Statistical Z-Score (20-day price overheat & volume explosion detection)

Pure Python + NumPy, zero lookahead when evaluated at end_idx.
"""

import math
import numpy as np


def _mean_safe(vals):
    return sum(vals) / len(vals) if vals else 0.0


def calc_wavelet_regime(closes, window=32):
    """Haar 2-level detail vs approximation energy ratio on log returns.
    < 1.0: long trend component dominates (TREND)
    1.0 ~ 1.35: transitional (MIXED)
    > 1.35: short-term noise dominates (CHOPPY)
    """
    arr = [float(x) for x in closes[-window:] if x is not None and float(x) > 0]
    if len(arr) < 16:
        return {"waveletRatio": None, "waveletRegime": "UNKNOWN"}

    n = 32 if len(arr) >= 32 else 16
    c = np.array(arr[-n:], dtype=float)
    lr = np.diff(np.log(c))
    if len(lr) % 2 == 1:
        lr = lr[1:]

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    a1 = (lr[0::2] + lr[1::2]) * inv_sqrt2
    d1 = (lr[0::2] - lr[1::2]) * inv_sqrt2

    if len(a1) >= 4 and len(a1) % 2 == 0:
        a2 = (a1[0::2] + a1[1::2]) * inv_sqrt2
        d2 = (a1[0::2] - a1[1::2]) * inv_sqrt2
        short_e = float(np.mean(d1 ** 2) + 0.5 * np.mean(d2 ** 2))
        long_e = float(np.mean(a2 ** 2))
    else:
        short_e = float(np.mean(d1 ** 2))
        long_e = float(np.mean(a1 ** 2))

    if long_e <= 1e-12:
        return {"waveletRatio": None, "waveletRegime": "UNKNOWN"}

    ratio = round(math.sqrt(short_e / long_e), 3)
    if ratio < 1.0:
        regime = "TREND"
    elif ratio <= 1.35:
        regime = "MIXED"
    else:
        regime = "CHOPPY"
    return {"waveletRatio": ratio, "waveletRegime": regime}


def _sqz_at(rows, end_idx, period=20, bb_mult=2.0, kc_mult=1.5):
    if end_idx < period:
        return None, None
    seg = rows[end_idx - period + 1:end_idx + 1]
    c = np.array([float(r["c"]) for r in seg], dtype=float)
    h = np.array([float(r["h"]) for r in seg], dtype=float)
    l = np.array([float(r["l"]) for r in seg], dtype=float)
    pc = np.array([float(rows[end_idx - period + i]["c"]) for i in range(period)], dtype=float)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = float(np.mean(tr))
    sd = float(np.std(c))
    if atr <= 1e-9 or c[-1] <= 0:
        return None, None

    sqz_ratio = (bb_mult * sd) / max(1e-9, kc_mult * atr)
    donch_mid = (float(np.max(h)) + float(np.min(l))) / 2.0
    sma = float(np.mean(c))
    val = (c - (donch_mid + sma) / 2.0) / c[-1] * 100.0
    x = np.arange(period, dtype=float)
    slope, intercept = np.polyfit(x, val, 1)
    sqzmi_pct = float(slope * (period - 1) + intercept)
    return sqz_ratio, sqzmi_pct


def calc_squeeze_momentum(rows, end_idx=None, period=20, bb_mult=2.0, kc_mult=1.5):
    """TTM Squeeze (BB inside KC) + Linear-Regression Squeeze Momentum."""
    if not rows:
        return {
            "sqzRatio": None,
            "sqzOn": False,
            "sqzRelease": False,
            "sqzMomPct": None,
            "sqzMomRising": False,
            "sqzState": "UNKNOWN",
        }
    idx = (len(rows) - 1) if end_idx is None else min(end_idx, len(rows) - 1)
    if idx < period + 2:
        return {
            "sqzRatio": None,
            "sqzOn": False,
            "sqzRelease": False,
            "sqzMomPct": None,
            "sqzMomRising": False,
            "sqzState": "UNKNOWN",
        }

    cur_r, cur_m = _sqz_at(rows, idx, period=period, bb_mult=bb_mult, kc_mult=kc_mult)
    prev_r, prev_m = _sqz_at(rows, idx - 1, period=period, bb_mult=bb_mult, kc_mult=kc_mult)
    if cur_r is None or cur_m is None:
        return {
            "sqzRatio": None,
            "sqzOn": False,
            "sqzRelease": False,
            "sqzMomPct": None,
            "sqzMomRising": False,
            "sqzState": "UNKNOWN",
        }

    sqz_on = cur_r < 1.0
    had_recent_sqz = False
    for back in range(1, min(6, idx - period + 1)):
        br, _ = _sqz_at(rows, idx - back, period=period, bb_mult=bb_mult, kc_mult=kc_mult)
        if br is not None and br < 1.0:
            had_recent_sqz = True
            break

    sqz_release = (not sqz_on) and had_recent_sqz
    mom_rising = (prev_m is not None) and (cur_m > prev_m)

    if sqz_release and cur_m > 0 and mom_rising:
        state = "RELEASE_UP"
    elif sqz_on:
        state = "COILING"
    elif cur_m > 0 and mom_rising:
        state = "EXPAND_UP"
    elif cur_m > 0 and not mom_rising:
        state = "FADE"
    else:
        state = "NEUTRAL"

    return {
        "sqzRatio": round(cur_r, 3),
        "sqzOn": sqz_on,
        "sqzRelease": sqz_release,
        "sqzMomPct": round(cur_m, 3),
        "sqzMomRising": mom_rising,
        "sqzState": state,
    }


def calc_kalman_trend(rows, end_idx=None, p=1.0, q=0.0005, r_mult=0.15):
    """Adaptive 1D Kalman Filter equilibrium price, deviation %, and 5-bar slope."""
    if not rows:
        return {
            "kalmanPrice": None,
            "kalmanDevPct": None,
            "kalmanSlope5Pct": None,
            "kalmanAbove": False,
        }
    idx = (len(rows) - 1) if end_idx is None else min(end_idx, len(rows) - 1)
    start = max(0, idx - 39)
    closes = [float(r["c"]) for r in rows[start:idx + 1] if r.get("c", 0) > 0]
    if len(closes) < 15:
        return {
            "kalmanPrice": None,
            "kalmanDevPct": None,
            "kalmanSlope5Pct": None,
            "kalmanAbove": False,
        }

    x_est = closes[0]
    p_est = float(p)
    diffs = np.diff(closes)
    r_base = max(1e-6, float(np.std(diffs) ** 2) * float(r_mult))
    series = [x_est]
    for z in closes[1:]:
        p_pred = p_est + float(q) * (z ** 2)
        k = p_pred / (p_pred + r_base)
        x_est = x_est + k * (z - x_est)
        p_est = (1.0 - k) * p_pred
        series.append(x_est)

    cur_c = closes[-1]
    k_now = series[-1]
    k_prev5 = series[-6] if len(series) >= 6 else series[0]
    dev_pct = (cur_c - k_now) / max(1e-9, k_now) * 100.0
    slope5 = (k_now - k_prev5) / max(1e-9, k_prev5) * 100.0
    return {
        "kalmanPrice": round(k_now, 1),
        "kalmanDevPct": round(dev_pct, 3),
        "kalmanSlope5Pct": round(slope5, 3),
        "kalmanAbove": bool(cur_c >= k_now),
    }


def calc_dynamic_box2(rows, end_idx=None, atr_period=14, box_period=20, mult=0.6):
    """Watchdog box2: ATR-adaptive dynamic lookback box.
    Higher volatility -> shorter lookback (tighter stop / faster breakout).
    Lower volatility -> longer lookback (avoids noise shakeouts).
    """
    if not rows:
        return {
            "box2Period": None,
            "box2Upper": None,
            "box2Lower": None,
            "box2PosPct": None,
            "box2BreakoutUp": False,
            "box2BreakDown": False,
        }
    idx = (len(rows) - 1) if end_idx is None else min(end_idx, len(rows) - 1)
    if idx < box_period + atr_period + 1:
        return {
            "box2Period": None,
            "box2Upper": None,
            "box2Lower": None,
            "box2PosPct": None,
            "box2BreakoutUp": False,
            "box2BreakDown": False,
        }

    sub = rows[:idx + 1]
    trs = []
    for i in range(1, len(sub)):
        h, l, pc = float(sub[i]["h"]), float(sub[i]["l"]), float(sub[i - 1]["c"])
        trs.append(max(h - l, abs(h - pc), abs(l - pc)) / max(1e-9, pc))
    atrs = [_mean_safe(trs[i - atr_period:i]) for i in range(atr_period, len(trs) + 1)]
    if len(atrs) < box_period:
        return {
            "box2Period": None,
            "box2Upper": None,
            "box2Lower": None,
            "box2PosPct": None,
            "box2BreakoutUp": False,
            "box2BreakDown": False,
        }

    seg_atr = atrs[-box_period:]
    a_min, a_max, a_cur = min(seg_atr), max(seg_atr), seg_atr[-1]
    norm = (a_cur - a_min) / max(1e-9, a_max - a_min) if a_max > a_min else 0.5
    dyn_p = max(5, min(box_period, int(round((1.0 - norm * mult) * box_period))))

    # Current window (inclusive) for position %
    win = sub[-dyn_p:]
    hi = max(float(r["h"]) for r in win)
    lo = min(float(r["l"]) for r in win)
    cur_c = float(sub[-1]["c"])
    pos_pct = ((cur_c - lo) / (hi - lo) * 100.0) if hi > lo else 50.0

    # Prior window (excluding today) for clean breakout / breakdown checks
    prev_win = sub[-(dyn_p + 1):-1] if len(sub) > dyn_p else win
    prev_hi = max(float(r["h"]) for r in prev_win)
    prev_lo = min(float(r["l"]) for r in prev_win)

    return {
        "box2Period": dyn_p,
        "box2Upper": round(prev_hi, 1),
        "box2Lower": round(prev_lo, 1),
        "box2PosPct": round(pos_pct, 1),
        "box2BreakoutUp": bool(cur_c >= prev_hi),
        "box2BreakDown": bool(cur_c < prev_lo),
    }


def calc_zscore(values, period=20):
    if not values or len(values) < period:
        return None
    seg = np.array([float(v) for v in values[-period:]], dtype=float)
    sd = float(np.std(seg))
    if sd <= 1e-9:
        return 0.0
    return round(float((seg[-1] - float(np.mean(seg))) / sd), 3)


def compute_watchdog_indicators(rows, end_idx=None):
    """Compute all Watchdog-inspired indicators at end_idx (inclusive, zero leakage)."""
    if not rows:
        return {}
    idx = (len(rows) - 1) if end_idx is None else min(end_idx, len(rows) - 1)
    sub = rows[:idx + 1]
    closes = [float(r["c"]) for r in sub if r.get("c", 0) > 0]
    vols = [float(r.get("v", 0)) for r in sub]

    wav = calc_wavelet_regime(closes, window=32)
    sqz = calc_squeeze_momentum(sub, end_idx=len(sub) - 1)
    kal = calc_kalman_trend(sub, end_idx=len(sub) - 1)
    b2 = calc_dynamic_box2(sub, end_idx=len(sub) - 1)
    pz20 = calc_zscore(closes, period=20)
    vz20 = calc_zscore(vols, period=20)

    return {
        **wav,
        **sqz,
        **kal,
        **b2,
        "priceZ20": pz20,
        "volZ20": vz20,
    }


def fit_hmm_market_regime(closes, n_states=3):
    """3-State Gaussian HMM/Markov market regime detector (inspired by hmmlearn).
    Uses [5d_log_ret, 10d_realized_vol] observations, fits 3 diagonal Gaussian regimes,
    estimates empirical Markov transition matrix, and runs forward filtering to obtain
    calibrated posterior state probabilities: BULL_TREND, SIDEWAYS_BASE, CRASH_STRESS.
    """
    arr = [float(x) for x in (closes or []) if x is not None and float(x) > 0]
    if len(arr) < 35:
        return {
            "hmmState": "SIDEWAYS_BASE",
            "bullProbPct": 33.3,
            "baseProbPct": 33.4,
            "crashProbPct": 33.3,
            "ret5dPct": 0.0,
            "vol10dPct": 0.0,
            "source": "insufficient",
        }

    c = np.array(arr, dtype=float)
    lr = np.diff(np.log(c))
    obs = []
    for i in range(10, len(lr)):
        r5 = float(np.sum(lr[i - 4:i + 1])) * 100.0
        v10 = float(np.std(lr[i - 9:i + 1])) * math.sqrt(252.0) * 100.0
        obs.append([r5, v10])
    X = np.array(obs, dtype=float)
    last_r5 = round(float(X[-1, 0]), 2)
    last_v10 = round(float(X[-1, 1]), 2)

    if len(X) < 20:
        return {
            "hmmState": "SIDEWAYS_BASE",
            "bullProbPct": 33.3,
            "baseProbPct": 33.4,
            "crashProbPct": 33.3,
            "ret5dPct": last_r5,
            "vol10dPct": last_v10,
            "source": "insufficient",
        }

    try:
        from sklearn.mixture import GaussianMixture

        mu_x = np.mean(X, axis=0)
        sd_x = np.maximum(np.std(X, axis=0), 1e-6)
        Xz = (X - mu_x) / sd_x

        k = min(n_states, max(2, len(Xz) // 10))
        gmm = GaussianMixture(
            n_components=k, covariance_type="diag", reg_covar=1e-3,
            n_init=3, random_state=42,
        )
        gmm.fit(Xz)
        gamma = gmm.predict_proba(Xz)

        # Estimate smoothed Markov transition matrix A (Dirichlet prior +0.2)
        trans = np.full((k, k), 0.2, dtype=float)
        for t in range(len(gamma) - 1):
            trans += np.outer(gamma[t], gamma[t + 1])
        trans /= np.sum(trans, axis=1, keepdims=True)

        # Forward filter using emission likelihoods and Markov transitions
        log_emit = gmm._estimate_log_prob(Xz)
        emit = np.exp(log_emit - np.max(log_emit, axis=1, keepdims=True))
        alpha = np.full(k, 1.0 / k, dtype=float)
        for t in range(len(Xz)):
            alpha = (alpha @ trans) * emit[t]
            s = float(np.sum(alpha))
            alpha = (alpha / s) if s > 1e-15 else np.full(k, 1.0 / k)

        # Rank latent states by return-primary risk score: mean(ret5) - 0.15 * mean(vol10)
        # Ensures both high-vol spikes and steady grinding selloffs rank as CRASH_STRESS
        means_orig = gmm.means_ * sd_x + mu_x
        scores = [float(means_orig[i, 0]) - 0.15 * float(means_orig[i, 1]) for i in range(k)]
        order = np.argsort(scores)  # lowest = CRASH_STRESS, highest = BULL_TREND

        crash_idx = int(order[0])
        bull_idx = int(order[-1])
        crash_p = float(alpha[crash_idx]) * 100.0
        bull_p = float(alpha[bull_idx]) * 100.0
        base_p = max(0.0, 100.0 - crash_p - bull_p)

        # Guard against false CRASH labeling when recent 5d return is clearly positive and vol is calm
        if last_r5 > 1.0 and last_v10 < 18.0 and crash_p > 50.0:
            bull_p = max(bull_p, crash_p * 0.6)
            crash_p *= 0.25
            base_p = max(0.0, 100.0 - crash_p - bull_p)
        # Guard against missing severe 5-day index drawdowns (<= -4.5%)
        elif last_r5 <= -4.5 and crash_p < 65.0:
            crash_p = max(crash_p, min(95.0, 65.0 + abs(last_r5 + 4.5) * 4.0))
            rem = max(0.0, 100.0 - crash_p)
            bull_p = min(bull_p, rem * 0.2)
            base_p = max(0.0, 100.0 - crash_p - bull_p)

        if crash_p >= 55.0:
            state = "CRASH_STRESS"
        elif bull_p >= 50.0:
            state = "BULL_TREND"
        else:
            state = "SIDEWAYS_BASE"

        return {
            "hmmState": state,
            "bullProbPct": round(bull_p, 1),
            "baseProbPct": round(base_p, 1),
            "crashProbPct": round(crash_p, 1),
            "ret5dPct": last_r5,
            "vol10dPct": last_v10,
            "source": "gmm_markov_hmm",
        }
    except Exception:
        # Pure-NumPy fallback if sklearn unavailable
        crash_p = 70.0 if (last_r5 <= -3.5 or last_v10 >= 28.0) else 15.0
        bull_p = 70.0 if (last_r5 >= 1.5 and last_v10 < 20.0) else 25.0
        base_p = max(0.0, 100.0 - crash_p - bull_p)
        state = "CRASH_STRESS" if crash_p >= 55.0 else ("BULL_TREND" if bull_p >= 50.0 else "SIDEWAYS_BASE")
        return {
            "hmmState": state,
            "bullProbPct": round(bull_p, 1),
            "baseProbPct": round(base_p, 1),
            "crashProbPct": round(crash_p, 1),
            "ret5dPct": last_r5,
            "vol10dPct": last_v10,
            "source": "vol_ret_fallback",
        }


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf_approx(p):
    """Acklam-free binary search inverse normal CDF for DSR threshold calculation."""
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    lo, hi = -8.0, 8.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_probabilistic_sharpe(rets, benchmark_sr=0.0, n_trials=1):
    """López de Prado Probabilistic & Deflated Sharpe Ratio (accounts for skew, kurtosis, and multiple testing).
    Returns dict with psrPct (vs benchmark_sr) and dsrPct (deflated across n_trials).
    """
    arr = np.asarray([] if rets is None else rets, dtype=float)
    n = len(arr)
    if n < 5:
        return {"psrPct": None, "dsrPct": None}
    std = float(np.std(arr, ddof=1))
    if std <= 1e-9:
        return {"psrPct": None, "dsrPct": None}
    sr = float(np.mean(arr)) / std
    z = (arr - float(np.mean(arr))) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # Pearson kurtosis (normal = 3.0)
    denom_sq = max(1e-6, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    denom = math.sqrt(denom_sq / max(1, n - 1))

    psr = _norm_cdf((sr - float(benchmark_sr)) / denom)
    if int(n_trials or 1) > 1:
        # Expected maximum SR across N independent trials under zero mean (Euler-Mascheroni approximation)
        emc = 0.5772156649
        n_tr = float(n_trials)
        sr_star = ((1.0 - emc) * _norm_ppf_approx(1.0 - 1.0 / n_tr) + emc * _norm_ppf_approx(1.0 - 1.0 / (n_tr * math.e)))
        sr_bench = max(float(benchmark_sr), sr_star / math.sqrt(max(1, n - 1)))
        dsr = _norm_cdf((sr - sr_bench) / denom)
    else:
        dsr = psr
    return {"psrPct": round(psr * 100.0, 1), "dsrPct": round(dsr * 100.0, 1)}


def compute_rank_ic_summary(buckets):
    """Qlib-inspired cross-sectional Spearman RankIC & ICIR across dated (pred, actual) buckets.
    buckets: iterable of sequences of (pred_score, actual_return) pairs.
    """
    ics = []
    for bucket in buckets or []:
        if not bucket or len(bucket) < 5:
            continue
        preds = np.asarray([float(p) for p, _ in bucket], dtype=float)
        acts = np.asarray([float(a) for _, a in bucket], dtype=float)
        if np.std(preds) <= 1e-9 or np.std(acts) <= 1e-9:
            continue
        rp = np.argsort(np.argsort(preds)).astype(float)
        ra = np.argsort(np.argsort(acts)).astype(float)
        rp -= rp.mean()
        ra -= ra.mean()
        den = math.sqrt(float(np.sum(rp ** 2) * np.sum(ra ** 2)))
        if den > 1e-9:
            ics.append(float(np.sum(rp * ra)) / den)
    if not ics:
        return {"periods": 0, "meanRankIc": None, "icir": None, "icWinRatePct": None}
    arr = np.asarray(ics, dtype=float)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 1e-9 else None
    win_pct = float(np.mean(arr > 0.0)) * 100.0
    return {
        "periods": int(len(arr)),
        "meanRankIc": round(mean_ic, 4),
        "icir": round(icir, 3) if icir is not None else None,
        "icWinRatePct": round(win_pct, 1),
    }


def compute_quantstats_tearsheet(closed_records, n_trials=1):
    """QuantStats-inspired institutional performance tearsheet from closed trades.
    Returns Sharpe, Sortino, Calmar, Profit Factor, Half-Kelly %, Tail Ratio, Streaks, PSR/DSR.
    """
    closed = [r for r in (closed_records or []) if r.get("finalRetPct") is not None]
    if not closed:
        return {
            "trades": 0,
            "totalCompoundedRetPct": 0.0,
            "profitFactor": None,
            "sharpeRatio": None,
            "sortinoRatio": None,
            "calmarRatio": None,
            "halfKellyPct": 0.0,
            "tailRatio": None,
            "maxConsecutiveWins": 0,
            "maxConsecutiveLosses": 0,
            "maxDrawdownPct": 0.0,
            "probabilisticSharpePct": None,
            "deflatedSharpePct": None,
        }

    ordered = sorted(closed, key=lambda x: str(x.get("exitDate") or ""))
    rets = np.array([float(r.get("finalRetPct") or 0.0) for r in ordered], dtype=float)
    holds = [max(1, int(r.get("holdDays") or 10)) for r in ordered]
    avg_hold = max(1.0, float(np.mean(holds)))
    trades_per_year = max(4.0, min(50.0, 252.0 / avg_hold))

    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    sum_w = float(np.sum(wins)) if len(wins) else 0.0
    sum_l = abs(float(np.sum(losses))) if len(losses) else 0.0
    profit_factor = round(sum_w / sum_l, 2) if sum_l > 1e-9 else (9.99 if sum_w > 0 else 0.0)

    # Compounded equity & MDD
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    max_w_streak = 0
    max_l_streak = 0
    cur_w = 0
    cur_l = 0
    for r in rets:
        eq *= max(0.01, 1.0 + r / 100.0)
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < mdd:
            mdd = dd
        if r > 0:
            cur_w += 1
            cur_l = 0
            max_w_streak = max(max_w_streak, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_l_streak = max(max_l_streak, cur_l)

    comp_ret_pct = round(float(eq - 1.0) * 100.0, 2)
    mean_r = float(np.mean(rets))
    std_r = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
    downside = rets[rets < 0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) else 0.0

    sharpe = round(float(mean_r / std_r) * math.sqrt(trades_per_year), 2) if (len(rets) >= 3 and std_r > 1e-6) else None
    sortino = round(float(mean_r / down_std) * math.sqrt(trades_per_year), 2) if (len(rets) >= 3 and down_std > 1e-6) else None
    mdd_f = float(mdd)
    calmar = round(comp_ret_pct / abs(mdd_f), 2) if abs(mdd_f) > 0.5 else (round(comp_ret_pct, 2) if comp_ret_pct > 0 else 0.0)

    # Half-Kelly optimal allocation fraction: 0.5 * (p - (1-p) / b)
    p_win = len(wins) / len(rets)
    avg_w = float(np.mean(wins)) if len(wins) else 0.0
    avg_l = abs(float(np.mean(losses))) if len(losses) else 0.0
    if avg_w > 0 and avg_l > 0:
        b = avg_w / avg_l
        kelly = p_win - (1.0 - p_win) / b
        half_kelly_pct = round(max(0.0, min(25.0, kelly * 50.0)), 1)
    else:
        half_kelly_pct = 15.0 if (len(wins) == len(rets) and len(rets) >= 3) else 0.0

    tail_ratio = None
    if len(rets) >= 5:
        p95 = float(np.percentile(rets, 95))
        p05 = abs(float(np.percentile(rets, 5)))
        if p05 > 1e-6:
            tail_ratio = round(p95 / p05, 2)

    psr_meta = compute_probabilistic_sharpe(rets, benchmark_sr=0.0, n_trials=n_trials)

    return {
        "trades": int(len(rets)),
        "totalCompoundedRetPct": comp_ret_pct,
        "profitFactor": profit_factor,
        "sharpeRatio": sharpe,
        "sortinoRatio": sortino,
        "calmarRatio": calmar,
        "halfKellyPct": half_kelly_pct,
        "tailRatio": tail_ratio,
        "maxConsecutiveWins": int(max_w_streak),
        "maxConsecutiveLosses": int(max_l_streak),
        "maxDrawdownPct": round(mdd_f, 2),
        "probabilisticSharpePct": psr_meta["psrPct"],
        "deflatedSharpePct": psr_meta["dsrPct"],
    }


def calc_return_correlation(closes_a, closes_b, window=60):
    """60-day aligned log-return Pearson correlation with small-sample shrinkage toward 0
    (inspired by PyPortfolioOpt Ledoit-Wolf shrinkage for robust portfolio diversification).
    Expects lists of (date_str, close_price) or dicts with 'd' and 'c'.
    """
    def _to_map(seq):
        m = {}
        for x in (seq or []):
            if isinstance(x, dict) and x.get("d") and x.get("c"):
                c = float(x["c"])
                if c > 0:
                    m[str(x["d"])] = c
            elif isinstance(x, (list, tuple)) and len(x) >= 2 and x[1]:
                c = float(x[1])
                if c > 0:
                    m[str(x[0])] = c
        return m

    ma, mb = _to_map(closes_a), _to_map(closes_b)
    common_dates = sorted(set(ma.keys()) & set(mb.keys()))[-(window + 1):]
    if len(common_dates) < 16:
        return None
    ca = np.array([ma[d] for d in common_dates], dtype=float)
    cb = np.array([mb[d] for d in common_dates], dtype=float)
    ra = np.diff(np.log(ca))
    rb = np.diff(np.log(cb))
    sa = float(np.std(ra))
    sb = float(np.std(rb))
    if sa <= 1e-9 or sb <= 1e-9:
        return 0.0
    raw_corr = float(np.corrcoef(ra, rb)[0, 1])
    if not math.isfinite(raw_corr):
        return 0.0
    # Shrink toward 0 when sample is shorter than full window
    shrink = min(1.0, len(ra) / float(window))
    return round(raw_corr * shrink, 3)


def compute_stock_risk_metrics(closes_or_rows, bench_rows=None, per_year=252):
    """Institutional single-asset risk metrics ported from TauricResearch/TradingAgents (src/compute/risk.ts).
    Returns historical 1-day 95% VaR, 95% Expected Shortfall (CVaR), 20d/annual vol,
    max drawdown + recovery flag, unadjusted split-like drop guard (-45%), and optional beta vs benchmark.
    """
    if not closes_or_rows:
        return {}
    if isinstance(closes_or_rows[0], dict):
        dated = [(str(r.get("d")), float(r.get("c") or 0.0)) for r in closes_or_rows if r.get("d") and float(r.get("c") or 0.0) > 0]
        closes = [c for _, c in dated]
    else:
        dated = []
        closes = [float(x) for x in closes_or_rows if x is not None and float(x) > 0]

    if len(closes) < 10:
        return {}

    c = np.array(closes, dtype=float)
    daily = np.diff(c) / c[:-1]
    n = len(daily)
    split_like = bool(np.any(daily <= -0.45))

    vol_ann = round(float(np.std(daily, ddof=1) * math.sqrt(per_year) * 100.0), 2) if n >= 20 else None
    vol_20d = round(float(np.std(daily[-20:], ddof=1) * math.sqrt(per_year) * 100.0), 2) if n >= 20 else None

    # Historical 1-day 95% VaR & Expected Shortfall (CVaR), stated as positive loss %
    sorted_r = np.sort(daily)
    k = max(1, int(math.ceil(0.05 * n)))
    var_95 = round(max(0.0, float(-sorted_r[k - 1]) * 100.0), 2)
    cvar_95 = round(max(0.0, float(-np.mean(sorted_r[:k])) * 100.0), 2)

    # Max drawdown & recovery state
    peak = c[0]
    mdd = 0.0
    trough_idx = 0
    peak_val_at_mdd = c[0]
    for i, px in enumerate(c):
        if px > peak:
            peak = px
        dd = (px - peak) / peak
        if dd < mdd:
            mdd = dd
            trough_idx = i
            peak_val_at_mdd = peak
    recovered = bool(np.any(c[trough_idx + 1:] >= peak_val_at_mdd)) if trough_idx < len(c) - 1 else (mdd == 0.0)

    out = {
        "returns": int(n),
        "var95Pct": var_95,
        "cvar95Pct": cvar_95,
        "vol20dPct": vol_20d,
        "volAnnualPct": vol_ann,
        "mddPct": round(float(mdd * 100.0), 2),
        "recovered": recovered,
        "splitLikeDrop": split_like,
    }

    # Optional Beta & R^2 against benchmark on shared dates
    if dated and bench_rows:
        bm = {str(r.get("d")): float(r.get("c") or 0.0) for r in bench_rows if r.get("d") and float(r.get("c") or 0.0) > 0}
        am = dict(dated)
        shared = sorted(set(am.keys()) & set(bm.keys()))
        if len(shared) >= 21:
            ac = np.array([am[d] for d in shared], dtype=float)
            bc = np.array([bm[d] for d in shared], dtype=float)
            ar = np.diff(ac) / ac[:-1]
            br = np.diff(bc) / bc[:-1]
            bvar = float(np.var(br, ddof=1))
            if bvar > 1e-12:
                cov_ab = float(np.cov(ar, br, ddof=1)[0, 1])
                beta = cov_ab / bvar
                corr = float(np.corrcoef(ar, br)[0, 1]) if float(np.std(ar, ddof=1)) > 1e-12 else 0.0
                out["beta"] = round(float(beta), 2)
                out["rSquared"] = round(float(corr * corr), 3) if math.isfinite(corr) else 0.0

    return out


def compute_portfolio_risk_summary(holdings, ohlcv_map, bench_rows=None, per_year=252):
    """Portfolio variance-share & effective-holdings engine ported from TradingAgents (src/compute/portfolio.ts).
    Computes each holding's risk contribution w_i (Sigma w)_i / (w' Sigma w),
    effective number of holdings by weight (1/sum w_i^2) and by risk (1/sum s_i^2),
    plus portfolio 1-day 95% VaR, CVaR, annualized volatility, and benchmark beta.
    """
    valid = []
    for h in (holdings or []):
        code = str(h.get("code") or "").strip()
        w_raw = float(h.get("evalAmt") or h.get("weight") or 0.0)
        if not code or w_raw <= 0:
            continue
        rows = (ohlcv_map or {}).get(code) or []
        dm = {str(r.get("d")): float(r.get("c") or 0.0) for r in rows if r.get("d") and float(r.get("c") or 0.0) > 0}
        if len(dm) >= 21:
            valid.append({"code": code, "name": str(h.get("name") or code), "raw": w_raw, "dm": dm})

    if not valid:
        return None

    tot = sum(x["raw"] for x in valid)
    weights = np.array([x["raw"] / tot for x in valid], dtype=float)
    eff_by_weight = round(float(1.0 / np.sum(weights ** 2)), 2)

    # Align shared trading dates across all valid holdings
    common = set(valid[0]["dm"].keys())
    for x in valid[1:]:
        common &= set(x["dm"].keys())
    dates = sorted(common)
    if len(dates) < 21:
        return {
            "holdingsCount": len(valid),
            "sharedSessions": max(0, len(dates) - 1),
            "effHoldingsByWeight": eff_by_weight,
            "effHoldingsByRisk": None,
            "portVolAnnualPct": None,
            "var95Pct": None,
            "cvar95Pct": None,
            "holdings": [
                {"code": x["code"], "name": x["name"], "weightPct": round(float(weights[i] * 100.0), 1), "varianceSharePct": None}
                for i, x in enumerate(valid)
            ],
        }

    # Matrix of daily simple returns: shape (M_holdings, T_returns)
    ret_mat = np.array([
        np.diff(np.array([x["dm"][d] for d in dates], dtype=float))
        / np.array([x["dm"][d] for d in dates[:-1]], dtype=float)
        for x in valid
    ], dtype=float)

    # Portfolio daily return series & covariance variance shares
    port_daily = weights @ ret_mat
    n = len(port_daily)
    port_vol_ann = round(float(np.std(port_daily, ddof=1) * math.sqrt(per_year) * 100.0), 2)
    sorted_p = np.sort(port_daily)
    k = max(1, int(math.ceil(0.05 * n)))
    var_95 = round(max(0.0, float(-sorted_p[k - 1]) * 100.0), 2)
    cvar_95 = round(max(0.0, float(-np.mean(sorted_p[:k])) * 100.0), 2)

    if len(valid) == 1:
        shares = np.array([1.0], dtype=float)
    else:
        sigma = np.cov(ret_mat, ddof=1)
        marginal = sigma @ weights
        port_var = float(weights @ marginal)
        if port_var > 1e-14:
            shares = (weights * marginal) / port_var
        else:
            shares = weights.copy()

    eff_by_risk = round(float(1.0 / np.sum(shares ** 2)), 2) if float(np.sum(shares ** 2)) > 1e-12 else eff_by_weight

    # Optional portfolio beta against benchmark
    port_beta = None
    if bench_rows:
        bm = {str(r.get("d")): float(r.get("c") or 0.0) for r in bench_rows if r.get("d") and float(r.get("c") or 0.0) > 0}
        b_shared = sorted(set(dates) & set(bm.keys()))
        if len(b_shared) >= 21:
            sub_ret = np.array([
                np.diff(np.array([x["dm"][d] for d in b_shared], dtype=float))
                / np.array([x["dm"][d] for d in b_shared[:-1]], dtype=float)
                for x in valid
            ], dtype=float)
            pr = weights @ sub_ret
            bc = np.array([bm[d] for d in b_shared], dtype=float)
            br = np.diff(bc) / bc[:-1]
            bvar = float(np.var(br, ddof=1))
            if bvar > 1e-12 and len(pr) == len(br):
                port_beta = round(float(np.cov(pr, br, ddof=1)[0, 1] / bvar), 2)

    h_rows = []
    for i, x in enumerate(valid):
        h_rows.append({
            "code": x["code"],
            "name": x["name"],
            "weightPct": round(float(weights[i] * 100.0), 1),
            "varianceSharePct": round(float(shares[i] * 100.0), 1),
        })
    h_rows.sort(key=lambda r: -(r["varianceSharePct"] or 0.0))

    return {
        "holdingsCount": len(valid),
        "sharedSessions": int(n),
        "effHoldingsByWeight": eff_by_weight,
        "effHoldingsByRisk": eff_by_risk,
        "portVolAnnualPct": port_vol_ann,
        "var95Pct": var_95,
        "cvar95Pct": cvar_95,
        "portBeta": port_beta,
        "topRiskDriver": h_rows[0] if h_rows else None,
        "holdings": h_rows,
    }


def build_bull_bear_verdict(item):
    """Multi-perspective Bull vs Bear + Value-Trap Kill Switch + Pre-Mortem briefing
    (inspired by TradingAgents thesis-review/risk-assessment, ai-hedge-fund, and OpenDartReader risk rules).
    Pure deterministic synthesis over flow, valuation, disclosures, Watchdog, Tail Risk & AI signals.
    """
    fl = item.get("flow") or {}
    fn = item.get("fundamentals") or {}
    wd = item.get("watchdog") or {}
    tail_risk = compute_stock_risk_metrics(item.get("spark60") or [])

    bulls = []
    bears = []
    trap_flags = []

    # ── Value-Trap Kill Switch (52w-low bottom-fishing defense) ──
    safety_g = str(fl.get("safetyGrade") or "SAFE").upper()
    hard_rs = fl.get("hardReasons") or []
    soft_ws = fl.get("softWarnings") or []
    if item.get("riskBlocked") or safety_g == "DROP" or hard_rs:
        trap_flags.append(f"위험공시/경보({','.join(hard_rs[:2]) or 'DROP'})")
    debt = fn.get("debtRatio")
    roe = fn.get("roe")
    pbr = fn.get("pbr")
    opm = fn.get("opMargin")
    per = fn.get("per")
    if debt is not None and float(debt) < 0:
        trap_flags.append("자본잠식(부채비율 음수)")
    elif debt is not None and float(debt) >= 350.0 and (roe is not None and float(roe) < 0):
        trap_flags.append(f"고부채 적자(부채 {float(debt):.0f}%, ROE {float(roe):.1f}%)")
    if opm is not None and float(opm) <= -15.0 and (roe is not None and float(roe) <= -10.0):
        trap_flags.append(f"대규모 영업적자(영업이익률 {float(opm):.1f}%)")

    trap_caution = []
    if soft_ws:
        trap_caution.append(f"공시/재무 주의({','.join(soft_ws[:2])})")
    if pbr is not None and roe is not None and 0 < float(pbr) < 0.35 and float(roe) < 0:
        trap_caution.append(f"저PBR({float(pbr):.2f})·적자 가치함정 주의")
    elif debt is not None and float(debt) >= 250.0:
        trap_caution.append(f"부채비율 높음({float(debt):.0f}%)")

    # ── Bull Arguments ──
    ns = item.get("newsSentiment") or {}
    if ns.get("grade") == "CATALYST" and (ns.get("catalystKeywords") or []):
        bulls.append(f"뉴스 호재 촉매({','.join(ns['catalystKeywords'][:2])})")
    dual5 = fl.get("recent5dDualIntensity")
    if dual5 is not None and float(dual5) >= 3.0:
        bulls.append(f"외인·기관 5일 수급 유입({float(dual5):+.1f}%)")
    ai_p = item.get("aiWinProbPct")
    if ai_p is not None and float(ai_p) >= 60.0:
        bulls.append(f"AI OOS 상승확률 우세({float(ai_p):.1f}%)")
    sqz_st = str(wd.get("sqzState") or "")
    if sqz_st in ("RELEASE_UP", "EXPAND_UP"):
        bulls.append(f"스퀴즈 모멘텀 상방({sqz_st})")
    if wd.get("kalmanAbove") and (wd.get("kalmanSlope5Pct") or 0) > 0:
        bulls.append(f"칼만 추세선 상향 돌파(+{float(wd.get('kalmanSlope5Pct')):.1f}%)")
    gap = fn.get("sectorCatchupGapPct")
    if gap is not None and float(gap) <= -8.0:
        bulls.append(f"업종 대장주 대비 키맞추기 갭({float(gap):.1f}%)")
    if per is not None and roe is not None and 0 < float(per) <= 15.0 and float(roe) >= 8.0:
        bulls.append(f"저평가 우량 재무(PER {float(per):.1f} · ROE {float(roe):.1f}%)")
    elif float(item.get("similarityScore") or 0) >= 65.0:
        bulls.append(f"과거 52주 신고가 T0 패턴 고유사도({float(item.get('similarityScore')):.1f})")

    # ── Bear Arguments ──
    bears.extend(trap_flags)
    bears.extend(trap_caution)
    if ns.get("riskBlocked"):
        bears.insert(0, f"속보 뉴스 악재({','.join((ns.get('criticalKeywords') or ['위험'])[:2])})")
    if tail_risk.get("splitLikeDrop"):
        bears.append("비정상 단기 급락/분할 이력 감지(-45%↓)")
    elif (tail_risk.get("cvar95Pct") or 0) >= 7.0:
        bears.append(f"꼬리위험 높음(1일 95% CVaR -{tail_risk['cvar95Pct']:.1f}%)")
    pz = wd.get("priceZ20")
    if pz is not None and float(pz) >= 2.0:
        bears.append(f"단기 통계 과열(Z {float(pz):+.2f})")
    if str(wd.get("waveletRegime") or "") == "CHOPPY":
        bears.append(f"웨이브렛 횡보 노이즈(W {wd.get('waveletRatio')})")
    if dual5 is not None and float(dual5) < 0:
        bears.append(f"최근 5일 세력 수급 이탈({float(dual5):+.1f}%)")
    if str(item.get("entryZone") or "") == "OVERHEATED":
        bears.append("T0 대비 단기 급등 과열 구간")
    avg_val = float(item.get("avgVal20dEok") or 0)
    if 0 < avg_val < 20.0:
        bears.append(f"거래대금 얇음(일평균 {avg_val:.1f}억 · 슬리피지 주의)")
    if ai_p is not None and float(ai_p) < 48.0:
        bears.append(f"AI 예측승률 기준 미달({float(ai_p):.1f}%)")

    # ── TradingAgents Pre-Mortem & Early Thesis Breakers ──
    thesis_breakers = []
    box2_lo = wd.get("box2Lower")
    if box2_lo and float(box2_lo) > 0:
        thesis_breakers.append(f"동적 Box2 하단({int(round(float(box2_lo))):,}원) 종가 이탈")
    if dual5 is not None:
        thesis_breakers.append("외인·기관 5일 합산 수급 음전환(-2% 이하)")
    if tail_risk.get("var95Pct"):
        thesis_breakers.append(f"1일 95% VaR(-{tail_risk['var95Pct']:.1f}%) 초과 장대음봉")

    if trap_flags:
        pre_mortem = f"사전부검: {trap_flags[0]}로 인한 구조적 하락 지속(가치함정)"
    elif bears:
        pre_mortem = f"사전부검: {bears[0]}이(가) 현실화되며 바닥 반등 실패"
    elif (tail_risk.get("cvar95Pct") or 0) >= 4.5:
        pre_mortem = f"사전부검: 변동성 확대(CVaR -{tail_risk['cvar95Pct']:.1f}%) 구간에서 수급 이탈 동반 급락"
    else:
        pre_mortem = "사전부검: 업종 모멘텀 둔화로 20일선 재이탈 및 장기 횡보(기회비용)"

    # ── Risk Judge Verdict ──
    value_trap_blocked = len(trap_flags) > 0
    if value_trap_blocked:
        verdict = "AVOID_TRAP"
        summary = f"가치함정/위험공시 차단: {trap_flags[0]}"
    elif (
        item.get("tier") == "A_DOUBLE_PASS"
        and (ai_p is None or float(ai_p) >= 60.0)
        and len(bulls) >= 2
        and len(bears) <= 1
    ):
        verdict = "STRONG_BUY"
        summary = f"강세 근거 {len(bulls)}건 우세 · 리스크 {len(bears)}건 (적극 검토)"
    elif item.get("tier") in ("A_DOUBLE_PASS", "B_PRICE_READY") and len(bulls) >= len(bears):
        verdict = "BUY"
        summary = f"강세 {len(bulls)} vs 경계 {len(bears)} · 분할 진입 적합"
    else:
        verdict = "HOLD_WATCH"
        summary = f"경계 요인 {len(bears)}건 우세 · 추세/수급 추가 확인 필요"

    return {
        "verdict": verdict,
        "summary": summary,
        "valueTrapBlocked": value_trap_blocked,
        "valueTrapFlags": trap_flags,
        "bulls": bulls[:3],
        "bears": bears[:3],
        "preMortem": pre_mortem,
        "thesisBreakers": thesis_breakers[:2],
        "tailRisk": {
            "var95Pct": tail_risk.get("var95Pct"),
            "cvar95Pct": tail_risk.get("cvar95Pct"),
            "vol20dPct": tail_risk.get("vol20dPct"),
            "mddPct": tail_risk.get("mddPct"),
            "splitLikeDrop": bool(tail_risk.get("splitLikeDrop", False)),
        } if tail_risk else None,
    }


