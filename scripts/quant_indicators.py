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


def compute_quantstats_tearsheet(closed_records):
    """QuantStats-inspired institutional performance tearsheet from closed trades.
    Returns Sharpe, Sortino, Calmar, Profit Factor, Half-Kelly %, Tail Ratio, Streaks.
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


def build_bull_bear_verdict(item):
    """Multi-perspective Bull vs Bear + Value-Trap Kill Switch briefing
    (inspired by TradingAgents, ai-hedge-fund, and OpenDartReader risk rules).
    Pure deterministic synthesis over flow, valuation, disclosures, Watchdog & AI signals.
    """
    fl = item.get("flow") or {}
    fn = item.get("fundamentals") or {}
    wd = item.get("watchdog") or {}
    feats = item.get("features") or {}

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
    }

