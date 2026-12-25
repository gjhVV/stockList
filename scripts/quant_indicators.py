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
