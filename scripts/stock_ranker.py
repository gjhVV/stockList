"""Weighted ranking of undervalued growth stocks. Research only: nothing here may feed an order.

Live candidates and the backtest use the same formulas, so a backtest result describes this ranking.
The ramps and weights are prior judgement, not fitted values. Do not tune them on the backtest sample.
"""
from quant_common import load_config

LABELS = {"growth": "성장", "value": "가치", "quality": "건전성", "flow": "수급", "rebound": "반등"}


def ramp(x, low, high):
    return max(0.0, min(100.0, (x - low) * 100.0 / (high - low)))


def load_weights():
    weights = load_config()["ranking"]["weights"]
    if set(weights) != set(LABELS) or min(weights.values()) < 0 or abs(sum(weights.values()) - 1) > 1e-6:
        raise ValueError(f"ranking.weights needs {sorted(LABELS)}, no negatives, and a sum of 1")
    return weights


def price_flow_parts(dual5d_pct, ma20_gap_pct, ret5d_pct, from_low_pct):
    """Foreign plus institutional net buying as % of 5-day volume, and recovery from the low."""
    near_low = 100.0 - ramp(from_low_pct, 15, 40)  # a stock that has already run is no longer cheap
    return {
        "flow": round(ramp(dual5d_pct, -10, 10), 1),
        "rebound": round(0.4 * ramp(ma20_gap_pct, -5, 5) + 0.3 * ramp(ret5d_pct, -5, 5) + 0.3 * near_low, 1),
    }


def fundamental_parts(filing):
    """(parts, None) or (None, reason). Missing filings and operating losses are never ranked."""
    if not filing or filing.get("valueGrowthScore") is None:
        return None, (filing or {}).get("valueGrowthStatus") or "DART 자료 대기"
    parts = filing["valueGrowthParts"]
    if parts["operatingMarginPct"] <= 0:
        return None, "영업적자"
    return {k: parts[k] for k in ("growth", "value", "quality")}, None


def weighted_score(parts, weights):
    return round(sum(parts[k] * w for k, w in weights.items()) / sum(weights.values()), 1)


def rank(rows, filings):
    """{code: score, rank, parts} for scored rows and {code: reason} for the others."""
    weights = load_weights()
    result = {}
    for r in rows:
        parts, reason = fundamental_parts(filings.get(r["code"]))
        inputs = ((r.get("flow") or {}).get("recent5dDualIntensity"), r.get("ma20ReclaimPct"),
                  r.get("ret5dPct"), r.get("pctFromT0"))
        if reason is None and None in inputs:
            reason = "수급·가격 자료 부족"
        if reason:
            result[r["code"]] = {"score": None, "rank": None, "reason": reason}
            continue
        parts.update(price_flow_parts(*inputs))
        result[r["code"]] = {"score": weighted_score(parts, weights), "rank": None, "parts": parts}
    order = sorted((c for c in result if result[c]["score"] is not None), key=lambda c: (-result[c]["score"], c))
    for i, code in enumerate(order, 1):
        result[code]["rank"] = i
    return result
