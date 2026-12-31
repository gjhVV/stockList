"""Does cutting the stock share below the 120-day average avoid large falls better than always holding that much cash?

Rules and pass criteria: docs/superpowers/specs/2026-12-31-market-trend-long-history.md
Research only. Index closes up to 2019-12-31; later prices are dropped as soon as they are read.
"""
import os
import sys
from collections import Counter
from datetime import datetime

import numpy as np

from quant_common import get_logger, http_get, save_json
from quant_execution_core import EXECUTION_POLICY, KST

OUT = "data/market_trend_study.json"
FIRST_DAY = {"KOSPI": "19900103", "KOSDAQ": "19970103"}  # KOSDAQ days are missing at the end of 1996
LAST_DAY = "20191231"
LATEST_START = {"KOSPI": "19970101", "KOSDAQ": "20010101"}
EARLIEST_END = "20191220"
YAHOO = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11"}
MA, STEP = 120, 60
START = MA + 1                 # the first signal is at index 120 and is traded at the next close
RULES = {"cash50": 0.5, "cash100": 0.0}
COST = EXECUTION_POLICY["roundTripCostPct"] / 200  # one way, per unit of stock share moved
MIN_SHIFT = 250                # chosen on made-up markets, see the spec
MAX_GAP_DAYS, MAX_MOVE_PCT, AGREE_PCT, MAX_OFF_PCT = 15, 15.0, 0.5, 1.0
P_LIMIT, MIN_GAIN_PCT = 0.0125, 5.0
log = get_logger("market_trend_study")


# ── Rule ──

def weights(close, low):
    """Stock share for each daily return from index START on. Every signal uses closes up to its own day."""
    signals = [1.0 if close[t] >= close[t - MA + 1:t + 1].mean() else low for t in range(MA, len(close) - 1, STEP)]
    return np.repeat(signals, STEP)[:len(close) - 1 - START]


def value(w, r):
    """Portfolio value after each day. `w` may hold one row for each portfolio. Moving the share costs money."""
    moved = np.abs(np.diff(w, axis=-1, prepend=w[..., :1]))
    return np.cumprod((1 + w * r) * (1 - COST * moved), axis=-1)


def mdd(v):
    """Largest fall in percent as a positive number. The start counts as 1."""
    peak = np.maximum(np.maximum.accumulate(v, axis=-1), 1.0)
    return (1 - v / peak).max(axis=-1) * 100


def cagr(v):
    return float((v[-1] ** (252 / len(v)) - 1) * 100)


def shifted_mdds(w, r, shifts):
    """Largest falls when the same share sequence is moved against the market, keeping its long runs."""
    twice = np.concatenate([w, w])
    out = [mdd(value(np.stack([twice[len(w) - s:2 * len(w) - s] for s in part]), r))
           for part in np.array_split(shifts, max(1, len(shifts) // 100))]
    return np.concatenate(out)


def p_value(actual, others):
    return float((1 + (others <= actual + 1e-9).sum()) / (1 + len(others)))


def measure(w, r):
    """The rule next to a portfolio that holds the rule's average share every day at no cost."""
    v, c = value(w, r), np.cumprod(1 + w.mean() * r)
    return {"mddPct": float(mdd(v)), "cagrPct": cagr(v), "constMddPct": float(mdd(c)), "constCagrPct": cagr(c), "avgWeight": float(w.mean())}


def no_worse(m):
    return m["mddPct"] <= m["constMddPct"] + 1e-9


def judge(kospi, kosdaq, low, shift_step=1):
    """Every condition of the spec for one rule."""
    r, w = kospi[START + 1:] / kospi[START:-1] - 1, weights(kospi, low)
    r2, w2 = kosdaq[START + 1:] / kosdaq[START:-1] - 1, weights(kosdaq, low)
    whole, other, half = measure(w, r), measure(w2, r2), len(r) // 2
    halves = [measure(w[:half], r[:half]), measure(w[half:], r[half:])]
    p = p_value(whole["mddPct"], shifted_mdds(w, r, np.arange(MIN_SHIFT, len(r) - MIN_SHIFT + 1, shift_step)))
    checks = {"chance": p < P_LIMIT, "size": whole["constMddPct"] - whole["mddPct"] >= MIN_GAIN_PCT,
              "return": whole["cagrPct"] >= whole["constCagrPct"], "halves": all(map(no_worse, halves)), "kosdaq": no_worse(other)}
    return {"status": "하방 방어 확인" if all(checks.values()) else "확인 안 됨", "pValue": p, "checks": checks,
            "KOSPI": whole, "halves": halves, "KOSDAQ": other, "changes": int((np.diff(w) != 0).sum())}


def reference(kospi, low):
    """Numbers shown beside the verdict. They decide nothing."""
    hold = kospi[START + 1:] / kospi[START]
    gains = []
    for late in range(1, STEP):
        c = kospi[late:]
        m = measure(weights(c, low), c[START + 1:] / c[START:-1] - 1)
        gains.append(m["constMddPct"] - m["mddPct"])
    return {"holdMddPct": float(mdd(hold)), "holdCagrPct": cagr(hold), "laterStartsGainPct": [min(gains), max(gains)]}


# ── Data ──

def naver_closes(market):
    """(day, close) of the whole period. The candle request used elsewhere is refused beyond a few thousand days."""
    data = http_get(f"https://api.stock.naver.com/chart/domestic/index/{market}/day?startDateTime={FIRST_DAY[market]}0000&endDateTime={LAST_DAY}2359",
                    headers={"User-Agent": "Mozilla/5.0"}).json()
    rows = data if isinstance(data, list) else data.get("priceInfos", [])
    rows = [(str(r["localDate"]), float(r["closePrice"])) for r in rows]
    return [(d, c) for d, c in rows if FIRST_DAY[market] <= d <= LAST_DAY and c > 0]


def yahoo_closes(market):
    rows = http_get(f"https://query1.finance.yahoo.com/v8/finance/chart/{YAHOO[market]}?period1=0&period2=1577836800&interval=1d",
                    headers={"User-Agent": "Mozilla/5.0"}).json()["chart"]["result"][0]
    return {datetime.fromtimestamp(t, KST).strftime("%Y%m%d"): c
            for t, c in zip(rows["timestamp"], rows["indicators"]["quote"][0]["close"]) if c}


def problems(market, days, close, other):
    """Reasons to stop before any result is computed. Logs dates and counts only."""
    if not days:
        return [f"{market}: no prices"]
    dates = [datetime.strptime(d, "%Y%m%d") for d in days]
    gaps = [b for a, b, x, y in zip(days, days[1:], dates, dates[1:]) if (y - x).days > MAX_GAP_DAYS]
    jumps = [days[i + 1] for i in np.flatnonzero(np.abs(np.diff(close) / close[:-1]) * 100 > MAX_MOVE_PCT)]
    common = [i for i, d in enumerate(days) if d in other]
    off = [days[i] for i in common if abs(other[days[i]] / close[i] - 1) * 100 > AGREE_PCT]
    log.info("%s: %d days from %s to %s, per year %s", market, len(days), days[0], days[-1], dict(sorted(Counter(d[:4] for d in days).items())))
    log.info("%s: days after a long gap %s, moves over %.0f%% %s, apart from Yahoo %d of %d %s", market, gaps, MAX_MOVE_PCT, jumps,
             len(off), len(common), off[:10])
    out = [f"{market}: starts {days[0]}"] if days[0] > LATEST_START[market] else []
    out += [f"{market}: ends {days[-1]}"] if days[-1] < EARLIEST_END else []
    out += [f"{market}: days repeated or out of order"] if any(a >= b for a, b in zip(days, days[1:])) else []
    out += [f"{market}: a long gap"] if gaps else []
    out += [f"{market}: a move over the limit"] if jumps else []
    return out + ([f"{market}: differs from Yahoo"] if not common or len(off) > len(common) * MAX_OFF_PCT / 100 else [])


def load():
    closes, bad = {}, []
    for market in LATEST_START:
        rows = naver_closes(market)
        days, closes[market] = [d for d, _ in rows], np.array([c for _, c in rows], dtype=float)
        bad += problems(market, days, closes[market], yahoo_closes(market))
    if bad:
        raise SystemExit("Stopped before any result: " + "; ".join(bad))
    return closes


def main():
    if "--run" in sys.argv and os.path.exists(OUT):
        raise SystemExit("Already computed once. See the spec before doing it again.")
    closes = load()
    if "--run" not in sys.argv:
        log.info("data check passed, no result computed")
        return
    results = {name: {**judge(closes["KOSPI"], closes["KOSDAQ"], low), "reference": reference(closes["KOSPI"], low)} for name, low in RULES.items()}
    save_json(OUT, {"updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"), "to": LAST_DAY, "rules": results})
    for name, x in results.items():
        log.info("%s: %s p=%.4f %s", name, x["status"], x["pValue"], x)


if __name__ == "__main__":
    main()
