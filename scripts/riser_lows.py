"""Daily: where today's risers and new highs came from, and cheap stocks now at a similar low.

Research only: nothing here may feed an order. The low pattern comes from riser_lows_study.json.
"""
import os
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from statistics import mean, median
from xml.etree import ElementTree

import requests

import low52_value_growth as dart
from growth_research import _Comparison, advance
from match_t0_similarity import check_safety_ondemand, fetch_industry_name_map, fetch_valuation_and_sector
from naver_market import classify_stock_type, fetch_1y_candles, fetch_fchart
from quant_common import get_logger, load_config, load_env, load_json, require_complete, save_json
from quant_execution_core import KST, compute_net_return_pct, latest_closed_session, session_of
from riser_lows_study import (FEATURES, LOOKBACK, OUT_STUDY, QUARTER_LABEL, VARIANTS, Reports, Series, features,
                              pattern_scores, quarter_reports, quarter_score, signal_at, traded_value, value_score)
from stock_ranker import fundamental_parts, weighted_score

OUT = "data/riser_lows.json"
FILINGS = "data/riser_lows_filings.json"
COHORTS = "data/riser_lows_cohorts.json"
TOP = 10
BOOK_TOP = 5
SAFETY_CHECKS = 20
MIN_CASE_GAIN_PCT = 10
EARLY_CHECK = 20       # sessions after entry for the one-month check
WORKERS = 6
ANNUAL_BUDGET_SEC, QUARTER_BUDGET_SEC = 240, 150  # the workflow step stops at 12 minutes
DART_ERRORS = (requests.RequestException, RuntimeError, ValueError, zipfile.BadZipFile, ElementTree.ParseError)
log = get_logger("riser_lows")


def to_series(candles, today):
    rows = [r for r in candles if r["date"] <= today]
    return Series([r["date"] for r in rows], *([r[k] for r in rows] for k in ("close", "high", "low", "vol")))


def riser_case(s, index, confirm):
    """The lowest close a riser came from. Chosen with hindsight, so this explains and never selects."""
    n = len(s.c)
    if n < 80:
        return None
    p = max(0, n - LOOKBACK) + int(s.c[-LOOKBACK:].argmin())
    gain = (s.c[-1] / s.c[p] - 1) * 100
    if gain < MIN_CASE_GAIN_PCT or p + confirm >= n:
        return None
    f = features(s, p, p + confirm, index)
    if f is None:
        return None
    return {"lowDate": s.d[p], "lowPrice": float(s.c[p]), "gainPct": round(gain, 1), "days": n - 1 - p, "features": f}


def current_candidate(s, index, cfg):
    """A confirmed low from the last few sessions that has not broken or run away. Newest signal first."""
    n = len(s.c)
    for sig in range(n - 1, max(LOOKBACK, n - 1 - cfg["max_signal_age"]) - 1, -1):
        p = sig - cfg["confirm_days"]
        if signal_at(s, p, cfg["confirm_days"]) is None:
            continue
        gain = (s.c[-1] / s.c[p] - 1) * 100
        if s.c[p:].min() < s.c[p] or gain > cfg["max_from_low_pct"] or s.v[-1] <= 0 or traded_value(s, n - 1) < cfg["min_value_krw"]:
            return None
        f = features(s, p, sig, index)
        if f is None:
            return None
        return {"lowDate": s.d[p], "signalDate": s.d[sig], "lowPrice": float(s.c[p]), "fromLowPct": round(gain, 1), "features": f}
    return None


def flow5_pct(row, s):
    volume = s.v[-5:].sum()
    return round((row.get("foreign5d", 0) + row.get("inst5d", 0)) / volume * 100, 1) if volume > 0 else None


def per_limits(rows):
    """Highest PER still called cheap in each sector: its median, at most 25, or 15 with too few peers."""
    sectors = defaultdict(dict)
    for r in rows:
        f = r.get("fundamentals") or {}
        if f.get("sectorName") and (f.get("per") or 0) > 0:
            sectors[f["sectorName"]][r["code"]] = f["per"]

    def limit(row):
        peers = [v for c, v in sectors[(row.get("fundamentals") or {}).get("sectorName")].items() if c != row["code"]]
        return round(min(25.0, median(peers)), 1) if len(peers) >= 3 else 15.0
    return limit


def value_check(row, filing, limit):
    """Attach the value score, or the reason why the stock cannot be called undervalued."""
    parts, reason = fundamental_parts(filing)
    per = (row.get("fundamentals") or {}).get("per")
    row["perLimit"] = limit(row)
    if reason is None and (per is None or not 0 < per <= row["perLimit"]):
        reason = "PER 확인 안 됨" if per is None else "PER이 업종 기준보다 높음"
    row["reason"] = reason
    if parts:
        row["parts"] = parts
        row["value"] = value_score(parts)
        detail = filing["valueGrowthParts"]
        row["detail"] = {k: detail.get(k) for k in ("salesGrowthPct", "operatingGrowthPct", "operatingMarginPct", "debtToEquityPct", "pbApprox")}


def quarter_text(q):
    """The quarter's operating income against a year before, in words where a percentage would mislead."""
    if q["opPrev"] > 0:
        return "적자 전환" if q["op"] < 0 else f"{(q['op'] / q['opPrev'] - 1) * 100:+,.0f}%"
    return "흑자 전환" if q["op"] > 0 else "적자 축소" if q["op"] > q["opPrev"] else "적자 지속"


def order(rows, variant):
    """Best first for one method. Without a study only the value score is available, and stocks
    without a quarterly report are left out of the quarterly method only."""
    def score(r):
        parts = {"pattern": r["pattern"], "value": r["value"], "quarter": (r.get("quarter") or {}).get("score")}
        if r["pattern"] is None:
            return r["value"]
        return None if any(parts[k] is None for k in VARIANTS[variant]) else weighted_score(parts, VARIANTS[variant])
    scored = ((score(r), r) for r in rows if r.get("reason") is None)
    return sorted((x for x in scored if x[0] is not None), key=lambda x: (-x[0], x[1]["code"]))


def common_traits(cases, study, quarters=()):
    """Today's risers beside all past lows. A trait counts only if it held in both halves of the past."""
    if not cases:
        return []
    past = {f["key"]: f for f in study.get("features") or []}
    today = [(k, label, [c["features"][k] for c in cases]) for k, label in FEATURES.items()]
    if quarters:
        today.append(("quarter", QUARTER_LABEL, quarters))
    return [{"key": k, "label": label, "today": round(median(values), 2),
             **{n: (past.get(k) or {}).get(n) for n in ("riser", "other", "auc", "stable")}} for k, label, values in today]


def review(book):
    """Each method's picks against the average of all candidates of the same day."""
    out = {}
    for name, field in (("month1", "returns20"), ("month3", "returns")):
        table = _Comparison()
        for day, r in sorted(book.items()):
            ret = r.get(field) or {}
            for key in VARIANTS:
                chosen = r.get(key) or []
                if chosen and all(c in ret for c in chosen):
                    table.add(key, day, r["exitDate"] if field == "returns" else r["exit20"], mean(ret[c] for c in chosen) - mean(ret.values()))
        out[name] = {k: table.summary(k) for k in VARIANTS}
    return out


def record(book, sessions, prices, today, cohort):
    """Freeze today's picks, and note results 20 and 60 sessions after the next-close entry."""
    if sessions and sessions[-1] == today:
        for day, r in book.items():
            if day in sessions and r.get("entry") and len(sessions) - 1 - sessions.index(day) == EARLY_CHECK + 1:
                r["returns20"] = {c: compute_net_return_pct(px, prices[c]) for c, px in r["entry"].items() if c in prices}
                r["exit20"] = today
    advance(book, sessions, prices, today, cohort)


def filings_for(codes, market, today, key, need_quarter):
    """{code: DART score} and {code: latest quarter}. Without quarters the other methods still work, so a slow
    DART stops the run only when annual reports are missing or the method in use needs the quarter."""
    if not key:
        raise SystemExit("OPENDART_API_KEY is missing. Previous result kept.")
    day = today.replace("-", ".")
    year = int(today[:4]) - 1
    reports = Reports(FILINGS, key, retry_days=1)
    try:
        started = time.monotonic()
        reports.fetch({(year, "11011"): codes}, ANNUAL_BUDGET_SEC)
        # Annual reports are filed about three months after year end, so fall back one year until then,
        # but only when DART said there is no report. A report we had no time to ask for is not an old one.
        waiting = set(reports.missing(year, "11011", codes))
        older = [c for c in codes if c not in waiting and not reports.annual(c, year)]
        reports.fetch({(year - 1, "11011"): older}, ANNUAL_BUDGET_SEC - (time.monotonic() - started))
        waiting |= set(reports.missing(year - 1, "11011", older))
        left = len(waiting)
        if left > len(codes) * load_config()["collection"]["max_failure_pct"] / 100:
            raise SystemExit(f"{left} annual reports still missing. Previous result kept; the next run continues.")
        late = reports.fetch({need: codes for need in quarter_reports(day)}, QUARTER_BUDGET_SEC)
    except DART_ERRORS as exc:
        # The message is left out because request URLs carry the API key.
        raise SystemExit(f"DART stopped ({type(exc).__name__}). Previous result kept.") from None
    if late and need_quarter:
        raise SystemExit(f"{late} quarterly reports still missing. Previous result kept; the next run continues.")
    accounts = {c: None if c in waiting else reports.annual(c, year) or reports.annual(c, year - 1) or None for c in codes}
    filings = {c: dart.score_fundamentals(accounts[c],
                                          (market[c].get("marketValue") or 0) * 100_000_000) for c in codes}
    if codes and not any(x["valueGrowthScore"] is not None for x in filings.values()):
        raise SystemExit("DART returned no usable score. Previous result kept.")
    # Ranking only the companies that happened to load first would leave an unfair record, so it is all or none.
    return filings, {c: None if late else reports.quarter(c, day) for c in codes}


def main():
    load_env()
    now = datetime.now(KST)
    cfg, today = load_config()["riser_lows"], latest_closed_session(now)
    day = today.replace("-", "")
    snapshot = load_json("data/latest_flow.json", {}) or {}
    if session_of(snapshot.get("updatedAt") or "") != today:
        raise SystemExit("Market snapshot is not from the latest session. Previous result kept.")
    market = {r["code"]: r for r in snapshot["stocks"] if r.get("priceDate") == day and (r.get("price") or 0) > 0
              and not any(classify_stock_type(r["code"], r["name"]))}
    study = load_json(OUT_STUDY, {}) or {}
    model = study.get("model")

    risers = sorted((r for r in market.values() if r["changePct"] > 0), key=lambda r: (-r["changePct"], r["code"]))[:cfg["top_risers"]]
    highs = [r["code"] for r in (load_json("data/high52_backtest.json", {}) or {}).get("items") or [] if r["code"] in market]
    kinds = defaultdict(list)
    for r in risers:
        kinds[r["code"]].append("상승")
    for c in highs:
        kinds[c].append("신고가")

    index = {m: {r["d"]: r["c"] for r in fetch_fchart(m, 400, sep="")} for m in ("KOSPI", "KOSDAQ")}
    if any(day not in rows for rows in index.values()):
        raise SystemExit("Index series is missing the latest session. Previous result kept.")
    start, end = (now - timedelta(days=366)).strftime("%Y%m%d"), now.strftime("%Y%m%d")

    def scan(code):
        row = market[code]
        s = to_series(fetch_1y_candles(code, start, end), day)
        if not len(s.c) or s.d[-1] != day:
            return None
        base = {"code": code, "name": row["name"], "market": row["market"], "price": row["price"],
                "changePct": row["changePct"], "flow5Pct": flow5_pct(row, s)}
        case = riser_case(s, index[row["marketCode"]], cfg["confirm_days"]) if code in kinds else None
        found = current_candidate(s, index[row["marketCode"]], cfg)
        return base, case, found

    with ThreadPoolExecutor(max_workers=load_config()["collection"]["workers"]) as pool:
        scanned = [x for x in pool.map(scan, market) if x]
    require_complete("daily candles", len(market), load_config()["collection"]["max_failure_pct"])

    base_rows = {b["code"]: b for b, _, _ in scanned}
    cases = [{**b, "kind": "·".join(kinds[b["code"]]), **c} for b, c, _ in scanned if c]
    pool_rows = [{**b, **f} for b, _, f in scanned if f]
    for group in (cases, pool_rows):
        for r, score in zip(group, pattern_scores(model, [x["features"] for x in group]) if model else [None] * len(group)):
            r["pattern"] = score

    risen = [{**base_rows[c], "kind": "·".join(kinds[c])} for c in kinds if c in base_rows]
    codes = {r["code"] for r in pool_rows} | {r["code"] for r in risen}
    filings, quarters = filings_for(sorted(codes), market, today, os.environ.get("OPENDART_API_KEY", ""),
                                    "quarter" in VARIANTS[cfg["active"]])
    for r in pool_rows + risen:
        q = quarters[r["code"]]
        r["quarter"] = q and {**q, "score": quarter_score(q["change"]), "text": quarter_text(q)}
    paying = [r for r in pool_rows + risen if fundamental_parts(filings.get(r["code"]))[1] is None]
    industries = fetch_industry_name_map()
    unique = sorted({r["code"] for r in paying})
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        facts = dict(zip(unique, pool.map(lambda c: fetch_valuation_and_sector(c, industries, {}, None), unique)))
    for r in pool_rows + risen:
        r["fundamentals"] = {k: (facts.get(r["code"]) or {}).get(k) for k in ("per", "pbr", "sectorName")}
    track = load_json("data/low52_t0_similarity.json", {}) or {}
    limit = per_limits((track.get("items") or []) + pool_rows + risen)
    for r in pool_rows + risen:
        value_check(r, filings.get(r["code"]), limit)

    # Check trading halts and dangerous filings from the top down, in every method, so all are compared fairly.
    ranked = {k: order(pool_rows, k) for k in VARIANTS}
    cheap = sorted((r for r in risen if r["reason"] is None), key=lambda r: (-r["value"], r["code"]))
    check = sorted({r["code"] for rows in ranked.values() for _, r in rows[:SAFETY_CHECKS]} | {r["code"] for r in cheap[:SAFETY_CHECKS]})
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        safety = dict(zip(check, pool.map(lambda c: check_safety_ondemand(c, now), check)))

    def safe(r):
        info = safety.get(r["code"])
        if info:
            r["warnings"] = info["softWarnings"]
        return bool(info) and info["grade"] != "DROP"
    ranked = {k: [(score, r) for score, r in rows if safe(r)] for k, rows in ranked.items()}
    cheap = [r for r in cheap if safe(r)][:TOP]
    picks = [{**r, "rank": i, "score": score} for i, (score, r) in enumerate(ranked[cfg["active"]][:TOP], 1)]

    book = load_json(COHORTS, {}) or {}
    sessions = track.get("sessions") or []
    if model and sessions and sessions[-1] == today:
        # Only stocks that could have been picked, so the comparison is with a random pick by the same rules.
        eligible = {r["code"]: [r["name"], r["pattern"], r["value"]] for r in pool_rows
                    if r["reason"] is None and (safety.get(r["code"]) or {}).get("grade") != "DROP"}
        cohort = {"universe": eligible, **{k: [r["code"] for _, r in rows[:BOOK_TOP]] for k, rows in ranked.items()}}
        record(book, sessions, {c: r["price"] for c, r in market.items()}, today, cohort)
        save_json(COHORTS, book, indent=None)

    reasons = defaultdict(int)
    for r in pool_rows:
        if r["reason"]:
            reasons[r["reason"]] += 1
    variants = study.get("variants") or {}
    save_json(OUT, {
        "updatedAt": now.strftime("%Y-%m-%d %H:%M:%S KST"), "sourceUpdatedAt": snapshot["updatedAt"], "session": today,
        "active": cfg["active"], "status": (variants.get(cfg["active"]) or {}).get("status") or "저점 비교 분석 전",
        "proposal": study.get("proposal"), "studyUpdatedAt": study.get("updatedAt"),
        "counts": {"risers": len(risers), "highs": len(highs), "cases": len(cases), "lows": len(pool_rows),
                   "undervalued": sum(r["reason"] is None for r in pool_rows)},
        "excluded": dict(reasons), "traits": common_traits(cases, study, [r["quarter"]["change"] for r in risen if r["quarter"]]),
        "picks": picks, "cheapRisers": cheap, "cases": sorted(cases, key=lambda r: (-r["changePct"], r["code"])),
        "variants": variants, "limits": study.get("limits") or [], "newHigh": study.get("newHigh"), "source": study.get("source"), "review": review(book), "cohorts": len(book),
    }, indent=None)
    log.info("cases=%d lows=%d undervalued=%d quarter=%d picks=%d study=%s", len(cases), len(pool_rows),
             sum(r["reason"] is None for r in pool_rows), sum(bool(r["quarter"]) for r in pool_rows), len(picks), bool(model))


if __name__ == "__main__":
    main()
