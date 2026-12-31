"""Quarterly low-turnover Quality-Value + Low-Volatility + Market Regime Cash study.

Pre-registered rules: docs/superpowers/specs/2026-12-31-quality-lowvol-regime-study.md
Research only: nothing here may feed an order or alter live trading settings.
"""
from bisect import bisect_left
from datetime import datetime
import os

import numpy as np

import collect_52w_history as history
from backtest import filed_year
from quant_common import get_logger, load_env, load_json, save_json
from quant_execution_core import KST, compute_net_return_pct, is_upper_limit_locked
from riser_lows_study import EARLY_UNTIL, HOLD, REPORTS, Reports, is_open, settle, traded_value

OUT = "data/quality_lowvol_study.json"
SCORECARD = "data/paper_scorecard.json"
MIN_VALUE_KRW = 1_000_000_000
MAX_PICKS = 20
TOP_SHARE = 0.20
MA_PERIOD = 120
VOL_WINDOW = 60
DRAWS = 10000
P_THRESHOLD = 0.0125  # 0.05 / 4 fixed variants
log = get_logger("quality_lowvol_study")


def volatility_60d(series, idx):
    """Mean daily high-low range (%) over the 60 sessions ending at idx, using no future bars."""
    if idx < VOL_WINDOW - 1:
        return None
    c = series.c[idx - VOL_WINDOW + 1:idx + 1]
    h = series.h[idx - VOL_WINDOW + 1:idx + 1]
    l = series.l[idx - VOL_WINDOW + 1:idx + 1]
    if np.any(c <= 0):
        return None
    return float(np.mean((h - l) / c * 100.0))


def market_regime_weight(index_closes, idx, ma_period=MA_PERIOD, bear_weight=0.0):
    """Return 1.0 when index close >= MA(ma_period), else bear_weight. Uses only bars <= idx."""
    if idx < ma_period - 1 or idx >= len(index_closes):
        return 1.0
    win = index_closes[idx - ma_period + 1:idx + 1]
    ma = float(np.mean(win))
    return 1.0 if float(index_closes[idx]) >= ma else float(bear_weight)


def quality_value_metrics(accounts, cap_krw, vol60_pct):
    """Return dict of quality/value/low-vol metrics or None if stock fails safety/quality filters."""
    if not isinstance(accounts, dict) or cap_krw is None or cap_krw <= 0 or vol60_pct is None or vol60_pct <= 0:
        return None
    rev = accounts.get("revenue")
    op = accounts.get("operatingIncome")
    eq = accounts.get("equity")
    liab = accounts.get("liabilities")
    if any(v is None for v in (rev, op, eq, liab)) or rev <= 0 or op <= 0 or eq <= 0 or liab < 0:
        return None
    if (liab / eq) * 100.0 > 200.0:
        return None
    ocf = accounts.get("operatingCash")
    if ocf is not None and ocf <= 0:
        return None
    assets = eq + liab
    if assets <= 0:
        return None
    return {
        "opToAssets": float(op / assets),
        "invPb": float(eq / cap_krw),
        "invCapOp": float(op / cap_krw),
        "invVol": float(1.0 / vol60_pct),
    }


def _rank_pct(values):
    """Average-rank percentile in [0, 1] (higher is better), deterministic on ties."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks / (n - 1)


def select_qv_lowvol(candidates):
    """Rank passing candidates by equal-weight Profitability + Value + Low-Volatility."""
    if not candidates:
        return []
    r_prof = _rank_pct([c["qv"]["opToAssets"] for c in candidates])
    r_val = 0.5 * (_rank_pct([c["qv"]["invPb"] for c in candidates]) + _rank_pct([c["qv"]["invCapOp"] for c in candidates]))
    r_vol = _rank_pct([c["qv"]["invVol"] for c in candidates])
    scores = (r_prof + r_val + r_vol) / 3.0
    order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), candidates[i]["code"]))
    take = max(1, min(MAX_PICKS, int(round(len(candidates) * TOP_SHARE))))
    return [candidates[i] for i in order[:take]]


def _portfolio_stats(quarter_rows):
    """Compute compounded MDD, worst quarter, average net return, and period breakdown."""
    if not quarter_rows:
        return {"quarters": 0, "avgNetPct": None, "worstQuarterPct": None, "mddPct": None, "winQuarters": 0}
    rets = np.array([r["net"] for r in quarter_rows], dtype=float)
    eq, peak, mdd = 1.0, 1.0, 0.0
    for r in rets:
        eq *= max(0.01, 1.0 + r / 100.0)
        peak = max(peak, eq)
        mdd = min(mdd, (eq - peak) / peak * 100.0)
    return {
        "quarters": int(len(rets)),
        "avgNetPct": round(float(rets.mean()), 2),
        "worstQuarterPct": round(float(rets.min()), 2),
        "mddPct": round(float(mdd), 2),
        "winQuarters": int((rets > 0).sum()),
    }


def _sign_flip_pvalue(diffs, draws=DRAWS):
    """Cluster-safe one-sided sign-flip permutation p-value across quarterly excess returns."""
    arr = np.asarray(diffs, dtype=float)
    if len(arr) < 4:
        return None
    obs = float(arr.mean())
    rng = np.random.default_rng(20261231)
    signs = rng.choice([-1.0, 1.0], size=(draws, len(arr)))
    return round(float(((signs * arr).mean(axis=1) >= obs).mean()), 4)


def _split_periods(rows):
    early = [r for r in rows if r["day"] <= EARLY_UNTIL]
    late = [r for r in rows if r["day"] > EARLY_UNTIL]
    return {"early": _portfolio_stats(early), "late": _portfolio_stats(late)}


def run_quarterly_study(stocks, index_by_mkt, accounts, hold=HOLD, min_value_krw=MIN_VALUE_KRW):
    """Run non-overlapping 60-session quarterly rebalances across open periods only."""
    days = sorted(index_by_mkt["KOSPI"])
    day_to_idx = {d: i for i, d in enumerate(days)}
    idx_closes = {m: np.array([index_by_mkt[m][d] for d in days], dtype=float) for m in ("KOSPI", "KOSDAQ")}

    # Pre-index each stock's date -> array position for fast lookup
    stock_pos = {code: {d: i for i, d in enumerate(st["series"].d)} for code, st in stocks.items()}

    rebalance_days = []
    pos = max(MA_PERIOD, VOL_WINDOW)
    while pos + hold + 1 < len(days):
        day = days[pos]
        if is_open(day):
            rebalance_days.append(day)
            pos += hold
        else:
            pos += 1

    series_rows = {k: [] for k in ("pool_equal", "quality_value_lowvol", "lowvol_only", "qv_lowvol_cash50", "qv_lowvol_cash100")}

    for day in rebalance_days:
        idx_i = day_to_idx[day]
        w50 = {m: market_regime_weight(idx_closes[m], idx_i, MA_PERIOD, 0.5) for m in ("KOSPI", "KOSDAQ")}
        w0 = {m: market_regime_weight(idx_closes[m], idx_i, MA_PERIOD, 0.0) for m in ("KOSPI", "KOSDAQ")}
        year = filed_year(f"{day[:4]}.{day[4:6]}.{day[6:]}")

        pool = []
        for code, st in stocks.items():
            p = stock_pos[code].get(day)
            s = st["series"]
            if p is None or p < VOL_WINDOW or s.v[p] <= 0 or traded_value(s, p) < min_value_krw:
                continue
            entry = next((i for i in range(p + 1, len(s.c)) if s.v[i] > 0), None)
            if entry is None or is_upper_limit_locked(s.c[p], s.c[entry], s.l[entry]):
                continue
            sold = settle(s, entry, days)
            if sold is None:
                continue
            sale, _ = sold
            vol60 = volatility_60d(s, p)
            if vol60 is None:
                continue
            net = compute_net_return_pct(s.c[entry], s.c[sale])
            cap = float(st["cap"][p]) if st.get("cap") is not None and p < len(st["cap"]) else None
            qv = quality_value_metrics(accounts.get(f"{code}:{year}"), cap, vol60)
            pool.append({"code": code, "market": st["market"], "net": float(net), "vol60": vol60, "qv": qv})

        if len(pool) < 10:
            continue
        pool_net = float(np.mean([c["net"] for c in pool]))
        series_rows["pool_equal"].append({"day": day, "net": pool_net})

        # Low-vol only
        lv_sorted = sorted(pool, key=lambda c: (c["vol60"], c["code"]))
        lv_picks = lv_sorted[:max(1, min(MAX_PICKS, int(round(len(pool) * TOP_SHARE))))]
        series_rows["lowvol_only"].append({"day": day, "net": float(np.mean([c["net"] for c in lv_picks])), "excess": float(np.mean([c["net"] for c in lv_picks])) - pool_net})

        # Quality-Value + Low-Vol (and regime-adjusted variants)
        qv_pool = [c for c in pool if c["qv"] is not None]
        if len(qv_pool) >= 5:
            qv_picks = select_qv_lowvol(qv_pool)
            qv_net = float(np.mean([c["net"] for c in qv_picks]))
            qv_c50 = float(np.mean([c["net"] * w50[c["market"]] for c in qv_picks]))
            qv_c100 = float(np.mean([c["net"] * w0[c["market"]] for c in qv_picks]))
            series_rows["quality_value_lowvol"].append({"day": day, "net": qv_net, "excess": qv_net - pool_net})
            series_rows["qv_lowvol_cash50"].append({"day": day, "net": qv_c50, "excess": qv_c50 - pool_net})
            series_rows["qv_lowvol_cash100"].append({"day": day, "net": qv_c100, "excess": qv_c100 - pool_net})

    def judge_alpha(rows):
        stats = _portfolio_stats(rows)
        periods = _split_periods(rows)
        diffs = [r["excess"] for r in rows]
        pval = _sign_flip_pvalue(diffs)
        e_ex = [r["excess"] for r in rows if r["day"] <= EARLY_UNTIL]
        l_ex = [r["excess"] for r in rows if r["day"] > EARLY_UNTIL]
        both_pos = bool(e_ex and l_ex and np.mean(e_ex) > 0 and np.mean(l_ex) > 0)
        passed = bool(stats["avgNetPct"] is not None and stats["avgNetPct"] > 0 and pval is not None and pval < P_THRESHOLD and both_pos)
        return {
            **stats,
            "avgExcessPct": round(float(np.mean(diffs)), 2) if diffs else None,
            "pValue": pval,
            "bothPeriodsPositive": both_pos,
            "periods": periods,
            "status": "우위 있음" if passed else "우위 확인 안 됨",
        }

    base_qv = judge_alpha(series_rows["quality_value_lowvol"])

    def judge_regime(rows):
        res = judge_alpha(rows)
        mdd_ok = res["mddPct"] is not None and base_qv["mddPct"] is not None and res["mddPct"] > base_qv["mddPct"]
        worst_ok = res["worstQuarterPct"] is not None and base_qv["worstQuarterPct"] is not None and res["worstQuarterPct"] > base_qv["worstQuarterPct"]
        e_mdd_ok = (res["periods"]["early"]["mddPct"] or -999) >= (base_qv["periods"]["early"]["mddPct"] or -999)
        l_mdd_ok = (res["periods"]["late"]["mddPct"] or -999) >= (base_qv["periods"]["late"]["mddPct"] or -999)
        res["tailDefenseStatus"] = "하방 방어 확인" if (mdd_ok and worst_ok and e_mdd_ok and l_mdd_ok) else "하방 방어 미확인"
        return res

    return {
        "holdSessions": hold,
        "rebalanceCount": len(series_rows["pool_equal"]),
        "from": days[bisect_left(days, rebalance_days[0])] if rebalance_days else None,
        "to": rebalance_days[-1] if rebalance_days else None,
        "poolEqual": {**_portfolio_stats(series_rows["pool_equal"]), "periods": _split_periods(series_rows["pool_equal"])},
        "strategies": {
            "quality_value_lowvol": base_qv,
            "lowvol_only": judge_alpha(series_rows["lowvol_only"]),
            "qv_lowvol_cash50": judge_regime(series_rows["qv_lowvol_cash50"]),
            "qv_lowvol_cash100": judge_regime(series_rows["qv_lowvol_cash100"]),
        },
        "holdoutSealed": True,
    }


def evaluate_promotion_readiness(study_result, scorecard):
    """Direction 3 mechanical live-promotion gate. Never alters live config automatically."""
    unmet = []
    strategies = (study_result or {}).get("strategies") or {}
    any_passed = any(v.get("status") == "우위 있음" for v in strategies.values())
    if not any_passed:
        unmet.append("연구 전략 중 통계적 우위(p<0.0125 · 전후반기 일치) 통과 항목 없음")
    if (study_result or {}).get("holdoutSealed", True):
        unmet.append("2023~2024 봉인 검증 구간 미개봉")

    sc = scorecard or {}
    verdict = sc.get("verdict")
    summary = sc.get("summary") or {}
    criteria = sc.get("criteria") or {"minMonths": 6, "minTrades": 50, "maxDrawdownPct": -10.0}
    if verdict != "PASS":
        trades = summary.get("trades") or 0
        unmet.append(f"모의투자 성적표 미통과 (청산 {trades}/{criteria.get('minTrades', 50)}건, 최소 {criteria.get('minMonths', 6)}개월 필요)")

    return {
        "readyForLiveReview": len(unmet) == 0,
        "autoSwitchAllowed": False,
        "unmetGates": unmet,
    }


def main():
    load_env()
    import public_prices

    index_rows = {m: history.fetch_fchart_ohlcv(m, count=2500)[0] for m in ("KOSPI", "KOSDAQ")}
    history.close_all_sessions()
    if not all(index_rows.values()):
        raise SystemExit("Index series unavailable. Previous study kept.")
    index_by_mkt = {m: {r["date"].replace(".", ""): float(r["close"]) for r in rows} for m, rows in index_rows.items()}
    days = public_prices.stored_days([d for d in sorted(index_by_mkt["KOSPI"]) if d >= public_prices.FIRST_DAY])
    common_days = [d for d in days if d in index_by_mkt["KOSPI"] and d in index_by_mkt["KOSDAQ"]]
    index_by_mkt = {m: {d: index_by_mkt[m][d] for d in common_days} for m in ("KOSPI", "KOSDAQ")}
    stocks = public_prices.load(common_days)

    reports = Reports(REPORTS, os.environ.get("OPENDART_API_KEY", ""), retry_days=30)
    accounts = {}
    for code in stocks:
        for year in range(2019, 2027):
            acc = reports.annual(code, year)
            if acc:
                accounts[f"{code}:{year}"] = acc

    result = run_quarterly_study(stocks, index_by_mkt, accounts)
    gate = evaluate_promotion_readiness(result, load_json(SCORECARD, {}))
    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "status": "ok",
        **result,
        "promotionGate": gate,
    }
    save_json(OUT, payload)
    log.info("rebalances=%d readyForLive=%s", result["rebalanceCount"], gate["readyForLiveReview"])
    for name, v in result["strategies"].items():
        log.info("%s: %s | avg=%s%% excess=%s%% p=%s mdd=%s%% worst=%s%% tail=%s",
                 name, v["status"], v["avgNetPct"], v["avgExcessPct"], v["pValue"], v["mddPct"], v["worstQuarterPct"], v.get("tailDefenseStatus"))


if __name__ == "__main__":
    main()
