"""Quarterly low-turnover Quality-Value + Low-Volatility + Market Regime Cash study.

Pre-registered rules: docs/superpowers/specs/2026-12-31-quality-lowvol-regime-study.md
Research only: nothing here may feed an order or alter live trading settings.
"""
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime
import os
import zipfile
from xml.etree import ElementTree

import numpy as np
import requests

import collect_52w_history as history
from backtest import filed_year
from quant_common import get_logger, load_env, save_json
from quant_execution_core import KST, compute_net_return_pct, is_upper_limit_locked
from riser_lows_study import EARLY_UNTIL, HOLD, REPORTS, Reports, is_open, settle, traded_value

OUT = "data/quality_lowvol_study.json"
BUFFER_END = "20230331"  # last buffer day before sealed holdout (2023-04-01 .. 2024-09-30)
MIN_VALUE_KRW = 1_000_000_000
MAX_PICKS = 20
TOP_SHARE = 0.20
MA_PERIOD = 120
VOL_WINDOW = 60
MIN_TRADED_DAYS = 45
DART_BUDGET_SEC = 18 * 60
DRAWS = 10000
P_THRESHOLD = 0.0125  # 0.05 / 4 fixed variants
DART_ERRORS = (requests.RequestException, RuntimeError, ValueError, zipfile.BadZipFile, ElementTree.ParseError)
log = get_logger("quality_lowvol_study")


def volatility_60d(series, idx):
    """Mean daily high-low range (%) over traded days in the 60 sessions ending at idx.
    Requires at least MIN_TRADED_DAYS traded sessions so halted stocks never masquerade as low-volatility.
    """
    if idx < VOL_WINDOW - 1:
        return None
    c = series.c[idx - VOL_WINDOW + 1:idx + 1]
    h = series.h[idx - VOL_WINDOW + 1:idx + 1]
    l = series.l[idx - VOL_WINDOW + 1:idx + 1]
    v = series.v[idx - VOL_WINDOW + 1:idx + 1]
    traded = (v > 0) & (c > 0)
    if int(traded.sum()) < MIN_TRADED_DAYS:
        return None
    return float(np.mean((h[traded] - l[traded]) / c[traded] * 100.0))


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


def _quarter_end_mdd(rets):
    eq, peak, mdd = 1.0, 1.0, 0.0
    for r in rets:
        eq *= max(0.01, 1.0 + float(r) / 100.0)
        peak = max(peak, eq)
        mdd = min(mdd, (eq - peak) / peak * 100.0)
    return float(mdd)


def _portfolio_stats(quarter_rows):
    """Compute compounded quarter-end MDD, worst quarter, average net return, and win count."""
    if not quarter_rows:
        return {"quarters": 0, "avgNetPct": None, "worstQuarterPct": None, "quarterEndMddPct": None, "winQuarters": 0}
    rets = np.array([r["net"] for r in quarter_rows], dtype=float)
    return {
        "quarters": int(len(rets)),
        "avgNetPct": round(float(rets.mean()), 2),
        "worstQuarterPct": round(float(rets.min()), 2),
        "quarterEndMddPct": round(_quarter_end_mdd(rets), 2),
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


def _regime_returns(rows, weights_seq):
    """Exact quarter returns using per-market contributions and (KOSPI, KOSDAQ) weight pairs."""
    return np.array([
        r["contrib"]["KOSPI"] * w["KOSPI"] + r["contrib"]["KOSDAQ"] * w["KOSDAQ"]
        for r, w in zip(rows, weights_seq)
    ], dtype=float)


def _regime_mdd_pvalue(rows, draws=DRAWS):
    """One-sided permutation p-value: shuffle (KOSPI, KOSDAQ) weight pairs across quarters with exact report formula."""
    if len(rows) < 4:
        return None
    weights = [r["weights"] for r in rows]
    wk = np.array([w["KOSPI"] for w in weights], dtype=float)
    wq = np.array([w["KOSDAQ"] for w in weights], dtype=float)
    if np.std(wk) <= 1e-9 and np.std(wq) <= 1e-9:
        return None
    ck = np.array([r["contrib"]["KOSPI"] for r in rows], dtype=float)
    cq = np.array([r["contrib"]["KOSDAQ"] for r in rows], dtype=float)
    obs_mdd = _quarter_end_mdd(ck * wk + cq * wq)
    rng = np.random.default_rng(20261231)
    better = 0
    for _ in range(draws):
        perm = rng.permutation(len(rows))
        if _quarter_end_mdd(ck * wk[perm] + cq * wq[perm]) >= obs_mdd - 1e-9:
            better += 1
    return round(better / draws, 4)


def _split_periods(rows):
    early = [r for r in rows if r["day"] <= EARLY_UNTIL]
    late = [r for r in rows if r["day"] > EARLY_UNTIL]
    return {"early": _portfolio_stats(early), "late": _portfolio_stats(late)}


def rebalance_schedule(days, hold=HOLD):
    out, pos = [], max(MA_PERIOD, VOL_WINDOW)
    while pos + hold + 1 < len(days):
        day = days[pos]
        if is_open(day):
            out.append(day)
            pos += hold
        else:
            pos += 1
    return out


def _settle_open_only(series, entry, days):
    """Settle a position without ever reading prices inside the sealed holdout (2023-04-01 .. 2024-09-30)."""
    sold = settle(series, entry, days)
    if sold is None:
        return None
    sale, exit_day = sold
    if series.d[entry] <= BUFFER_END and series.d[sale] > BUFFER_END:
        # Stock bought before holdout was halted past BUFFER_END (into or across sealed holdout):
        # settle at the last traded close on or before BUFFER_END so no sealed-holdout price is read.
        valid = [i for i in range(entry, len(series.c)) if series.d[i] <= BUFFER_END and series.v[i] > 0]
        if not valid:
            return None
        return valid[-1], series.d[valid[-1]]
    return sale, exit_day


def collect_pools(stocks, days, hold=HOLD, min_value_krw=MIN_VALUE_KRW):
    """Build per-rebalance liquidity- and trading-day-filtered stock pools (no financials yet)."""
    day_to_idx = {d: i for i, d in enumerate(days)}
    stock_pos = {code: {d: i for i, d in enumerate(st["series"].d)} for code, st in stocks.items()}
    rebalance_days = rebalance_schedule(days, hold=hold)
    pools = []
    for day in rebalance_days:
        day_i = day_to_idx[day]
        if day_i + 1 >= len(days):
            continue
        next_day = days[day_i + 1]
        year = filed_year(f"{day[:4]}.{day[4:6]}.{day[6:]}")
        pool = []
        for code, st in stocks.items():
            p = stock_pos[code].get(day)
            s = st["series"]
            if p is None or p < VOL_WINDOW or s.v[p] <= 0 or traded_value(s, p) < min_value_krw:
                continue
            # Strictly t+1 market day fill: if halted or missing on t+1, skip rather than waiting into sealed holdout.
            entry = stock_pos[code].get(next_day)
            if entry is None or s.v[entry] <= 0 or s.c[entry] <= 0:
                continue
            if is_upper_limit_locked(s.c[p], s.c[entry], s.l[entry]):
                continue
            sold = _settle_open_only(s, entry, days)
            if sold is None:
                continue
            sale, _ = sold
            vol60 = volatility_60d(s, p)
            if vol60 is None:
                continue
            net = compute_net_return_pct(s.c[entry], s.c[sale])
            cap = float(st["cap"][p]) if st.get("cap") is not None and p < len(st["cap"]) else None
            pool.append({"code": code, "market": st["market"], "net": float(net), "vol60": vol60, "cap": cap})
        if len(pool) >= 10:
            pools.append((day, year, pool))
    return rebalance_days, pools


def run_quarterly_study(stocks, index_by_mkt, accounts, hold=HOLD, min_value_krw=MIN_VALUE_KRW, missing_corp_codes=None):
    """Run non-overlapping 60-session quarterly rebalances across open periods only."""
    days = sorted(index_by_mkt["KOSPI"])
    day_to_idx = {d: i for i, d in enumerate(days)}
    idx_closes = {m: np.array([index_by_mkt[m][d] for d in days], dtype=float) for m in ("KOSPI", "KOSDAQ")}
    rebalance_days, pools = collect_pools(stocks, days, hold=hold, min_value_krw=min_value_krw)
    missing_set = set(missing_corp_codes or ())

    series_rows = {k: [] for k in ("pool_equal", "quality_value_lowvol", "lowvol_only", "qv_lowvol_cash50", "qv_lowvol_cash100")}
    coverage_rows = []

    for day, year, raw_pool in pools:
        idx_i = day_to_idx[day]
        w50 = {m: market_regime_weight(idx_closes[m], idx_i, MA_PERIOD, 0.5) for m in ("KOSPI", "KOSDAQ")}
        w0 = {m: market_regime_weight(idx_closes[m], idx_i, MA_PERIOD, 0.0) for m in ("KOSPI", "KOSDAQ")}

        pool = [{**c, "qv": quality_value_metrics(accounts.get(f"{c['code']}:{year}"), c["cap"], c["vol60"])} for c in raw_pool]
        with_fin = sum(1 for c in raw_pool if f"{c['code']}:{year}" in accounts)
        no_corp = sum(1 for c in raw_pool if c["code"] in missing_set)
        coverage_rows.append({"day": day, "pool": len(raw_pool), "withFinancials": with_fin, "missingCorpCode": no_corp})

        pool_net = float(np.mean([c["net"] for c in pool]))
        series_rows["pool_equal"].append({"day": day, "net": pool_net})

        lv_sorted = sorted(pool, key=lambda c: (c["vol60"], c["code"]))
        lv_picks = lv_sorted[:max(1, min(MAX_PICKS, int(round(len(pool) * TOP_SHARE))))]
        lv_net = float(np.mean([c["net"] for c in lv_picks]))
        series_rows["lowvol_only"].append({"day": day, "net": lv_net, "excess": lv_net - pool_net})

        qv_pool = [c for c in pool if c["qv"] is not None]
        if len(qv_pool) >= 5:
            qv_picks = select_qv_lowvol(qv_pool)
            n_picks = len(qv_picks)
            contrib = {
                "KOSPI": float(sum(c["net"] for c in qv_picks if c["market"] == "KOSPI") / n_picks),
                "KOSDAQ": float(sum(c["net"] for c in qv_picks if c["market"] == "KOSDAQ") / n_picks),
            }
            qv_net = contrib["KOSPI"] + contrib["KOSDAQ"]
            qv_c50 = contrib["KOSPI"] * w50["KOSPI"] + contrib["KOSDAQ"] * w50["KOSDAQ"]
            qv_c100 = contrib["KOSPI"] * w0["KOSPI"] + contrib["KOSDAQ"] * w0["KOSDAQ"]
            series_rows["quality_value_lowvol"].append({"day": day, "net": qv_net, "excess": qv_net - pool_net})
            series_rows["qv_lowvol_cash50"].append({"day": day, "net": qv_c50, "contrib": contrib, "weights": dict(w50), "excess": qv_c50 - pool_net})
            series_rows["qv_lowvol_cash100"].append({"day": day, "net": qv_c100, "contrib": contrib, "weights": dict(w0), "excess": qv_c100 - pool_net})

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

    def judge_regime(rows):
        stats = _portfolio_stats(rows)
        periods = _split_periods(rows)
        diffs = [r["excess"] for r in rows]
        if not rows:
            return {
                **stats,
                "avgExcessPct": None,
                "periods": periods,
                "avgWeights": None,
                "constWeight": _portfolio_stats([]),
                "mddPValue": None,
                "tailDefenseStatus": "하방 방어 미확인",
            }
        avg_w = {
            "KOSPI": float(np.mean([r["weights"]["KOSPI"] for r in rows])),
            "KOSDAQ": float(np.mean([r["weights"]["KOSDAQ"] for r in rows])),
        }
        const_nets = _regime_returns(rows, [avg_w] * len(rows))
        const_rows = [{"day": r["day"], "net": float(cn)} for r, cn in zip(rows, const_nets)]
        const_stats = _portfolio_stats(const_rows)
        const_periods = _split_periods(const_rows)
        mdd_pval = _regime_mdd_pvalue(rows)

        mdd_ok = stats["quarterEndMddPct"] is not None and const_stats["quarterEndMddPct"] is not None and stats["quarterEndMddPct"] > const_stats["quarterEndMddPct"]
        worst_ok = stats["worstQuarterPct"] is not None and const_stats["worstQuarterPct"] is not None and stats["worstQuarterPct"] > const_stats["worstQuarterPct"]
        e_mdd, ce_mdd = periods["early"]["quarterEndMddPct"], const_periods["early"]["quarterEndMddPct"]
        l_mdd, cl_mdd = periods["late"]["quarterEndMddPct"], const_periods["late"]["quarterEndMddPct"]
        e_ok = e_mdd is not None and ce_mdd is not None and e_mdd >= ce_mdd
        l_ok = l_mdd is not None and cl_mdd is not None and l_mdd >= cl_mdd
        p_ok = mdd_pval is not None and mdd_pval < P_THRESHOLD

        return {
            **stats,
            "avgExcessPct": round(float(np.mean(diffs)), 2) if diffs else None,
            "periods": periods,
            "avgWeights": {m: round(v, 3) for m, v in avg_w.items()},
            "constWeight": {**const_stats, "periods": const_periods},
            "mddPValue": mdd_pval,
            "tailDefenseStatus": "하방 방어 확인" if (mdd_ok and worst_ok and e_ok and l_ok and p_ok) else "하방 방어 미확인",
        }

    return {
        "holdSessions": hold,
        "rebalanceCount": len(series_rows["pool_equal"]),
        "from": days[bisect_left(days, rebalance_days[0])] if rebalance_days else None,
        "to": rebalance_days[-1] if rebalance_days else None,
        "coverage": {
            "quarters": coverage_rows,
            "uniqueMissingCorpCodes": len(missing_set),
        },
        "poolEqual": {**_portfolio_stats(series_rows["pool_equal"]), "periods": _split_periods(series_rows["pool_equal"])},
        "strategies": {
            "quality_value_lowvol": judge_alpha(series_rows["quality_value_lowvol"]),
            "lowvol_only": judge_alpha(series_rows["lowvol_only"]),
            "qv_lowvol_cash50": judge_regime(series_rows["qv_lowvol_cash50"]),
            "qv_lowvol_cash100": judge_regime(series_rows["qv_lowvol_cash100"]),
        },
        "holdoutSealed": True,
    }


def fetch_all_pool_accounts(pools, key, reports_path=REPORTS, budget_sec=DART_BUDGET_SEC):
    """Fetch annual DART statements for every stock in every rebalance pool; abort if any remain missing."""
    if not key:
        raise SystemExit("OPENDART_API_KEY is required so every rebalance-pool stock is fetched fairly. Previous study kept.")
    wanted = defaultdict(set)
    all_codes = set()
    for _, year, pool in pools:
        for c in pool:
            wanted[(year, "11011")].add(c["code"])
            all_codes.add(c["code"])
    reports = Reports(reports_path, key, retry_days=30)
    try:
        left = reports.fetch(wanted, budget_sec)
    except DART_ERRORS as exc:
        raise SystemExit(f"DART stopped ({type(exc).__name__}). Previous study kept.") from None
    if left:
        raise SystemExit(f"{left} DART reports still missing. Previous study kept; the next run continues.")
    missing_corp = sorted(c for c in all_codes if c not in reports.corp)
    accounts = {}
    for (year, _), codes in wanted.items():
        for code in codes:
            acc = reports.annual(code, year)
            if acc:
                accounts[f"{code}:{year}"] = acc
    return accounts, missing_corp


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

    _, pools = collect_pools(stocks, common_days)
    accounts, missing_corp = fetch_all_pool_accounts(pools, os.environ.get("OPENDART_API_KEY", ""))
    result = run_quarterly_study(stocks, index_by_mkt, accounts, missing_corp_codes=missing_corp)
    payload = {
        "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
        "status": "ok",
        **result,
    }
    save_json(OUT, payload)
    log.info("rebalances=%d missingCorpCodes=%d", result["rebalanceCount"], len(missing_corp))
    for name, v in result["strategies"].items():
        verdict = v.get("tailDefenseStatus") or v.get("status")
        log.info("%s: %s | avg=%s%% excess=%s%% p=%s qmdd=%s%% worst=%s%% mddP=%s",
                 name, verdict, v["avgNetPct"], v["avgExcessPct"], v.get("pValue"),
                 v["quarterEndMddPct"], v["worstQuarterPct"], v.get("mddPValue"))


if __name__ == "__main__":
    main()
