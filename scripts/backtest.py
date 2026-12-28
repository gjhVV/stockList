"""Backtest of the weighted ranking against random picks from the same candidates. No trade writes.

Each candidate is a point-in-time 52-week low. The score uses data known N sessions after the low, the entry
is the next traded close, and the exit is a fixed number of sessions later, after costs.
Random picks come from the same months, so a rising market helps both sides equally.
"""
import argparse
import gzip
import json
import os
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from xml.etree import ElementTree

import numpy as np
import requests

import low52_value_growth as dart
from collect_52w_history import OUT_RAW_GZ, TARGET_VERSION
from quant_common import get_logger, load_config, load_env, load_json, save_json
from quant_execution_core import KST, compute_net_return_pct
from stock_ranker import fundamental_parts, load_weights, price_flow_parts, weighted_score

OUT_REPORT = "data/backtest_report.json"
FUNDAMENTALS = "data/backtest_fundamentals.json"
MIN_TRADES = 30
DART_WORKERS = 6
DART_MIN_INTERVAL_SEC = 0.08  # at most 750 calls a minute; DART can block a key that calls too fast
log = get_logger("backtest")


def filed_year(day):
    """Latest business year whose annual report was due by this day (due 31 March)."""
    return int(day[:4]) - (1 if int(day[5:7]) >= 4 else 2)


def observe(stock, index, offset, hold):
    """Inputs known at the signal close and the later after-cost return, or None when untradable."""
    rows, sig = stock["rows"], stock["t0Pos"] + offset
    entry = next((i for i in range(sig + 1, len(rows)) if rows[i]["v"] > 0), None)
    if sig < 19 or entry is None or entry + hold >= len(rows):
        return None
    known = rows[:sig + 1]
    last5 = known[-5:]
    volume = sum(r["v"] for r in last5)
    if volume <= 0 or any(r["fq"] is None or r["iq"] is None for r in last5):
        return None
    close = known[-1]["c"]
    ma20 = sum(r["c"] for r in known[-20:]) / 20
    exit_row = rows[entry + hold]
    idx_in, idx_out = index.get(rows[entry]["d"]), index.get(exit_row["d"])
    if not idx_in or not idx_out:
        return None
    net = compute_net_return_pct(rows[entry]["c"], exit_row["c"])
    return {
        "code": stock["code"], "date": known[-1]["d"], "close": close, "net": net,
        "alpha": net - (idx_out / idx_in - 1) * 100,
        "parts": price_flow_parts(
            sum(r["fq"] + r["iq"] for r in last5) / volume * 100,
            (close / ma20 - 1) * 100,
            (close / known[-6]["c"] - 1) * 100,
            (close / rows[stock["t0Pos"]]["c"] - 1) * 100,
        ),
    }


def add_fundamentals(events, accounts, market):
    """Score each event with the annual report already due on its signal day.
    # shortcut: past market cap = today's cap scaled by adjusted price, so later share issues are missed;
    # upgrade when a historical share-count source is available
    """
    for e in events:
        now = market.get(e["code"]) or {}
        filed = accounts.get(f"{e['code']}:{filed_year(e['date'])}")
        if not filed or not now.get("price") or not now.get("marketValue"):
            continue
        cap = now["marketValue"] * 1e8 * e["close"] / now["price"]
        parts, reason = fundamental_parts(dart.score_fundamentals(filed, cap))
        if reason is None:
            e["parts"].update(parts)


def collect_fundamentals(events, api_key, accounts):
    """Fetch annual accounts that are not cached yet. A DART failure keeps what was collected so far."""
    wanted = {(e["code"], filed_year(e["date"])) for e in events}
    missing = sorted((c, y) for c, y in wanted if f"{c}:{y}" not in accounts)
    if not missing or not api_key:
        return
    local, pace, next_call = threading.local(), threading.Lock(), [0.0]

    def fetch(item):
        code, year = item
        if not hasattr(local, "session"):
            local.session = requests.Session()
        rows = []
        for scope in ("CFS", "OFS") if corp.get(code) else ():
            with pace:
                start = max(time.monotonic(), next_call[0])
                next_call[0] = start + DART_MIN_INTERVAL_SEC
            time.sleep(max(0.0, start - time.monotonic()))
            params = {"crtfc_key": api_key, "reprt_code": "11011", "bsns_year": year}
            rows = dart._statements(local.session, params, corp_code=corp[code], fs_div=scope)
            if rows:
                break
        accounts[f"{code}:{year}"] = dart._accounts(rows)

    pool = ThreadPoolExecutor(max_workers=DART_WORKERS)
    try:
        with requests.Session() as session:
            corp = dart._corporations(session, api_key)
        for _ in pool.map(fetch, missing):
            pass
    except (requests.RequestException, RuntimeError, ValueError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
        # The message is left out because request URLs carry the API key.
        log.warning("DART stopped (%s); continuing with %d cached reports", type(exc).__name__, len(accounts))
    finally:
        pool.shutdown(cancel_futures=True)


def summarize(events):
    net = np.array([e["net"] for e in events])
    losses = -net[net < 0].sum()
    return {
        "trades": len(net), "avgNetPct": round(float(net.mean()), 2), "medianNetPct": round(float(np.median(net)), 2),
        "winRatePct": round(float((net > 0).mean() * 100), 1),
        "avgAlphaPct": round(float(np.mean([e["alpha"] for e in events])), 2),
        "profitFactor": round(float(net[net > 0].sum() / losses), 2) if losses > 0 else None,
        "worstPct": round(float(net.min()), 2),
    }


def compare(events, weights, cfg, tests=1):
    """Top scores of each month against random picks of the same size from the same months."""
    months = defaultdict(list)
    for e in events:
        if all(k in e["parts"] for k in weights):
            months[e["date"][:7]].append(e)
    months = {m: v for m, v in months.items() if len(v) >= cfg["min_month_events"]}
    if not months:
        return {"status": "표본 부족", "trades": 0}

    rng = np.random.default_rng(0)
    picked, pool = [], []
    random_total, wins = np.zeros(cfg["random_draws"]), 0
    for _, group in sorted(months.items()):
        k = max(1, round(len(group) * cfg["top_pct"] / 100))
        top = sorted(group, key=lambda e: (-weighted_score(e["parts"], weights), e["code"]))[:k]
        net = np.array([e["net"] for e in group])
        order = rng.random((cfg["random_draws"], len(group))).argsort(axis=1)[:, :k]
        random_total += net[order].sum(axis=1)
        wins += np.mean([e["net"] for e in top]) > net.mean()
        picked += top
        pool += group
    random_avg = random_total / len(picked)
    result = summarize(picked)
    actual = np.mean([e["net"] for e in picked])
    p = float((1 + (random_avg >= actual - 1e-9).sum()) / (len(random_avg) + 1))
    result.update(
        candidates=len(pool), months=len(months), monthsAheadOfPool=int(wins),
        randomAvgNetPct=round(float(random_avg.mean()), 2),
        excessPct=round(float(actual - random_avg.mean()), 2), pValue=round(p, 4),
    )
    # Several rankings are tried on one sample, so each one has to clear a stricter bar.
    if len(picked) < MIN_TRADES:
        result["status"] = "표본 부족"
    elif p < 0.05 / tests and actual > 0:
        result["status"] = "무작위보다 우위"
    else:
        result["status"] = "우위 확인 안 됨"
    return result


def run(raw, accounts, market, api_key=""):
    cfg, weights = load_config()["backtest"], load_weights()
    index = {m: {x["d"]: x["c"] for x in rows} for m, rows in raw["indexSeries"].items()}
    events = [observe(s, index.get(s["market"], {}), cfg["signal_offset_days"], cfg["hold_days"]) for s in raw["stocks"]]
    events = [e for e in events if e]
    collect_fundamentals(events, api_key, accounts)
    add_fundamentals(events, accounts, market)
    strategies = {
        "weighted": weights,
        "fundamentals": {k: weights[k] for k in ("growth", "value", "quality")},
        "priceFlow": {k: weights[k] for k in ("flow", "rebound")},
    }
    strategies = {name: w for name, w in strategies.items() if sum(w.values()) > 0}
    return {
        "status": "ok", "settings": cfg, "weights": weights, "events": len(events),
        "withFundamentals": sum("growth" in e["parts"] for e in events),
        "from": min((e["date"] for e in events), default=None), "to": max((e["date"] for e in events), default=None),
        "strategies": {name: compare(events, w, cfg, len(strategies)) for name, w in strategies.items()},
        "limits": ["현재 상장 종목만 포함해 상장폐지 손실이 빠져 있음",
                   "과거 시가총액은 현재 주식 수로 추정", "정정된 사업보고서는 최초 공시와 다를 수 있음"],
    }


def main():
    load_env()
    now = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    raw = {}
    if os.path.exists(OUT_RAW_GZ):
        with gzip.open(OUT_RAW_GZ, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    if raw.get("targetVersion") != TARGET_VERSION:
        # Old samples picked their lows with hindsight, so any result from them would be inflated.
        report = {"status": "needs_new_data", "strategies": {}}
        log.warning("history was collected with the old hindsight rule; run the training data refresh first")
    else:
        accounts = load_json(FUNDAMENTALS, {})
        market = {r["code"]: r for r in (load_json("data/latest_flow.json", {}).get("stocks") or [])}
        report = run(raw, accounts, market, os.environ.get("OPENDART_API_KEY", ""))
        save_json(FUNDAMENTALS, accounts, indent=None)
    save_json(OUT_REPORT, {"updatedAt": now, **report})
    for name, s in report["strategies"].items():
        log.info("%s: %s | %s", name, s["status"], {k: s.get(k) for k in ("trades", "avgNetPct", "randomAvgNetPct", "pValue")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
