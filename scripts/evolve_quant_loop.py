import gzip
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

KST = timezone(datetime.utcnow().tzinfo or timezone.utc) if False else timezone(
    __import__("datetime").timedelta(hours=9)
)

SIM_JSON = "data/low52_t0_similarity.json"
PULLBACK_JSON = "data/high52_pullback.json"
DEEP_FLOW_JSON = "data/deep_flow_picks.json"
RAW_52W_GZ = "data/raw_52w_daily.json.gz"
LEDGER_JSON = "data/t0_sim_ledger.json"
LEGACY_LEDGER_JSON = "data/signal_ledger.json"
OUT_REPORT = "data/evolution_report.json"

MAX_HOLD_TRADING_DAYS = 20
STOP_LOSS_PCT = -7.0
TRAIL_ACTIVATE_PCT = 12.0
TRAIL_PULLBACK_PCT = -5.0
T0_BREAK_BUFFER = 0.99
MA60_BREAK_BUFFER = 0.99
ROUND_TRIP_COST_PCT = 0.35
MIN_ENTRY_VAL_EOK = 10.0
MAX_KOSDAQ_PER_TRACK_PER_DAY = 2

TRACKS = ("CHAMPION_SIM", "CHALLENGER_HYBRID", "TRACK_B_PULLBACK")

REGIME_QUOTAS = {
    "RISK_ON": {"CHAMPION_SIM": 3, "CHALLENGER_HYBRID": 2, "TRACK_B_PULLBACK": 3},
    "NEUTRAL": {"CHAMPION_SIM": 3, "CHALLENGER_HYBRID": 3, "TRACK_B_PULLBACK": 2},
    "RISK_OFF": {"CHAMPION_SIM": 0, "CHALLENGER_HYBRID": 0, "TRACK_B_PULLBACK": 0},
}

FCHART_ROW_RE = re.compile(r'data="(\d{8})\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^"]+)"')


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else default
    except (OSError, json.JSONDecodeError):
        return default


def load_t0_ledger(now_str):
    if os.path.exists(LEDGER_JSON):
        data = load_json(LEDGER_JSON, {"updatedAt": now_str, "positions": []})
        if not isinstance(data.get("positions"), list):
            data["positions"] = []
        return data, False

    legacy = load_json(LEGACY_LEDGER_JSON, {})
    legacy_pos = legacy.get("positions") if isinstance(legacy, dict) else None
    if isinstance(legacy_pos, list) and legacy_pos:
        return {
            "updatedAt": now_str,
            "migratedFrom": LEGACY_LEDGER_JSON,
            "positions": legacy_pos,
        }, True

    return {"updatedAt": now_str, "positions": []}, False


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    m = n // 2
    return float(s[m]) if n % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def fetch_ohlcv(symbol, count=60):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count={count}&requestType=0"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if res.status_code != 200:
            return []
        rows = []
        for m in FCHART_ROW_RE.finditer(res.text):
            d8, o_s, h_s, l_s, c_s, v_s = m.groups()
            c = float(c_s)
            if c <= 0:
                continue
            rows.append({
                "d": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
                "o": float(o_s),
                "h": float(h_s),
                "l": float(l_s),
                "c": c,
                "v": max(0, int(float(v_s))),
            })
        rows.sort(key=lambda x: x["d"])
        return rows
    except Exception:
        return []


def check_market_regime():
    fallback_raw = None
    regime = {}
    detail = {}
    idx_maps = {}

    for mkt in ("KOSPI", "KOSDAQ"):
        rows = fetch_ohlcv(mkt, count=80)
        source = "fchart_live"

        if len(rows) < 20 and os.path.exists(RAW_52W_GZ):
            if fallback_raw is None:
                try:
                    with gzip.open(RAW_52W_GZ, "rt", encoding="utf-8") as f:
                        fallback_raw = json.load(f)
                except Exception:
                    fallback_raw = {}
            raw_rows = (fallback_raw.get("indexSeries") or {}).get(mkt) or []
            rows = [
                {"d": str(r.get("d", "")).replace(".", "-"), "c": float(r["c"])}
                for r in raw_rows if r.get("c")
            ]
            source = "raw_fallback"

        idx_maps[mkt] = {r["d"]: float(r["c"]) for r in rows if r.get("c")}
        closes = [r["c"] for r in rows if r.get("c")]
        if len(closes) < 20:
            regime[mkt] = "NEUTRAL"
            detail[mkt] = {"state": "NEUTRAL", "source": "insufficient"}
            continue

        ma20 = sum(closes[-20:]) / 20.0
        last_c = closes[-1]
        dist_pct = round((last_c - ma20) / ma20 * 100.0, 2)
        if last_c >= ma20 * 1.01:
            state = "RISK_ON"
        elif last_c <= ma20 * 0.98:
            state = "RISK_OFF"
        else:
            state = "NEUTRAL"

        regime[mkt] = state
        detail[mkt] = {
            "state": state,
            "lastDate": rows[-1]["d"],
            "close": round(last_c, 2),
            "ma20": round(ma20, 2),
            "distMa20Pct": dist_pct,
            "source": source,
        }

    return regime, detail, idx_maps


def lookup_idx_close(idx_map, target_date):
    if not idx_map:
        return None
    if target_date in idx_map:
        return idx_map[target_date]
    prev_dates = [d for d in sorted(idx_map.keys()) if d <= target_date]
    if prev_dates:
        return idx_map[prev_dates[-1]]
    return None


def calc_group_stats(records):
    closed = [r for r in records if r.get("status") == "CLOSED"]
    if not closed:
        return {
            "closed": 0,
            "winRatePct": 0.0,
            "avgRetPct": 0.0,
            "avgAlphaPct": 0.0,
            "avgWinPct": 0.0,
            "avgLossPct": 0.0,
            "payoffRatio": None,
            "expectancyPct": 0.0,
            "avgHoldDays": 0.0,
            "avgMfePct": 0.0,
            "avgMaePct": 0.0,
            "maxDrawdownPct": 0.0,
        }

    closed_sorted = sorted(closed, key=lambda x: str(x.get("exitDate") or ""))
    rets = [float(r.get("finalRetPct") or 0.0) for r in closed_sorted]
    alphas = [float(r["alphaPct"]) for r in closed_sorted if r.get("alphaPct") is not None]
    wins = [x for x in rets if x > 0]
    losses = [x for x in rets if x <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    win_prob = len(wins) / len(closed_sorted)
    payoff = round(avg_win / abs(avg_loss), 2) if (wins and losses and avg_loss < 0) else None
    expectancy = round(win_prob * avg_win + (1.0 - win_prob) * avg_loss, 2)

    eq = 100.0
    peak = 100.0
    mdd = 0.0
    for r in rets:
        eq *= (1.0 + r / 100.0)
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < mdd:
            mdd = dd

    holds = [int(r.get("holdDays") or 0) for r in closed_sorted]
    mfes = [float(r.get("mfePct") or 0.0) for r in closed_sorted]
    maes = [float(r.get("maePct") or 0.0) for r in closed_sorted]
    return {
        "closed": len(closed_sorted),
        "winRatePct": round(win_prob * 100.0, 1),
        "avgRetPct": round(sum(rets) / len(rets), 2),
        "avgAlphaPct": round(sum(alphas) / len(alphas), 2) if alphas else 0.0,
        "avgWinPct": round(avg_win, 2),
        "avgLossPct": round(avg_loss, 2),
        "payoffRatio": payoff,
        "expectancyPct": expectancy,
        "avgHoldDays": round(sum(holds) / len(holds), 1),
        "avgMfePct": round(sum(mfes) / len(mfes), 2),
        "avgMaePct": round(sum(maes) / len(maes), 2),
        "maxDrawdownPct": round(mdd, 2),
    }


def infer_t0_price(live):
    if not isinstance(live, dict):
        return 0.0
    if live.get("t0Close") and float(live["t0Close"]) > 0:
        return float(live["t0Close"])
    curr = float(live.get("currClose") or 0)
    pct = live.get("pctFromT0")
    if curr > 0 and pct is not None:
        denom = 1.0 + float(pct) / 100.0
        if denom > 0:
            return round(curr / denom, 1)
    return 0.0


def main():
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")
    now_str = now_kst.strftime("%Y-%m-%d %H:%M:%S KST")

    sim_data = load_json(SIM_JSON, {})
    sim_items = sim_data.get("items") or []
    sim_map = {str(r.get("code")): r for r in sim_items if r.get("code")}

    pb_data = load_json(PULLBACK_JSON, {})
    pb_items = pb_data.get("items") or []

    deep_data = load_json(DEEP_FLOW_JSON, {})
    deep_map = {str(p.get("code")): p for p in (deep_data.get("picks") or []) if p.get("code")}

    ledger, migrated = load_t0_ledger(now_str)
    positions = ledger["positions"]

    regime, regime_detail, idx_maps = check_market_regime()
    market_date = (
        (regime_detail.get("KOSPI") or {}).get("lastDate")
        or (regime_detail.get("KOSDAQ") or {}).get("lastDate")
        or today_str
    )

    open_codes = sorted({
        str(p.get("code") or "")
        for p in positions
        if str(p.get("status") or "").upper() == "OPEN" and p.get("code")
    })
    ohlcv_cache = {}
    if open_codes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for code, rows in zip(open_codes, ex.map(lambda c: fetch_ohlcv(c, count=60), open_codes)):
                if rows:
                    ohlcv_cache[code] = rows

    closed_today = 0
    risk_watch_codes = []
    for pos in positions:
        if str(pos.get("status") or "").upper() != "OPEN":
            continue
        code = str(pos.get("code") or "")
        mkt = str(pos.get("market") or "KOSPI").upper()
        if mkt not in idx_maps:
            mkt = "KOSPI"
        track = str(pos.get("track") or "CHALLENGER_HYBRID")
        entry_price = float(pos.get("entryPrice") or 0)
        if entry_price <= 0:
            continue

        # 최신 deep_flow 리스크 플래그 동기화(기존 포지션 삭제 없이 경고 태그만 갱신)
        dp = deep_map.get(code)
        if dp:
            safety_g = (dp.get("safety") or {}).get("grade")
            reb = bool(dp.get("rebalanceFlag"))
            d5 = dp.get("recent5dDualIntensity")
            pos["latestSafetyGrade"] = safety_g
            pos["latestRebalanceFlag"] = reb
            pos["latestDual5d"] = d5
            warn = (safety_g == "CAUTION" and reb) or (d5 is not None and float(d5) < -10.0)
            pos["riskReviewFlag"] = bool(warn)
            if warn:
                risk_watch_codes.append(f"{code}({track})")

        entry_date_s = str(pos.get("entryDate") or market_date).replace(".", "-")
        if not pos.get("entryT0Price") and track != "TRACK_B_PULLBACK":
            inferred_t0 = infer_t0_price(sim_map.get(code))
            if inferred_t0 > 0:
                pos["entryT0Price"] = inferred_t0

        if not pos.get("entryIndexClose"):
            idx_e = lookup_idx_close(idx_maps.get(mkt), entry_date_s)
            if idx_e:
                pos["entryIndexClose"] = round(idx_e, 2)

        rows = ohlcv_cache.get(code) or []
        entry_idx_c = float(pos.get("entryIndexClose") or 0)
        entry_t0_price = float(pos.get("entryT0Price") or 0)
        entry_ma60_price = float(pos.get("entryMa60Price") or 0)
        max_close = max(entry_price, float(pos.get("maxClose") or entry_price))
        mfe_pct = float(pos.get("mfePct") or 0.0)
        mae_pct = float(pos.get("maePct") or 0.0)

        if rows:
            post_rows = [r for r in rows if r["d"] > entry_date_s]
            pos["priceSource"] = "fchart_live"

            if not post_rows:
                curr_price = float(rows[-1]["c"])
                gross_ret = round((curr_price - entry_price) / entry_price * 100.0, 2)
                net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
                idx_curr = lookup_idx_close(idx_maps.get(mkt), rows[-1]["d"])
                idx_ret = round((idx_curr - entry_idx_c) / entry_idx_c * 100.0, 2) if (entry_idx_c > 0 and idx_curr) else 0.0
                pos["lastPrice"] = int(curr_price)
                pos["maxClose"] = round(max_close, 1)
                pos["grossRetPct"] = gross_ret
                pos["netRetPct"] = net_ret
                pos["lastRetPct"] = net_ret
                pos["indexReturnPct"] = idx_ret
                pos["alphaPct"] = round(net_ret - idx_ret, 2)
                pos["mfePct"] = mfe_pct
                pos["maePct"] = mae_pct
                pos["holdDays"] = 0
                pos["lastCheckedDate"] = rows[-1]["d"]
                continue

            for hold_td, r in enumerate(post_rows, start=1):
                curr_price = float(r["c"])
                last_trade_date = r["d"]
                max_close = max(max_close, curr_price)
                mfe_now = round((float(r["h"]) - entry_price) / entry_price * 100.0, 2)
                mae_now = round((float(r["l"]) - entry_price) / entry_price * 100.0, 2)
                mfe_pct = max(mfe_pct, mfe_now)
                mae_pct = min(mae_pct, mae_now)

                gross_ret = round((curr_price - entry_price) / entry_price * 100.0, 2)
                net_ret = round(gross_ret - ROUND_TRIP_COST_PCT, 2)
                idx_curr = lookup_idx_close(idx_maps.get(mkt), last_trade_date)
                idx_ret = round((idx_curr - entry_idx_c) / entry_idx_c * 100.0, 2) if (entry_idx_c > 0 and idx_curr) else 0.0
                alpha_pct = round(net_ret - idx_ret, 2)

                max_close_ret = (max_close - entry_price) / entry_price * 100.0
                pullback_from_peak = (curr_price - max_close) / max_close * 100.0 if max_close > 0 else 0.0

                exit_reason = None
                if gross_ret <= STOP_LOSS_PCT:
                    exit_reason = f"STOP_LOSS({STOP_LOSS_PCT}%)"
                elif track != "TRACK_B_PULLBACK" and entry_t0_price > 0 and curr_price <= entry_t0_price * T0_BREAK_BUFFER:
                    exit_reason = "T0_BREAK"
                elif track == "TRACK_B_PULLBACK" and entry_ma60_price > 0 and curr_price <= entry_ma60_price * MA60_BREAK_BUFFER:
                    exit_reason = "MA60_BREAK"
                elif max_close_ret >= TRAIL_ACTIVATE_PCT and pullback_from_peak <= TRAIL_PULLBACK_PCT:
                    exit_reason = f"TRAIL_STOP(+{int(TRAIL_ACTIVATE_PCT)}/{int(TRAIL_PULLBACK_PCT)})"
                elif hold_td >= MAX_HOLD_TRADING_DAYS:
                    exit_reason = f"TIME_EXIT({MAX_HOLD_TRADING_DAYS}td)"

                pos["lastPrice"] = int(curr_price)
                pos["maxClose"] = round(max_close, 1)
                pos["grossRetPct"] = gross_ret
                pos["netRetPct"] = net_ret
                pos["lastRetPct"] = net_ret
                pos["indexReturnPct"] = idx_ret
                pos["alphaPct"] = alpha_pct
                pos["mfePct"] = mfe_pct
                pos["maePct"] = mae_pct
                pos["holdDays"] = hold_td
                pos["lastCheckedDate"] = last_trade_date

                if exit_reason:
                    pos["status"] = "CLOSED"
                    pos["exitDate"] = last_trade_date
                    pos["exitPrice"] = int(curr_price)
                    pos["finalRetPct"] = net_ret
                    pos["exitReason"] = exit_reason
                    closed_today += 1
                    break

    guard_dates = {market_date, today_str}
    entered_tracks_today = {
        str(p.get("track") or "")
        for p in positions
        if str(p.get("entryDate") or "").replace(".", "-") in guard_dates
    }
    skipped_tracks = sorted(t for t in TRACKS if t in entered_tracks_today)

    open_keys = {
        (str(p.get("code")), str(p.get("track") or "CHALLENGER_HYBRID"))
        for p in positions
        if str(p.get("status") or "").upper() == "OPEN"
    }
    codes_entered_today = {
        str(p.get("code"))
        for p in positions
        if str(p.get("entryDate") or "").replace(".", "-") in guard_dates
    }

    added_per_track = {t: 0 for t in TRACKS}
    kosdaq_per_track = {t: 0 for t in TRACKS}

    def try_add(row, track, require_flow=False):
        code = str(row.get("code") or "")
        if not code or (code, track) in open_keys or code in codes_entered_today:
            return False
        if row.get("riskBlocked"):
            return False
        if float(row.get("avgVal20dEok") or 0.0) < MIN_ENTRY_VAL_EOK:
            return False

        flow = row.get("flow") or {}
        if require_flow and not flow:
            return False

        mkt = str(row.get("market") or "KOSPI").upper()
        if mkt == "KOSDAQ" and kosdaq_per_track[track] >= MAX_KOSDAQ_PER_TRACK_PER_DAY:
            return False

        mkt_regime = regime.get(mkt, "NEUTRAL")
        quota = REGIME_QUOTAS.get(mkt_regime, REGIME_QUOTAS["NEUTRAL"]).get(track, 0)
        if added_per_track[track] >= quota:
            return False

        entry_px = float(row.get("currClose") or 0)
        if entry_px <= 0:
            return False

        idx_e = lookup_idx_close(idx_maps.get(mkt), market_date)
        feats = row.get("features") or {}
        entry_rec = {
            "code": code,
            "name": row.get("name") or code,
            "market": mkt,
            "track": track,
            "status": "OPEN",
            "entryDate": market_date,
            "entryRegime": mkt_regime,
            "entryPrice": int(entry_px),
            "entryIndexClose": round(idx_e, 2) if idx_e else None,
            "entryTier": row.get("tier") or "",
            "entryZone": row.get("entryZone") or row.get("pullbackZone") or "",
            "doublePass": bool(row.get("doublePass")),
            "watchlistStatus": row.get("watchlistStatus") or "CANDIDATE",
            "entryActionScore": float(row.get("actionScore") or 0),
            "entrySimScore": float(row.get("similarityScore") or 0),
            "entryFlowTrendSimScore": row.get("flowTrendSimScore"),
            "entryRangePosPct": row.get("rangePosPct"),
            "entryReboundScore": float(row.get("reboundScore") or row.get("trendScore") or 0),
            "entryFlowScore": row.get("flowScore"),
            "entryDeepScore": flow.get("deepScore"),
            "entryDual5d": flow.get("recent5dDualIntensity"),
            "entryDeltaDual": flow.get("deltaDualIntensity"),
            "entrySafetyGrade": flow.get("safetyGrade"),
            "entryVolReboundRatio": float(row.get("volReboundRatio") or row.get("volDryRatio") or 0),
            "entryMa20ReclaimPct": float(row.get("ma20ReclaimPct") or 0),
            "entryPre60RsPct": float(feats.get("pre60_rs_pct") or row.get("rs60Pct") or 0),
            "holdDays": 0,
            "lastPrice": int(entry_px),
            "maxClose": int(entry_px),
            "grossRetPct": 0.0,
            "netRetPct": -ROUND_TRIP_COST_PCT,
            "lastRetPct": -ROUND_TRIP_COST_PCT,
            "indexReturnPct": 0.0,
            "alphaPct": -ROUND_TRIP_COST_PCT,
            "mfePct": 0.0,
            "maePct": 0.0,
            "lastCheckedDate": market_date,
            "priceSource": "entry_snapshot",
        }
        if track == "TRACK_B_PULLBACK":
            entry_rec["entryMa60Price"] = int(row.get("ma60") or 0)
            entry_rec["entryT0Price"] = 0
        else:
            entry_rec["entryT0Price"] = int(infer_t0_price(row))

        positions.append(entry_rec)
        open_keys.add((code, track))
        codes_entered_today.add(code)
        added_per_track[track] += 1
        if mkt == "KOSDAQ":
            kosdaq_per_track[track] += 1
        return True

    if "CHAMPION_SIM" not in entered_tracks_today:
        by_sim = sorted(sim_items, key=lambda x: -float(x.get("similarityScore") or 0))
        for r in by_sim:
            if added_per_track["CHAMPION_SIM"] >= 3:
                break
            try_add(r, "CHAMPION_SIM", require_flow=False)

    if "CHALLENGER_HYBRID" not in entered_tracks_today:
        tier_order = {"A_DOUBLE_PASS": 0, "B_PRICE_READY": 1, "C_WATCH": 2}
        eligible_a = [
            r for r in sim_items
            if r.get("tier") in ("A_DOUBLE_PASS", "B_PRICE_READY")
            and r.get("entryZone") != "OVERHEATED"
        ]
        eligible_a.sort(key=lambda x: (tier_order.get(x.get("tier"), 9), -float(x.get("actionScore") or 0)))
        for r in eligible_a:
            mkt_r = regime.get(str(r.get("market") or "KOSPI").upper(), "NEUTRAL")
            if mkt_r == "RISK_ON" and r.get("tier") != "A_DOUBLE_PASS":
                continue
            try_add(r, "CHALLENGER_HYBRID", require_flow=False)

    if "TRACK_B_PULLBACK" not in entered_tracks_today and pb_items:
        tier_order_b = {"A_DOUBLE_PASS": 0, "B_TREND_READY": 1}
        eligible_b = [r for r in pb_items if r.get("tier") in ("A_DOUBLE_PASS", "B_TREND_READY")]
        eligible_b.sort(key=lambda x: (tier_order_b.get(x.get("tier"), 9), -float(x.get("actionScore") or 0)))
        for r in eligible_b:
            try_add(r, "TRACK_B_PULLBACK", require_flow=True)

    added_today = sum(added_per_track.values())

    ledger["updatedAt"] = now_str
    ledger["latestMarketDate"] = market_date
    ledger["rules"] = {
        "minEntryValEok": MIN_ENTRY_VAL_EOK,
        "maxKosdaqPerTrackPerDay": MAX_KOSDAQ_PER_TRACK_PER_DAY,
        "roundTripCostPct": ROUND_TRIP_COST_PCT,
        "stopLossPct": STOP_LOSS_PCT,
        "trailActivatePct": TRAIL_ACTIVATE_PCT,
        "trailPullbackPct": TRAIL_PULLBACK_PCT,
        "maxHoldTradingDays": MAX_HOLD_TRADING_DAYS,
    }
    ledger["positions"] = positions
    os.makedirs(os.path.dirname(LEDGER_JSON), exist_ok=True)
    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    stats_by_track = {t: calc_group_stats([p for p in positions if p.get("track") == t]) for t in TRACKS}
    closed_all = [p for p in positions if p.get("status") == "CLOSED"]
    winners = [p for p in closed_all if float(p.get("finalRetPct") or 0) > 0]
    losers = [p for p in closed_all if float(p.get("finalRetPct") or 0) <= 0]

    feat_keys = [
        ("entrySimScore", "유사도 점수"),
        ("entryFlowTrendSimScore", "T0 수급유사도"),
        ("entryReboundScore", "반전/눌림 점수"),
        ("entryFlowScore", "수급 점수"),
        ("entryVolReboundRatio", "거래량 배수"),
        ("entryMa20ReclaimPct", "20일선 이격(%)"),
        ("entryPre60RsPct", "60일 상대강도(%)"),
    ]
    feature_comparison = {}
    for k, label in feat_keys:
        w_vals = [float(w[k]) for w in winners if w.get(k) is not None]
        l_vals = [float(l[k]) for l in losers if l.get(k) is not None]
        feature_comparison[k] = {
            "label": label,
            "winnerMedian": round(median(w_vals), 2) if w_vals else 0.0,
            "loserMedian": round(median(l_vals), 2) if l_vals else 0.0,
        }

    mature_tracks = [(t, s) for t, s in stats_by_track.items() if s["closed"] >= 20]
    if len(mature_tracks) < 2:
        advice = "표본 축적 중 (최소 2개 트랙이 청산 20건 이상 쌓인 뒤 승격·비중 조정 권장)"
    else:
        best_t, best_s = max(mature_tracks, key=lambda x: x[1]["avgAlphaPct"])
        advice = f"{best_t} 알파 우세 (평균 알파 {best_s['avgAlphaPct']}%, 순수익 {best_s['avgRetPct']}%)"

    report = {
        "updatedAt": now_str,
        "latestMarketDate": market_date,
        "ledgerFile": LEDGER_JSON,
        "migratedFromLegacy": migrated,
        "dailyGuardSkippedTracks": skipped_tracks,
        "riskReviewOpenPositions": risk_watch_codes,
        "rules": ledger["rules"],
        "regimeGate": regime,
        "regimeDetail": regime_detail,
        "regimeQuotas": REGIME_QUOTAS,
        "todayDelta": {"added": added_today, "byTrack": added_per_track, "closed": closed_today},
        "championStats": stats_by_track["CHAMPION_SIM"],
        "challengerStats": stats_by_track["CHALLENGER_HYBRID"],
        "trackBStats": stats_by_track["TRACK_B_PULLBACK"],
        "openPositions": sum(1 for p in positions if p.get("status") == "OPEN"),
        "featureComparison": feature_comparison,
        "promotionAdvice": advice,
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        f"[EVOLVE] ledger={LEDGER_JSON} | marketDate={market_date} | regime={regime} | "
        f"added={added_per_track} | closed={closed_today} | skipped={skipped_tracks} | "
        f"riskWatch={risk_watch_codes} | open={report['openPositions']}"
    )


if __name__ == "__main__":
    main()
