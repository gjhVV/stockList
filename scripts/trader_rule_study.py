"""Do the auto-trader's buy rule and the moving-average gap pick better stocks? Research only: nothing here may
feed an order. Questions and pass bars were fixed first: docs/superpowers/specs/2026-12-30-trader-rule-study.md
"""
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import collect_52w_history as history
import evolve_quant_loop as rules
import match_t0_similarity as track_a
import public_prices
from naver_market import fetch_api_json, trend_url
from quant_common import get_logger, save_json
from quant_execution_core import EXECUTION_POLICY, KST, compute_net_return_pct
from quant_indicators import calc_zscore
from riser_lows_study import EARLY_UNTIL, HOLD, is_open, settle

OUT = "data/trader_rule_study.json"
FLOW_CACHE = ".cache/investor_flow"
YEAR = track_a.LOOKBACK_52W
FLOW_PAGE = 60
FLOW_NEEDED = 20         # sessions of investor flow the rule looks back on
MAX_FAILED_PCT = 2.0
TESTS = 4
DRAWS = 20000
GAP20_BINS = (-100, -2, 3, 9, 1000)
GAP60_BINS = (-100, -10, -3, 3, 1000)
log = get_logger("trader_rule_study")


def bars(s, start, end):
    """Days start..end as the dictionaries the live rules read.
    # shortcut: the stored prices have no open, so the previous close stands in; add it when the source is re-downloaded
    """
    return [{"d": s.d[i], "o": s.c[max(0, i - 1)], "h": s.h[i], "l": s.l[i], "c": s.c[i], "v": s.v[i]} for i in range(start, end + 1)]


def price_days(s):
    """Open days on which a stock passes the price part of the rule, with the 20-day range left out.

    `buy` tells whether the 20-day range holds too. Uses nothing after each day.
    """
    n = len(s.c)
    if n < YEAR:
        return []
    last = np.arange(YEAR - 1, n)
    low = sliding_window_view(s.c, YEAR).argmin(axis=1) + last - YEAR + 1
    value = sliding_window_view(s.c * s.v, 20).mean(axis=1)[last - 19]
    rise = (s.c[last] / s.c[low] - 1) * 100
    near = (value >= track_a.MIN_INVEST_VAL_20D_KRW) & (last - low <= track_a.MAX_BASE_DAYS_FROM_T0) & (s.v[last] > 0) \
        & (rise > track_a.SWEET_SPOT_T0_MIN - 0.1) & (rise < track_a.SWEET_SPOT_T0_MAX + 0.1)
    out = []
    for t, t0 in zip(last[near].tolist(), low[near].tolist()):
        if not is_open(s.d[t]):
            continue
        pct = round(float(rise[t - YEAR + 1]), 2)
        start = max(0, min(t0 - 19, t - 19))
        rows = bars(s, start, t)
        _, vol, vol5, _, fade, confirmed, gap20, ret5, _, zone = track_a.calc_rebound_metrics(rows, t0 - start, pct)
        # The volume condition of classify_tier: confirmed, or quieter while price is back above its average.
        quiet = gap20 >= 0 and ret5 > 0 and max(vol, vol5) >= 0.70
        if not track_a.SWEET_SPOT_T0_MIN <= pct <= track_a.SWEET_SPOT_T0_MAX or fade or not (confirmed or quiet):
            continue
        if track_a.is_event_pinned_series(rows) or (calc_zscore(s.c[t - 19:t + 1].tolist()) or 0) >= 2.5:
            continue
        out.append({"t": t, "low": float(s.c[t0]), "gap20": gap20, "gap60": round(float(s.c[t] / s.c[t - 59:t + 1].mean() - 1) * 100, 2),
                    "buy": zone == "SWEET_SPOT", "args": (True, zone, confirmed, fade, vol, vol5, gap20, ret5)})
    return out


def first_days(days, passes):
    """The first passing day, then none for a holding period."""
    out, last = [], -HOLD - 1
    for x in days:
        if x["t"] > last + HOLD and passes(x):
            out.append(x)
            last = x["t"]
    return out


# ── Investor flow ──

def fetch_flow(code, dates, wanted):
    """{day: [volume, foreign, institutions]} covering every wanted position, or None when Naver has no answer."""
    path = os.path.join(FLOW_CACHE, f"{code}.json.gz")
    flow = {}
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            flow = json.load(f)
    size, failed = len(flow), False
    for t in sorted(wanted, reverse=True):
        need = dates[max(0, t - FLOW_NEEDED + 1):t + 1]
        if all(d in flow for d in need):
            continue
        after = (datetime.strptime(dates[t], "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
        data = fetch_api_json(trend_url(code, FLOW_PAGE, after), referer=f"https://m.stock.naver.com/domestic/stock/{code}/total")
        items = data if isinstance(data, list) else next((v for k in ("dealTrendInfos", "result", "items") if (v := (data or {}).get(k))), [])
        if data is None:
            failed = True
            break
        for r in items:
            day = str(r.get("bizdate") or "")
            if day:
                flow[day] = [track_a.parse_int(r.get(k)) for k in ("accumulatedTradingVolume", "foreignerPureBuyQuant", "organPureBuyQuant")]
        # Days Naver does not hold are marked, so that they are asked for once only.
        flow.update({d: None for d in need if d not in flow})
    if len(flow) > size:
        os.makedirs(FLOW_CACHE, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(flow, f)
    return None if failed else flow


def streak(values):
    n = 0
    for v in reversed(values):
        if v <= 0:
            break
        n += 1
    return n


def passes_rule(s, x, flow):
    """Whether the live tier function calls this day A_DOUBLE_PASS. None when the investor flow is missing.
    # shortcut: filings are not replayed, so every stock counts as SAFE
    """
    rows = bars(s, max(0, x["t"] - 29), x["t"])
    known = {r["d"]: flow[r["d"]] for r in rows if flow.get(r["d"])}
    if any(r["d"] not in known for r in rows[-10:]):
        return None
    trend = {r["d"]: {"fq": f, "iq": i, "fv": f * r["c"], "iv": i * r["c"], "tv": v * r["c"]}
             for r in rows if r["d"] in known for v, f, i in [known[r["d"]]]}
    recent = [known[r["d"]] for r in rows if r["d"] in known]
    latest = {"foreignStreak": streak([r[1] for r in recent]), "instStreak": streak([r[2] for r in recent]),
              "indivStreak": 0, "marketValueEok": None}
    deep, _ = track_a.build_ondemand_deep_flow(None, trend, rows, 0, {"grade": "SAFE", "penalty": 0.0}, latest)
    return track_a.classify_tier(*x["args"], deep, False)[0] == "A_DOUBLE_PASS"


# ── Results of a purchase ──

def entry_after(s, t):
    return next((i for i in range(t + 1, len(s.c)) if s.v[i] > 0), None)


def live_exit(s, entry, low):
    """After-cost return when the live sell rules decide at every close."""
    price, weight, total, peak = float(s.c[entry]), 1.0, 0.0, float(s.c[entry])
    pos = {"entryPrice": price, "entryT0Price": low, "track": "KIS_PAPER"}
    bought, final = datetime.strptime(s.d[entry], "%Y%m%d"), entry
    for i in range(entry + 1, len(s.c)):
        if s.v[i] <= 0:
            continue
        final, now = i, float(s.c[i])
        peak, gross = max(peak, now), round((now / price - 1) * 100, 2)
        rows = bars(s, max(0, i - 79), i)
        held = int((datetime.strptime(s.d[i], "%Y%m%d") - bought).days * 5 / 7)
        radar = rules.evaluate_exit_radar(pos, now, gross, peak, held, rules.calc_atr_and_tech(rows, len(rows) - 1), {}, None)
        if radar["exitSignal"] == "EXIT_NOW":
            break
        sold = 0.0
        if radar["exitSignal"] == "TAKE_1ST" and not pos.get("partial1Taken"):
            sold = weight * EXECUTION_POLICY["partial1Ratio"]
            pos.update(partial1Taken=True, breakevenLocked=True)
        elif radar["exitSignal"] == "HEAT_WARN" and pos.get("partial1Taken") and not pos.get("partial2Taken") and (
                gross >= EXECUTION_POLICY["partial2ActivatePct"] or (gross >= 15.0 and radar["exitScore"] >= 60.0)):
            sold = weight * EXECUTION_POLICY["partial2Ratio"]
            pos["partial2Taken"] = True
        total, weight = total + sold * compute_net_return_pct(price, now), weight - sold
    return total + weight * compute_net_return_pct(price, float(s.c[final]))


STOCKS = {}  # filled before the worker processes start, so that they share it


def exit_job(job):
    code, entry, low = job
    return live_exit(STOCKS[code]["series"], entry, low)


class Market:
    """Every stock on one calendar, to buy the average liquid stock on the same day."""

    def __init__(self, stocks, days):
        self.codes, self.at = sorted(stocks), {d: i for i, d in enumerate(days)}
        shape = (len(self.codes), len(days))
        self.price, self.liquid = np.full(shape, np.nan), np.zeros(shape, dtype=bool)
        for row, code in enumerate(self.codes):
            s = stocks[code]["series"]
            where = np.array([self.at[d] for d in s.d])
            traded = s.v > 0
            self.price[row, where[traded]] = s.c[traded]
            if len(s.c) >= YEAR:
                value = sliding_window_view(s.c * s.v, 20).mean(axis=1)
                self.liquid[row, where[YEAR - 1:]] = (value[YEAR - 20:] >= track_a.MIN_INVEST_VAL_20D_KRW) & traded[YEAR - 1:]
        known = np.where(np.isnan(self.price), 0, np.arange(len(days)))
        np.maximum.accumulate(known, axis=1, out=known)
        self.price = np.take_along_axis(self.price, known, axis=1)  # a halted or delisted stock keeps its last price

    def average(self, day):
        """Mean after-cost return of all liquid stocks bought the session after `day` and held as long."""
        i = self.at[day]
        rows = self.liquid[:, i]
        gross = self.price[rows, i + 1 + HOLD] / self.price[rows, i + 1] - 1
        return float(np.nanmean(gross) * 100 - EXECUTION_POLICY["roundTripCostPct"])


# ── Verdicts ──

def quarter_of(day):
    return f"{day[:4]}Q{(int(day[4:6]) + 2) // 3}"


def sign_test(events, values, two_sided=False):
    """Chance of a mean this good when each quarter as a whole was equally likely to go the other way."""
    blocks = defaultdict(float)
    for e, v in zip(events, values):
        blocks[quarter_of(e["day"])] += v
    sums = np.array(list(blocks.values()))
    drawn = np.random.default_rng(0).choice((-1.0, 1.0), size=(DRAWS, len(sums))) @ sums
    hit = np.abs(drawn) >= abs(sums.sum()) - 1e-9 if two_sided else drawn >= sums.sum() - 1e-9
    return float((1 + hit.sum()) / (DRAWS + 1))


def mean(values):
    return round(float(np.mean(values)), 2) if len(values) else None


def split(events, values):
    """Mean before and after the sealed period."""
    early = [v for e, v in zip(events, values) if e["day"] <= EARLY_UNTIL]
    late = [v for e, v in zip(events, values) if e["day"] > EARLY_UNTIL]
    return mean(early), mean(late)


def judge(events):
    if not events:
        return {"status": "표본 부족", "trades": 0}
    excess = [e["net"] - e["market"] for e in events]
    early, late = split(events, excess)
    p = sign_test(events, excess)
    good = p < 0.05 / TESTS and mean([e["net"] for e in events]) > 0 and min(early or 0, late or 0) > 0
    out = {"status": "우위 있음" if good else "우위 확인 안 됨", "trades": len(events), "quarters": len({quarter_of(e["day"]) for e in events}),
           "avgNetPct": mean([e["net"] for e in events]), "medianNetPct": round(float(np.median([e["net"] for e in events])), 2),
           "winRatePct": round(float(np.mean([e["net"] > 0 for e in events]) * 100), 1), "marketNetPct": mean([e["market"] for e in events]),
           "excessPct": mean(excess), "excessEarly": early, "excessLate": late, "pValue": round(p, 4),
           "delisted": sum(e["delisted"] for e in events)}
    if "exitNet" in events[0]:
        sold = [e["exitNet"] for e in events]
        out["liveExit"] = {"avgNetPct": mean(sold), "medianNetPct": round(float(np.median(sold)), 2),
                           "winRatePct": round(float(np.mean([v > 0 for v in sold]) * 100), 1),
                           "randomNetPct": mean([e["exitRandom"] for e in events]),
                           "excessEarlyLate": split(events, [e["exitNet"] - e["exitRandom"] for e in events])}
    return out


def gap_effect(events, key, edges):
    """Does the gap order the later returns of the same month, and which range did best?"""
    months = defaultdict(list)
    for e in events:
        months[e["day"][:6]].append(e)
    used, scores = [], []
    for group in months.values():
        if len(group) < 5:
            continue
        rank = np.argsort(np.argsort([e[key] for e in group], kind="stable")) / (len(group) - 1) - 0.5
        excess = np.array([e["net"] - e["market"] for e in group])
        used += group
        scores += (rank * (excess - excess.mean())).tolist()
    if not used:
        return {"status": "표본 부족"}
    p, (early, late) = sign_test(used, scores, two_sided=True), split(used, scores)
    good = p < 0.05 / TESTS and early is not None and late is not None and early * late > 0
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        rows = [e for e in events if lo <= e[key] < hi]
        excess = [e["net"] - e["market"] for e in rows]
        bins.append({"from": lo, "to": hi, "trades": len(rows), "avgNetPct": mean([e["net"] for e in rows]), "excessPct": mean(excess),
                     "excessEarlyLate": split(rows, excess)})
    return {"status": ("높을수록 좋음" if sum(scores) > 0 else "낮을수록 좋음") if good else "관계 확인 안 됨",
            "trades": len(used), "pValue": round(p, 4), "slopeEarlyLate": (early, late), "bins": bins}


def outcome(code, stock, x, market, days, last_day):
    s = stock["series"]
    entry = entry_after(s, x["t"])
    sold = settle(s, entry, days) if entry is not None else None
    if sold is None or market.at[s.d[x["t"]]] + 1 + HOLD >= len(days):
        return None
    return {"code": code, "day": s.d[x["t"]], "entry": entry, "low": x["low"], "gap20": x["gap20"], "gap60": x["gap60"],
            "net": compute_net_return_pct(s.c[entry], s.c[sold[0]]), "market": market.average(s.d[x["t"]]), "delisted": stock["last"] < last_day}


def add_live_exits(events, market, days):
    """Sell with the live rules, next to one random liquid stock bought on the same day and sold the same way."""
    rng, jobs = np.random.default_rng(0), []
    for e in events:
        i = market.at[e["day"]]
        for _ in range(20):
            code = market.codes[rng.choice(np.flatnonzero(market.liquid[:, i]))]
            s = STOCKS[code]["series"]
            t = s.d.index(e["day"])
            entry = entry_after(s, t)
            if entry is not None:
                break
        jobs += [(e["code"], e["entry"], e["low"]), (code, entry, float(s.c[t - YEAR + 1:t + 1].min()))]
    with ProcessPoolExecutor() as pool:
        nets = list(pool.map(exit_job, jobs, chunksize=20))
    for e, mine, other in zip(events, nets[::2], nets[1::2]):
        e["exitNet"], e["exitRandom"] = mine, other


def study(stocks, days, flow_of=fetch_flow):
    """`flow_of(code, dates, positions)` returns the investor flow of a stock."""
    STOCKS.clear()
    STOCKS.update(stocks)
    market = Market(stocks, days)
    with ProcessPoolExecutor() as pool:
        found = dict(zip(stocks, pool.map(price_days, [s["series"] for s in stocks.values()], chunksize=20)))
    log.info("days passing the price part: %d", sum(x["buy"] for xs in found.values() for x in xs))

    buys = {c: [x for x in xs if x["buy"]] for c, xs in found.items()}
    wanted = [c for c, xs in buys.items() if xs]
    with ThreadPoolExecutor(6) as pool:
        flows = dict(zip(wanted, pool.map(lambda c: flow_of(c, stocks[c]["series"].d, [x["t"] for x in buys[c]]), wanted)))
    listed = [c for c in wanted if stocks[c]["last"] == days[-1]]
    failed = sum(flows[c] is None for c in listed)
    log.info("investor flow: %d stocks, %d listed ones failed", len(wanted), failed)
    if failed > len(listed) * MAX_FAILED_PCT / 100:
        raise SystemExit(f"Investor flow failed for {failed} of {len(listed)} stocks. Nothing saved; the next run continues.")

    groups, no_flow, checked = {"price": [], "rule": [], "wide": []}, 0, 0
    for code, xs in found.items():
        s = stocks[code]["series"]
        for x in buys[code]:
            x["rule"] = passes_rule(s, x, flows[code] or {})
            checked, no_flow = checked + 1, no_flow + (x["rule"] is None)
        for name, passes in (("price", lambda x: x["buy"]), ("rule", lambda x: x.get("rule")), ("wide", lambda x: True)):
            groups[name] += [e for x in first_days(xs, passes) if (e := outcome(code, stocks[code], x, market, days, days[-1]))]
    for name in ("price", "rule"):
        add_live_exits(groups[name], market, days)
    return {"from": days[0], "to": days[-1], "price": judge(groups["price"]), "rule": judge(groups["rule"]),
            "noFlowPct": round(no_flow / max(1, checked) * 100, 1),
            "gap20": gap_effect(groups["wide"], "gap20", GAP20_BINS), "gap60": gap_effect(groups["wide"], "gap60", GAP60_BINS),
            "source": "금융위원회_주식시세정보(공공데이터포털), 네이버 증권 투자자별 매매동향"}


def main():
    rows, _ = history.fetch_fchart_ohlcv("KOSPI", count=2500)
    if not rows:
        raise SystemExit("Index series unavailable. Nothing saved.")
    days = public_prices.stored_days([d for r in rows if (d := r["date"].replace(".", "")) >= public_prices.FIRST_DAY])
    known = set(days)
    stocks = {c: s for c, s in public_prices.load(days).items() if known.issuperset(s["series"].d)}
    try:
        result = study(stocks, days)
    finally:
        history.close_all_sessions()
    save_json(OUT, {"updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"), **result})
    for key, value in result.items():
        log.info("%s: %s", key, value)


if __name__ == "__main__":
    main()
