"""Point-in-time research for profitable growth overlooked by the market. No trade writes."""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from quant_execution_core import KST, compute_net_return_pct, latest_closed_session, session_of
from stock_ranker import rank

DATA = Path("data")
CORE = ("A_DOUBLE_PASS", "B_PRICE_READY", "B_WAIT_PULLBACK")
STRATEGIES = ("baseline", "growth", "lagging", "weighted")
HORIZON = 60
TOP = 5


def eligible(r):
    return (r["tier"] in (*CORE, "C_WATCH") and r.get("liqPass10Eok")
            and r.get("riskBlocked") is False and r.get("entryZone") not in ("OVERHEATED", "BELOW_T0")
            and (r.get("flow") or {}).get("safetyGrade") != "DROP")


def sector_gap(stock, leader):
    """Compare like-for-like Naver close series only."""
    if not stock or not leader:
        return None, False
    for key in ("priceDate", "startDate"):
        if not stock.get(key) or stock[key] != leader.get(key):
            return None, False
    prices = [x.get("sparkline") or [] for x in (stock, leader)]
    if any(len(p) != 20 or min(p) <= 0 for p in prices):
        return None, False
    own, other = [(p[-1] / p[0] - 1) * 100 for p in prices]
    return round(own - other, 2), other > 0 and own - other <= -5


def discover(rows, filings, market):
    """Build same-industry edges. Sector membership alone does not imply a supplier relationship."""
    sectors = defaultdict(dict)
    for r in rows:
        f = r.get("fundamentals") or {}
        if f.get("sectorName") and (f.get("per") or 0) > 0:
            sectors[f["sectorName"]][r["code"]] = f["per"]
    result = {}
    for r in rows:
        code = r["code"]
        f = r.get("fundamentals") or {}
        sector = f.get("sectorName")
        peer_codes = sorted(k for k in sectors[sector] if k != code)
        peers = [sectors[sector][k] for k in peer_codes]
        peer_per = median(peers) if len(peers) >= 3 else None
        per = f.get("per")
        leader = f.get("sectorLeader") or {}
        gap, lag = sector_gap(market.get(code), market.get(leader.get("code")))
        d = filings.get(code, {})
        parts = d.get("valueGrowthParts") or {}
        a = d.get("annualAccounts") or {}
        cash = a.get("operatingCash")
        reasons = []
        if r.get("priceDate", "").replace("-", "") != market.get(code, {}).get("priceDate"):
            reasons.append("종가 기준일 불일치")
        if not eligible(r):
            reasons.append("등급·위험·유동성·가격 조건 미달")
        if d.get("valueGrowthScore") is None:
            reasons.append(d.get("valueGrowthStatus") or "DART 자료 대기")
        else:
            if parts["salesGrowthPct"] < 5 or parts["operatingGrowthPct"] <= 0 or parts["operatingMarginPct"] < 5:
                reasons.append("매출·영업이익 성장 또는 이익률 부족")
            if parts["debtToEquityPct"] > 150:
                reasons.append("부채비율 150% 초과")
            if (a.get("operatingIncomePrev") or 0) <= 0:
                reasons.append("전기 흑자 미확인")
            if cash is None or cash <= 0:
                reasons.append("영업현금흐름 미확인" if cash is None else "영업현금흐름 비양수")
        ceiling = min(25, peer_per) if peer_per is not None else 15
        if per is None or not 0 < per <= ceiling:
            reasons.append("PER 미확인 또는 상한 초과")
        score = None
        if not reasons:
            # Use observed PER instead of the legacy operating-income valuation proxy.
            value = max(0, 100 - 50 * per / ceiling)
            score = round(.4 * parts["growth"] + .3 * parts["quality"] + .3 * value, 1)
        result[code] = dict(score=score, reasons=reasons, sector=sector, peerCount=len(peers), peers=peer_codes,
                            peerPer=peer_per, perLimit=ceiling, leader=leader.get("name"),
                            leaderCode=leader.get("code"), gap=gap, lagging=lag, cash=cash)
    return result


def signal(rows, research, day):
    pool = {r["code"]: r for r in rows if eligible(r) and r.get("priceDate") == day}
    base = sorted((c for c in pool if pool[c]["tier"] in CORE),
                  key=lambda c: (CORE.index(pool[c]["tier"]), -pool[c]["actionScore"], c))
    growth = sorted((c for c in pool if research[c]["score"] is not None),
                    key=lambda c: (-research[c]["score"], c))
    lagging = [c for c in growth if research[c]["lagging"]]
    weighted = sorted((c for c in pool if (research[c].get("weighted") or {}).get("score") is not None),
                      key=lambda c: (-research[c]["weighted"]["score"], c))
    return dict(baseline=base[:TOP], growth=growth[:TOP], lagging=lagging[:TOP], weighted=weighted[:TOP],
                universe={c: [pool[c]["name"], research[c]["sector"], research[c]["reasons"]]
                          for c in pool})


def advance(book, sessions, prices, today, cohort):
    """Freeze signal after close. Enter at next close, exit exactly 60 sessions later."""
    if not sessions or sessions[-1] != today or sessions != sorted(set(sessions)):
        raise ValueError("Invalid session calendar")
    for day, record in book.items():
        if day >= today or "returns" in record or record.get("expired"):
            continue
        if day not in sessions:
            record["expired"] = True
            continue
        age = len(sessions) - 1 - sessions.index(day)
        if age == 1:
            record.setdefault("entry", {c: prices[c] for c in record["universe"] if c in prices})
        elif age == HORIZON + 1:
            record["returns"] = {c: compute_net_return_pct(px, prices[c])
                                 for c, px in record.pop("entry", {}).items() if c in prices}
            record["exitDate"] = today
        elif age > HORIZON + 1:
            record["expired"] = True
    if cohort and cohort["universe"]:
        book.setdefault(today, cohort)


class _Comparison:
    """Return differences per strategy, overall and for holding periods that do not overlap."""

    def __init__(self):
        self.every, self.distinct, self.last_exit = defaultdict(list), defaultdict(list), {}

    def add(self, key, day, exit_date, delta):
        self.every[key].append(delta)
        if day >= self.last_exit.get(key, ""):
            self.distinct[key].append(delta)
            self.last_exit[key] = exit_date

    def summary(self, key):
        every, distinct = self.every[key], self.distinct[key]
        return {
            "days": len(every), "excess": round(mean(every), 2) if every else None,
            "distinct": len(distinct), "distinctExcess": round(mean(distinct), 2) if distinct else None,
            "wins": sum(v > 0 for v in distinct),
        }


def review(book):
    """Compare equal-sized portfolios only on dates with all matched prices."""
    against_baseline, against_pool = _Comparison(), _Comparison()
    missed = defaultdict(set)
    memories = defaultdict(list)
    examples = []
    missing = 0
    for day, r in sorted(book.items()):
        if "returns" not in r:
            continue
        ret = r["returns"]
        missing += len(r["universe"]) - len(ret)
        for key in STRATEGIES[1:]:
            n = min(len(r.get(key, [])), len(r["baseline"]))
            selected, control = r.get(key, [])[:n], r["baseline"][:n]
            if n and all(c in ret for c in selected + control):
                against_baseline.add(key, day, r["exitDate"],
                                     mean(ret[c] for c in selected) - mean(ret[c] for c in control))
        # The average of every candidate is what picking at random would earn.
        for key in STRATEGIES:
            selected = r.get(key, [])
            if selected and all(c in ret for c in selected):
                against_pool.add(key, day, r["exitDate"], mean(ret[c] for c in selected) - mean(ret.values()))
        for c, value in ret.items():
            name, sector, reasons = r["universe"][c]
            selected = c in r["growth"]
            if selected and sector:
                memories[sector].append(value)
            if not selected and value >= 15:
                for reason in reasons or ["순위 밖"]:
                    missed[reason].add(c)
            if selected or value >= 15:
                category = ("성공" if value > 0 else "실패") if selected else "놓친 상승"
                examples.append(dict(day=day, code=c, name=name, net=value, category=category,
                                     reason=" · ".join(reasons) or ("상위 선정" if selected else "순위 밖")))
    return dict(comparisons={k: against_baseline.summary(k) for k in STRATEGIES[1:]},
                vsPool={k: against_pool.summary(k) for k in STRATEGIES}, missedReasons={k: len(v) for k, v in missed.items()},
                sectors={k: dict(count=len(v), avg=round(mean(v), 2)) for k, v in memories.items()},
                examples=[x for label in ("성공", "실패", "놓친 상승")
                          for x in [e for e in examples if e["category"] == label][-3:]],
                missing=missing, expired=sum(bool(r.get("expired")) for r in book.values()))


def save(name, data):
    path = DATA / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main():
    track = load("low52_t0_similarity.json")
    dart = load("low52_value_growth.json")
    market = load("latest_flow.json")
    rows = track["items"]
    # Scheduled runs often start after midnight; key everything to the closed session, not the calendar day.
    today = latest_closed_session(datetime.now(KST))
    core = [r["code"] for r in rows if r["tier"] in CORE]
    aligned = (dart.get("trackUpdatedAt") == track["updatedAt"]
               and bool(track.get("sessions"))
               and track["latestFlowUpdatedAt"] == market["updatedAt"]
               and session_of(track["updatedAt"]) == session_of(market["updatedAt"])
               and all(r["code"] in dart["items"] for r in rows))
    filings = dart["items"] if aligned else {}
    market_map = {r["code"]: r for r in market["stocks"]}
    covered = sum(filings.get(c, {}).get("valueGrowthScore") is not None for c in core)
    aligned = aligned and (not core or covered > 0)
    research = discover(rows, filings, market_map)
    ranked = rank([r for r in rows if eligible(r)], filings)
    for code, item in research.items():
        item["weighted"] = ranked.get(code) or {"score": None, "rank": None, "reason": "등급·위험·유동성·가격 조건 미달"}
    if aligned:
        aligned = all(r.get("priceDate") and r["priceDate"] <= track["sessions"][-1] for r in rows)
    if not rows or len(research) != len(rows):
        raise ValueError("Missing or duplicate Track A candidates")
    for code, item in research.items():
        if code in item["peers"] or not set(item["peers"]).issubset(research):
            raise ValueError(f"Invalid sector comparison for {code}")
        if item["score"] is not None and not (0 <= item["score"] <= 100 and not item["reasons"]):
            raise ValueError(f"Invalid growth score for {code}")
    book = load("growth_cohorts.json") if (DATA / "growth_cohorts.json").exists() else {}
    sessions = track.get("sessions") or []
    if sessions and sessions[-1] == today and session_of(market["updatedAt"]) == today:
        prices = {r["code"]: r["price"] for r in market["stocks"]
                  if r.get("priceDate") == today.replace("-", "") and (r.get("price") or 0) > 0}
        if not prices:
            raise ValueError("No dated market prices for current trading session")
        aligned = aligned and all(c in prices for c in core if research[c]["score"] is not None)
        cohort = signal(rows, research, today) if aligned and session_of(track["updatedAt"]) == today else None
        advance(book, sessions, prices, today, cohort)
        save("growth_cohorts.json", book)
    save("growth_research.json", dict(trackUpdatedAt=track["updatedAt"], aligned=aligned,
         core=len(core), covered=covered, items=research, review=review(book), cohorts=len(book)))
    print(f"Growth research: aligned={aligned}, core coverage={covered}/{len(core)}, cohorts={len(book)}")
    if not aligned:
        raise SystemExit("Growth research unavailable or core candidates missing from DART")


if __name__ == "__main__":
    main()
