"""Count purchases of the past studies that were bought or sold on days of the sealed holdout period.

A low signalled before the holdout can still use its prices when the stock was halted for months after the signal.
Only dates and counts are logged. No return is computed.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import collect_52w_history as history
import public_prices
from quant_common import get_logger, load_config
from riser_lows_study import EARLY_UNTIL, LATE_FROM, features, find_lows, is_open, settle, traded_value
from trader_rule_study import entry_after, price_days

SEALED_FROM = "20230401"
log = get_logger("check_sealed_use")


def sealed(day):
    return SEALED_FROM <= day < LATE_FROM


def purchase(s, t, days):
    """(signal, buy, sale) days as the studies count them, or None when they leave the purchase out."""
    entry = entry_after(s, t)
    sold = settle(s, entry, days) if entry is not None else None
    return (s.d[t], s.d[entry], s.d[sold[0]]) if sold else None


def low_signals(s, index, cfg):
    """The same lows as riser_lows_study.past_events."""
    return [sig for p, sig in find_lows(s, cfg["confirm_days"]) if is_open(s.d[sig])
            and traded_value(s, sig) >= cfg["min_value_krw"] and features(s, p, sig, index) is not None]


def report(name, trades):
    early = [t for t in trades if t[1] <= EARLY_UNTIL]
    bought, sold = [t for t in early if sealed(t[2])], [t for t in early if sealed(t[3])]
    log.info("%s: %d purchases, %d signalled by %s | bought in the sealed period %d, sold in it %d (%d stocks), by signal month %s",
             name, len(trades), len(early), EARLY_UNTIL, len(bought), len(sold), len({t[0] for t in sold}),
             dict(sorted(Counter(t[1][:6] for t in sold).items())))
    log.info("%s: sold after the sealed period %d, bought later than the next session %d", name,
             sum(t[3] >= LATE_FROM for t in early), sum(t[4] for t in trades))
    for t in sold[:40]:
        log.info("%s: %s signal %s buy %s sale %s", name, *t[:4])


def main():
    cfg = load_config()["riser_lows"]
    try:
        rows = {m: history.fetch_fchart_ohlcv(m, count=2500)[0] for m in ("KOSPI", "KOSDAQ")}
    finally:
        history.close_all_sessions()
    if not all(rows.values()):
        raise SystemExit("Index series unavailable")
    index = {m: {r["date"].replace(".", ""): r["close"] for r in rs} for m, rs in rows.items()}
    days = public_prices.stored_days([d for d in sorted(index["KOSPI"]) if d >= public_prices.FIRST_DAY])
    at, stocks = {d: i for i, d in enumerate(days)}, public_prices.load(days)

    def trades(signals):
        out = []
        for code, found in signals.items():
            for t in found:
                bought = purchase(stocks[code]["series"], t, days)
                if bought:
                    out.append((code, *bought, at[bought[1]] > at[bought[0]] + 1))
        return out

    report("riser lows", trades({c: low_signals(s["series"], index[s["market"]], cfg) for c, s in stocks.items()}))
    with ProcessPoolExecutor() as pool:
        found = pool.map(price_days, [s["series"] for s in stocks.values()], chunksize=20)
        # Every passing day, so this is an upper bound: the study buys only the first of them and also asks for investor flow.
        passing = {c: [x["t"] for x in xs if x["buy"]] for c, xs in zip(stocks, found)}
    report("trading rule (upper bound)", trades(passing))


if __name__ == "__main__":
    main()
