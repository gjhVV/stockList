"""What did stocks look like at their low before they rose? Research only: nothing here may feed an order.

Every one-year low of every listed stock is collected with data known that day, whether the stock later rose
or not. Looking only at the winners would make any common trait look like a cause.
"""
import os
import re
import threading
import time
import zipfile
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from xml.etree import ElementTree

import numpy as np
import requests

import collect_52w_history as history
import low52_value_growth as dart
from backtest import add_fundamentals, compare, filed_year
from quant_common import get_logger, load_config, load_env, load_json, save_json
from quant_execution_core import KST, compute_net_return_pct
from stock_ranker import load_weights, weighted_score

OUT_STUDY = "data/riser_lows_study.json"
REPORTS = "data/riser_lows_reports.json"
LOOKBACK = 220        # sessions a low must undercut; one-year candle downloads allow no more
HOLD = 60
RISER_TOP = 0.20      # share of each month's lows, by index-relative return, that counts as risen (and as fallen)
RIDGE = 0.1           # shrinks every coefficient, so related features share the weight
# shortcut: 6-point L2 grid over linear model, expand to non-linear ensemble only after holdout opens or sample exceeds 10k
RIDGE_GRID = (0.05, 0.1, 0.3, 1.0, 3.0, 10.0)
MIN_TRAIN = 300
MIN_EVENTS = 1000
# Lows between these days are the one-time holdout and its margin (docs/superpowers/specs/2026-12-29-riser-lows-holdout.md).
EARLY_UNTIL, LATE_FROM = "20221231", "20241001"
DART_BATCH = 100
DART_BUDGET_SEC = 12 * 60  # the workflow step stops at 20 minutes
CORP_DAYS = 7           # company codes hardly change and the list is a slow download
VARIANTS = {"pattern": {"pattern": 1.0}, "value": {"value": 1.0}, "blend": {"pattern": 0.5, "value": 0.5},
            "quarter": {"quarter": 1.0}}
VARIANT_NAMES = {"pattern": "저점 모습만", "value": "저평가만", "blend": "저점 모습 + 저평가", "quarter": "분기 이익 개선만"}
FEATURES = {
    "drop60": "60일 고점 대비 하락률", "drop20": "저점 전 20일 등락", "drop5": "저점 전 5일 등락",
    "range20": "20일 하루 변동폭", "rangeChange": "변동폭 변화(20일/이전 40일)", "volLow": "저점 5일 거래대금(60일 대비)",
    "volAfter": "저점 후 거래대금(20일 대비)", "bounce": "저점 후 반등", "upDays": "저점 후 상승일 비율",
    "ma20Gap": "20일선 대비 위치", "closePos": "저점일 종가 위치", "logValue": "거래대금 규모", "rs60": "60일 지수 대비 수익",
}
QUARTER_LABEL = "분기 영업이익 변화(전년 동기 매출 대비 %p)"
QUARTER_ENDS = {"11013": "03.31", "11012": "06.30", "11014": "09.30", "11011": "12.31"}
QUARTER_NAMES = {"11013": "1분기", "11012": "2분기", "11014": "3분기", "11011": "4분기"}
log = get_logger("riser_lows_study")


class Series:
    """Daily prices as arrays, oldest first, with dates as YYYYMMDD."""

    def __init__(self, dates, close, high, low, volume):
        self.d = list(dates)
        self.c, self.h, self.l, self.v = (np.array(x, dtype=float) for x in (close, high, low, volume))
        self.h = np.maximum(self.h, self.c)
        self.l = np.where(self.l > 0, np.minimum(self.l, self.c), self.c)  # halted days carry no range


def signal_at(s, p, confirm):
    """Index of the signal day for a low at p, or None. Uses nothing after that day."""
    sig = p + confirm
    if p < LOOKBACK - 1 or sig >= len(s.c):
        return None
    if s.c[p] >= s.c[p - LOOKBACK + 1:p].min() or s.c[p + 1:sig + 1].min() < s.c[p]:
        return None
    return sig


def find_lows(s, confirm):
    """(low, signal) pairs. Signals of one stock are more than a holding period apart."""
    out, last = [], -HOLD - 1
    for p in range(LOOKBACK - 1, len(s.c) - confirm):
        if p + confirm > last + HOLD:
            sig = signal_at(s, p, confirm)
            if sig is not None:
                out.append((p, sig))
                last = sig
    return out


def features(s, p, sig, index):
    """State at the low p and up to the signal day. None when the stock was not tradable or data is short."""
    if p < 60 or (s.v[p - 4:sig + 1] <= 0).sum() >= 2 or s.d[p - 60] not in index or s.d[p] not in index:
        return None
    low, value = s.c[p], s.c * s.v
    ranges = (s.h - s.l) / s.c * 100
    base20, base60 = value[p - 19:p + 1].mean(), value[p - 59:p + 1].mean()
    older = ranges[p - 59:p - 19].mean()
    if base20 <= 0 or older <= 0:
        return None
    values = {
        "drop60": (low / s.c[p - 60:p].max() - 1) * 100,
        "drop20": (low / s.c[p - 20] - 1) * 100,
        "drop5": (low / s.c[p - 5] - 1) * 100,
        "range20": ranges[p - 19:p + 1].mean(),
        "rangeChange": ranges[p - 19:p + 1].mean() / older,
        "volLow": value[p - 4:p + 1].mean() / base60,
        "volAfter": value[p + 1:sig + 1].mean() / base20,
        "bounce": (s.c[sig] / low - 1) * 100,
        "upDays": (np.diff(s.c[p:sig + 1]) > 0).mean() * 100,
        "ma20Gap": (s.c[sig] / s.c[sig - 19:sig + 1].mean() - 1) * 100,
        "closePos": (low - s.l[p]) / (s.h[p] - s.l[p]) * 100 if s.h[p] > s.l[p] else 50.0,
        "logValue": float(np.log10(base20)),
        "rs60": (low / s.c[p - 60] - index[s.d[p]] / index[s.d[p - 60]]) * 100,
    }
    return {k: round(float(v), 4) for k, v in values.items()}


def traded_value(s, sig):
    return float((s.c[sig - 19:sig + 1] * s.v[sig - 19:sig + 1]).mean())


def settle(s, entry, days):
    """(sale, end day) of a purchase held for HOLD market sessions, or None while the period is still running.

    A halted stock is sold on its first traded day after the period. One that never trades again is settled
    at its last traded price, so a delisting stays in the sample as the loss it was.
    """
    end = bisect_left(days, s.d[entry]) + HOLD
    if end >= len(days):
        return None
    traded = [i for i in range(entry, len(s.c)) if s.v[i] > 0]
    sale = next((i for i in traded if s.d[i] >= days[end]), None)
    return (traded[-1], days[end]) if sale is None else (sale, s.d[sale])


def is_open(day):
    """Whether a low signalled on this day may be studied. The holdout stays closed."""
    day = day.replace(".", "")
    return day <= EARLY_UNTIL or day >= LATE_FROM


def past_events(code, s, index, confirm, min_value, wanted=None):
    """Lows whose 60-session result is known. Entry is the next traded close. `wanted` skips signal days."""
    out, days = [], sorted(index)
    for p, sig in find_lows(s, confirm):
        if wanted and not wanted(s.d[sig]):
            continue
        entry = next((i for i in range(sig + 1, len(s.c)) if s.v[i] > 0), None)
        if entry is None or s.d[entry] not in index or traded_value(s, sig) < min_value:
            continue
        sold = settle(s, entry, days)
        if sold is None:
            continue
        sale, end = sold
        f = features(s, p, sig, index)
        if f is None or end not in index:
            continue
        net = compute_net_return_pct(s.c[entry], s.c[sale])
        # Highest close of the past year against the closes of the holding period only.
        high = s.c[max(0, sig - LOOKBACK + 1):sig + 1].max()
        due = days[bisect_left(days, s.d[entry]) + HOLD]
        held = s.c[entry:bisect_right(s.d, due)]
        day = s.d[sig]
        out.append({"code": code, "date": f"{day[:4]}.{day[4:6]}.{day[6:]}", "exit": end, "close": float(s.c[sig]),
                    "net": net, "alpha": net - (index[end] / index[s.d[entry]] - 1) * 100, "features": f, "parts": {},
                    "newHigh": bool(held.max() > high), "toHigh": float((high / s.c[entry] - 1) * 100), "settled": s.d[sale] < end, "sig": sig})
    return out


def label_risers(events):
    """Mark the best and worst lows of each month, so a rising or falling market does not decide the label.

    Volatile stocks crowd both ends. Comparing the best with all others would call volatility a good sign,
    so risers are compared with fallers.
    """
    months = defaultdict(list)
    for e in events:
        months[e["date"][:7]].append(e)
    for group in months.values():
        ordered = sorted(group, key=lambda e: (-e["alpha"], e["code"]))
        cut = round(len(group) * RISER_TOP)
        for i, e in enumerate(ordered):
            e["riser"], e["faller"] = i < cut, i >= len(group) - cut


def standings(events):
    """Place of each low among the given ones of its month (1 best, 0 worst), which is what the model learns.

    Ranked anew for every training set: a place among the whole month would tell about results still to come.
    """
    months = defaultdict(list)
    for i, e in enumerate(events):
        months[e["date"][:7]].append(i)
    out = np.empty(len(events))
    for group in months.values():
        ordered = sorted(group, key=lambda i: (-events[i]["alpha"], events[i]["code"]))
        out[ordered] = 1 - (np.arange(len(group)) + 0.5) / len(group)
    return out


def matrix(rows):
    return np.array([[r[k] for k in FEATURES] for r in rows], dtype=float)


def _fit_ridge(events, ridge):
    x = matrix([e["features"] for e in events])
    lo, hi = np.percentile(x, [1, 99], axis=0)
    x = np.clip(x, lo, hi)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-9)
    z, y = (x - mean) / std, standings(events)
    coef = np.linalg.solve(z.T @ z + ridge * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    raw = z @ coef
    return {"lo": lo.tolist(), "hi": hi.tolist(), "mean": mean.tolist(), "std": std.tolist(),
            "coef": coef.tolist(), "scale": np.percentile(raw, range(101)).tolist(), "ridge": float(ridge)}


def select_ridge(events):
    """Pick the L2 shrinkage with highest inner walk-forward rank correlation using only settled past lows."""
    months = defaultdict(list)
    for e in events:
        months[e["date"][:7]].append(e)
    splits = []
    for _, group in sorted(months.items()):
        if len(group) < 5:
            continue
        first = min(e["date"] for e in group).replace(".", "")
        train = [e for e in events if e["exit"] < first]
        if len(train) < MIN_TRAIN:
            continue
        x_tr = matrix([e["features"] for e in train])
        lo, hi = np.percentile(x_tr, [1, 99], axis=0)
        x_tr = np.clip(x_tr, lo, hi)
        mean, std = x_tr.mean(axis=0), np.maximum(x_tr.std(axis=0), 1e-9)
        z_tr = (x_tr - mean) / std
        y_tr = standings(train)
        z_va = (np.clip(matrix([e["features"] for e in group]), lo, hi) - mean) / std
        y_va = standings(group)
        if np.std(y_va) <= 1e-9:
            continue
        splits.append((z_tr.T @ z_tr, z_tr.T @ (y_tr - y_tr.mean()), len(z_tr), z_va, y_va))
    if len(splits) < 2:
        return RIDGE, None
    eye = np.eye(len(FEATURES))
    best_ridge, best_corr = RIDGE, -2.0
    for ridge in RIDGE_GRID:
        corrs = []
        for ztz, zty, n_tr, z_va, y_va in splits:
            pred = z_va @ np.linalg.solve(ztz + ridge * n_tr * eye, zty)
            if np.std(pred) > 1e-9:
                corrs.append(float(np.corrcoef(pred, y_va)[0, 1]))
        score = float(np.mean(corrs)) if corrs else -1.0
        if score > best_corr + 1e-6:
            best_ridge, best_corr = float(ridge), score
    return best_ridge, (round(best_corr, 4) if best_corr > -1.5 else None)


def fit(events, ridge=None):
    """Shrunken linear fit of the later standing on the standardised low features."""
    if ridge is None:
        best_ridge, cv_corr = select_ridge(events)
    else:
        best_ridge, cv_corr = float(ridge), None
    model = _fit_ridge(events, best_ridge)
    if cv_corr is not None:
        model["cvCorr"] = cv_corr
    return model


def pattern_scores(model, rows):
    """0 to 100: the share of past lows that looked less like a later riser."""
    if not rows:
        return []
    x = np.clip(matrix(rows), model["lo"], model["hi"])
    raw = (x - np.array(model["mean"])) / np.array(model["std"]) @ np.array(model["coef"])
    return [round(float(v), 1) for v in np.interp(raw, model["scale"], range(101))]


def walk_forward(events):
    """Score each month with a model fitted only on lows whose result was already known."""
    months = defaultdict(list)
    for e in events:
        months[e["date"][:7]].append(e)
    for _, group in sorted(months.items()):
        first = min(e["date"] for e in group).replace(".", "")
        train = [e for e in events if e["exit"] < first]
        if len(train) >= MIN_TRAIN:
            for e, score in zip(group, pattern_scores(fit(train), [e["features"] for e in group])):
                e["parts"]["pattern"] = score


def auc(values, risen):
    """Chance that a later riser had the higher value. 0.5 means no difference."""
    ordered = np.sort(values[~risen])
    below, upto = np.searchsorted(ordered, values[risen], "left"), np.searchsorted(ordered, values[risen], "right")
    return float(((below + upto) / 2).mean() / len(ordered))


def contrast(key, label, x, risen, half):
    """Median and separation of one measure, for lows sorted by date and split at `half`."""
    def separation(part):
        up, down = part.sum(), (~part).sum()
        return 2 * ((up + down + 1) / (12 * up * down)) ** 0.5
    if min(risen[:half].sum(), (~risen[:half]).sum(), risen[half:].sum(), (~risen[half:]).sum()) == 0:
        return None
    old, new = auc(x[:half], risen[:half]), auc(x[half:], risen[half:])
    return {"key": key, "label": label, "riser": round(float(np.median(x[risen])), 2),
            "other": round(float(np.median(x[~risen])), 2), "auc": round(auc(x, risen), 3),
            "aucOld": round(old, 3), "aucNew": round(new, 3),
            "stable": bool((old - 0.5) * (new - 0.5) > 0 and abs(old - 0.5) >= separation(risen[:half])
                           and abs(new - 0.5) >= separation(risen[half:]))}


def describe(events):
    """How later risers differed from later fallers at their low. Stable means that the older and the newer
    half each show the same difference, beyond two standard errors."""
    events = sorted((e for e in events if e["riser"] or e["faller"]), key=lambda e: e["date"])
    middle = events[len(events) // 2]["date"]

    def split(rows):
        return np.array([e["riser"] for e in rows], dtype=bool), bisect_left([e["date"] for e in rows], middle)

    x, (risen, half) = matrix([e["features"] for e in events]), split(events)
    out = [contrast(key, label, x[:, i], risen, half) for i, (key, label) in enumerate(FEATURES.items())]
    known = [e for e in events if "quarter" in e]
    if known:
        out.append(contrast("quarter", QUARTER_LABEL, np.array([e["quarter"] for e in known]), *split(known)))
    out = [r for r in out if r]
    return sorted(out, key=lambda r: (-r["stable"], -abs(r["auc"] - 0.5)))


class Reports:
    """DART figures by report, fetched in parallel and kept in a file.

    DART answers some GitHub regions many times slower, so every finished request is saved at once: a run
    that hits its time limit leaves less for the next one. Filed reports are not fetched again.
    """

    def __init__(self, path, api_key, retry_days):
        self.path, self.key, self.retry_days = path, api_key, retry_days
        saved = load_json(path, {}) or {}
        self.corp, self.corp_day, self.data = saved.get("corp") or {}, saved.get("corpDay") or "", saved.get("reports") or {}
        self.today = datetime.now(KST).strftime("%Y-%m-%d")

    def _old(self, day, days):
        return not day or (datetime.fromisoformat(self.today) - datetime.fromisoformat(day)).days >= days

    def _save(self):
        save_json(self.path, {"corpDay": self.corp_day, "corp": self.corp, "reports": self.data}, indent=None, separators=(",", ":"))

    def missing(self, year, report, codes):
        """Codes whose report was not asked for yet, or is due for another look."""
        have = self.data.get(f"{year}:{report}") or {}
        return sorted(c for c in codes if self.corp.get(c) and (
            c not in have or ("tried" in have[c] and self._old(have[c]["tried"], self.retry_days))))

    def fetch(self, wanted, budget_sec):
        """Fetch {(year, report code): stock codes} and return how many are still missing. DART errors are raised."""
        started = time.monotonic()
        if self._old(self.corp_day, CORP_DAYS):
            with requests.Session() as session:
                self.corp, self.corp_day = dart._corporations(session, self.key), self.today
            self._save()
        jobs = []
        for (year, report), codes in sorted(wanted.items()):
            missing = self.missing(year, report, codes)
            jobs += [(year, report, missing[i:i + DART_BATCH]) for i in range(0, len(missing), DART_BATCH)]

        local, lock, state = threading.local(), threading.Lock(), {"next": 0.0}

        def one(job):
            year, report, part = job
            if time.monotonic() - started > budget_sec:
                return None
            if not hasattr(local, "session"):
                local.session = requests.Session()
            with lock:
                start = max(time.monotonic(), state["next"])
                state["next"] = start + dart.MIN_INTERVAL_SEC
            time.sleep(max(0.0, start - time.monotonic()))
            return dart._statements(local.session, {"crtfc_key": self.key, "bsns_year": year, "reprt_code": report},
                                    corp_code=",".join(self.corp[c] for c in part))

        pool, done = ThreadPoolExecutor(max_workers=dart.WORKERS), 0
        try:
            futures = {pool.submit(one, job): job for job in jobs}
            for future in as_completed(futures):
                (year, report, part), rows = futures[future], future.result()
                if rows is None:
                    continue
                groups = defaultdict(list)
                for row in rows:
                    groups[str(row.get("stock_code", "")).strip().zfill(6), row.get("fs_div")].append(row)
                store = self.data.setdefault(f"{year}:{report}", {})
                for c in part:
                    filed = {scope: {"accounts": dart._accounts(groups[c, scope]),
                                     "period": period_accounts(groups[c, scope], f"{year}.{QUARTER_ENDS[report]}")}
                             for scope in ("CFS", "OFS") if groups.get((c, scope))}
                    store[c] = filed or {"tried": self.today}
                self._save()
                done += 1
        finally:
            pool.shutdown(cancel_futures=True)
        left = sum(len(self.missing(y, r, codes)) for (y, r), codes in wanted.items())
        log.info("DART: %d of %d requests in %.0fs, %d reports left", done, len(jobs), time.monotonic() - started, left)
        return left

    def get(self, code, year, report, scope):
        return ((self.data.get(f"{year}:{report}") or {}).get(code) or {}).get(scope) or {}

    def annual(self, code, year):
        return (self.get(code, year, "11011", "CFS") or self.get(code, year, "11011", "OFS")).get("accounts") or {}

    def quarter(self, code, day):
        """Change of the newest quarter due by this day. Both reports of a fourth quarter use the same scope."""
        year, report = quarter_due(day)
        for scope in ("CFS", "OFS"):
            found = quarter_change(year, report, self.get(code, year, report, scope).get("period"),
                                   self.get(code, year, "11014", scope).get("period"))
            if found:
                return found
        return None


def quarter_reports(day):
    """Reports needed for the quarter of this day. A fourth quarter also needs the first nine months."""
    year, report = quarter_due(day)
    return [(year, report)] + ([(year, "11014")] if report == "11011" else [])


def quarter_due(day):
    """(business year, report code) of the newest quarter surely public on this day (YYYY.MM.DD).

    Quarterly reports are due 45 days after the quarter. Five more days cover weekends and short extensions.
    """
    year, md = int(day[:4]), day[5:]
    if md < "04.01":
        return year - 1, "11014"
    if md < "05.20":
        return year - 1, "11011"
    return year, "11013" if md < "08.20" else "11012" if md < "11.20" else "11014"


def period_accounts(rows, end):
    """Sales and operating income of a report: three months, year to date, and the same periods a year before.
    Reports for a different period end are ignored: other fiscal years publish later than quarter_due assumes."""
    out = {}
    for row in rows:
        name = (row.get("account_nm") or "").replace(" ", "")
        field = ("revenue" if name in ("매출액", "수익(매출액)", "영업수익") else
                 "op" if name in ("영업이익", "영업손실", "영업이익(손실)") else None)
        if field is None or field in out or row.get("currency") not in (None, "", "KRW"):
            continue
        dates = re.findall(r"\d{4}\.\d{2}\.\d{2}", row.get("thstrm_dt") or "")
        if dates and dates[-1] != end:
            continue
        out[field] = {k: dart._num(row.get(name)) for k, name in (
            ("now", "thstrm_amount"), ("prev", "frmtrm_amount"), ("sum", "thstrm_add_amount"), ("prevSum", "frmtrm_add_amount"))}
    return out if len(out) == 2 else None


def quarter_change(year, report, own, third=None):
    """Operating income of the quarter against a year before, or None. The fourth quarter is the annual
    figure minus the first nine months, which `third` carries."""
    if not own or (report == "11011" and not third):
        return None

    def pair(field):
        a = own[field]
        if report == "11011":
            values = (a["now"], third[field]["sum"], a["prev"], third[field]["prevSum"])
            return None if None in values else (values[0] - values[1], values[2] - values[3])
        # Both sides must cover the same length, so a missing side switches both to year to date.
        for now, prev in (("now", "prev"), ("sum", "prevSum")):
            if a[now] is not None and a[prev] is not None:
                return a[now], a[prev]
        return None
    sales, op = pair("revenue"), pair("op")
    if not sales or not op or sales[1] <= 0:
        return None
    return {"period": f"{year}년 {QUARTER_NAMES[report]}", "op": op[0], "opPrev": op[1],
            "change": round((op[0] - op[1]) / sales[1] * 100, 2)}


def quarter_score(change):
    """50 means unchanged. Scaled by sales, so a tiny or negative base cannot fake a huge growth rate."""
    return round(50 + 50 * float(np.tanh(change / 5)), 2)


def value_score(parts):
    weights = {k: w for k, w in load_weights().items() if k in ("growth", "value", "quality")}
    return weighted_score(parts, weights)


def propose(variants, active):
    """Name a better method only when it beat random picks and the one in use did not."""
    good = [k for k, v in variants.items() if v.get("status") == "무작위보다 우위"]
    if active in good or not good:
        return None
    return max(good, key=lambda k: variants[k]["excessPct"])


def new_highs(events):
    """How often a low reached a new one-year high within the holding period. For reference, never a verdict."""
    def share(rows):
        return round(float(np.mean([e["newHigh"] for e in rows]) * 100), 1) if rows else None
    return {"all": share(events), "risers": share([e for e in events if e["riser"]]), "fallers": share([e for e in events if e["faller"]]),
            "toHighPct": round(float(np.median([e["toHigh"] for e in events])), 1)}


def by_period(tested, weights, cfg):
    """The same comparison before and after the holdout. For reference: a real edge should show in both."""
    parts = {"early": [e for e in tested if e["date"].replace(".", "") <= EARLY_UNTIL],
             "late": [e for e in tested if e["date"].replace(".", "") >= LATE_FROM]}
    found = {name: compare(rows, weights, cfg) for name, rows in parts.items()}
    return {name: {k: r.get(k) for k in ("trades", "months", "avgNetPct", "randomAvgNetPct", "pValue")} for name, r in found.items()}


def left_out(events):
    """Why scored lows missed the comparison and how they did, so that hidden losses are seen."""
    groups = defaultdict(list)
    for e in events:
        if "pattern" in e["parts"]:
            groups["비교됨" if "value" in e["parts"] else e.get("left", "재무 자료 없음")].append(e)
    return {reason: {"count": len(rows), "delisted": sum(e.get("delisted", False) for e in rows),
                     "avgNetPct": round(float(np.mean([e["net"] for e in rows])), 2)} for reason, rows in groups.items()}


def study(events, accounts, market, active, quarters):
    events = [e for e in events if is_open(e["date"])]
    label_risers(events)
    walk_forward(events)
    add_fundamentals(events, accounts, market)
    for e in events:
        if "growth" in e["parts"]:
            e["parts"]["value"] = value_score(e["parts"])
        q = quarters.get(f"{e['code']}:{e['date']}")
        if q:
            e["quarter"] = q["change"]
            e["parts"]["quarter"] = quarter_score(q["change"])
    tested = [e for e in events if {"pattern", "value"} <= set(e["parts"])]
    cfg = {**load_config()["backtest"], "hold_days": HOLD}
    variants = {k: compare(tested, w, cfg, len(VARIANTS)) for k, w in VARIANTS.items()}
    for name, weights in VARIANTS.items():
        variants[name]["periods"] = by_period(tested, weights, cfg)
    dates = [e["date"] for e in events]
    return {
        "events": len(events), "risers": sum(e["riser"] for e in events), "tested": len(tested),
        "withQuarter": sum("quarter" in e["parts"] for e in tested),
        "from": min(dates), "to": max(dates), "holdDays": HOLD, "newHigh": new_highs(events), "settled": sum(e["settled"] for e in events),
        "delisted": sum(e.get("delisted", False) for e in events), "delistedTested": sum(e.get("delisted", False) for e in tested),
        "leftOut": left_out(events), "source": "금융위원회_주식시세정보(공공데이터포털)", "features": describe(events),
        "model": fit(events), "variants": variants, "active": active, "proposal": propose(variants, active),
        "limits": ["거래정지 중인 종목은 정지 직전 가격으로 계산", "DART 재무가 없는 종목은 방식 비교에서 빠짐",
                   "DART 정정공시는 고친 뒤 금액으로 조회됨", "같은 시기 종목은 함께 움직여 p값이 실제보다 좋게 나올 수 있음"],
    }


def collect(cfg):
    """Lows of the open periods from every common stock, delisted ones included."""
    import public_prices  # it reuses Series from this file

    index_rows = {m: history.fetch_fchart_ohlcv(m, count=2500)[0] for m in ("KOSPI", "KOSDAQ")}
    if not all(index_rows.values()):
        raise SystemExit("Index series unavailable. Previous study kept.")
    index = {m: {r["date"].replace(".", ""): r["close"] for r in rows} for m, rows in index_rows.items()}
    days = public_prices.stored_days([d for d in sorted(index["KOSPI"]) if d >= public_prices.FIRST_DAY])
    index = {m: {d: v for d, v in closes.items() if days[0] <= d <= days[-1]} for m, closes in index.items()}
    events = []
    for code, stock in sorted(public_prices.load(days).items()):
        # Lows of the holdout are not even computed.
        for e in past_events(code, stock["series"], index[stock["market"]], cfg["confirm_days"], cfg["min_value_krw"], is_open):
            events.append({**e, "cap": stock["cap"][e["sig"]], "delisted": stock["last"] < days[-1]})
    log.info("prices from %s to %s", days[0], days[-1])
    return events


def main(keep_proposal=False):
    load_env()
    cfg = load_config()["riser_lows"]
    try:
        events = collect(cfg)
    finally:
        history.close_all_sessions()
    log.info("prices ready: %d past lows", len(events))
    if len(events) < MIN_EVENTS:
        raise SystemExit(f"Only {len(events)} past lows (minimum {MIN_EVENTS}). Previous study kept.")
    accounts, quarters, key = {}, {}, os.environ.get("OPENDART_API_KEY", "")
    if key:
        try:
            reports, wanted = Reports(REPORTS, key, retry_days=30), defaultdict(set)
            for e in events:
                for need in [(filed_year(e["date"]), "11011"), *quarter_reports(e["date"])]:
                    wanted[need].add(e["code"])
            left = reports.fetch(wanted, DART_BUDGET_SEC)
        except (requests.RequestException, RuntimeError, ValueError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
            # The message is left out because request URLs carry the API key.
            raise SystemExit(f"DART stopped ({type(exc).__name__}). Previous study kept.") from None
        if left:
            # A study on the companies that happened to load first would not be a fair sample.
            raise SystemExit(f"{left} DART reports still missing. Previous study kept; the next run continues.")
        for e in events:
            year = filed_year(e["date"])
            accounts[f"{e['code']}:{year}"] = reports.annual(e["code"], year)
            quarter = reports.quarter(e["code"], e["date"])
            if quarter:
                quarters[f"{e['code']}:{e['date']}"] = quarter
    market = {r["code"]: r for r in (load_json("data/latest_flow.json", {}).get("stocks") or [])}
    result = study(events, accounts, market, cfg["active"], quarters)
    if keep_proposal:
        # Daily runs keep the prior weekly proposal so p < 0.0125 is not peeked every trading day.
        result["proposal"] = load_json(OUT_STUDY, {}).get("proposal")
    save_json(OUT_STUDY, {"updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"), "status": "ok", **result})
    log.info("lows=%d risers=%d tested=%d quarter=%d proposal=%s", result["events"], result["risers"], result["tested"], result["withQuarter"], result["proposal"])
    log.info("new high within %d sessions: %s | settled at the last traded price: %d | delisted: %d, of them compared: %d", HOLD,
             result["newHigh"], result["settled"], result["delisted"], result["delistedTested"])
    for reason, r in result["leftOut"].items():
        log.info("%s: %s", reason, r)
    for e in events:
        if e.get("delisted"):
            log.info("delisted %s %s net=%.1f%% %s", e["code"], e["date"], e["net"], e.get("left") or ("compared" if "pattern" in e["parts"] else "before the first model"))
    # Samples to compare with the filings by hand, largest companies first.
    for name, q in sorted(quarters.items(), key=lambda x: -(market.get(x[0][:6]) or {}).get("marketValue", 0))[:8]:
        log.info("quarter sample %s %s op=%s before=%s change=%s", name, q["period"], q["op"], q["opPrev"], q["change"])
    for f in result["features"]:
        log.info("%s riser=%s other=%s auc=%s (%s/%s) stable=%s", f["key"], f["riser"], f["other"], f["auc"], f["aucOld"], f["aucNew"], f["stable"])
    for name, v in result["variants"].items():
        log.info("%s: %s | %s", name, v["status"], {k: v.get(k) for k in ("trades", "months", "avgNetPct", "randomAvgNetPct", "pValue", "newHighPct", "poolNewHighPct")})
        log.info("%s by period: %s", name, v["periods"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-proposal", action="store_true", help="preserve the prior weekly proposal on daily runs")
    main(keep_proposal=parser.parse_args().keep_proposal)
