import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="페이증권 | 전종목 투자자별 연속 순매수 상위",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.naver.com/",
}


def parse_num(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val) if val == val else 0.0
    cleaned = re.sub(r"[^\d.-]", "", str(val).replace(",", ""))
    try:
        return float(cleaned) if cleaned else 0.0
    except ValueError:
        return 0.0


def calc_streak(values: list[float]) -> tuple[int, float]:
    streak = 0
    sum_5d = 0.0
    for idx, v in enumerate(values):
        if idx < 5:
            sum_5d += v
        if v > 0:
            streak += 1
        else:
            break
    return streak, sum_5d


@st.cache_data(ttl=600, show_spinner=False)
def fetch_indices() -> dict:
    out = {}
    for mkt in ["KOSPI", "KOSDAQ"]:
        try:
            r = requests.get(
                f"https://m.stock.naver.com/api/index/{mkt}/basic",
                headers=HEADERS,
                timeout=5,
            )
            r.raise_for_status()
            d = r.json()
            diff = parse_num(d.get("compareToPreviousClosePrice"))
            ratio = parse_num(d.get("fluctuationsRatio"))
            dir_code = (d.get("compareToPreviousPrice") or {}).get("code", "")
            if dir_code in ("4", "5") and ratio > 0:
                ratio = -ratio
            out[mkt] = {
                "price": d.get("closePrice") or "-",
                "diff": diff,
                "changePct": ratio,
            }
        except Exception:
            out[mkt] = {"price": "-", "diff": 0.0, "changePct": 0.0}
    return out


def _parse_market_items(stocks: list[dict], market_code: str) -> list[dict]:
    items = []
    for s in stocks or []:
        if s.get("stockEndType") and s.get("stockEndType") != "stock":
            continue
        code = str(s.get("itemCode", "")).strip()
        name = str(s.get("stockName", "")).strip()
        close_price = parse_num(s.get("closePrice"))
        if not code or not name or close_price <= 0:
            continue

        diff = parse_num(s.get("compareToPreviousClosePrice"))
        ratio = parse_num(s.get("fluctuationsRatio"))
        dir_code = (s.get("compareToPreviousPrice") or {}).get("code", "")
        if dir_code in ("4", "5") and diff > 0:
            diff = -diff
        if dir_code in ("4", "5") and ratio > 0:
            ratio = -ratio

        items.append(
            {
                "code": code.zfill(6),
                "name": name,
                "market": "코스피" if market_code == "KOSPI" else "코스닥",
                "marketCode": market_code,
                "price": int(close_price),
                "diff": diff,
                "changePct": ratio,
                "marketValue": parse_num(s.get("marketValue")),
            }
        )
    return items


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_stocks_list(scope: str = "ALL") -> list[dict]:
    max_per_market = 100 if scope == "200" else 250 if scope == "500" else 4000
    page_size = 100
    all_items = []
    tasks = []

    for mkt in ["KOSPI", "KOSDAQ"]:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{mkt}?page=1&pageSize={page_size}"
        r = requests.get(url, headers=HEADERS, timeout=8)
        r.raise_for_status()
        d = r.json()
        total_count = min(int(d.get("totalCount", 0)), max_per_market)
        all_items.extend(_parse_market_items(d.get("stocks", []), mkt))
        total_pages = (total_count + page_size - 1) // page_size
        for p in range(2, total_pages + 1):
            tasks.append((mkt, p))

    def _page_job(t):
        mkt, p = t
        u = f"https://m.stock.naver.com/api/stocks/marketValue/{mkt}?page={p}&pageSize={page_size}"
        resp = requests.get(u, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        return _parse_market_items(resp.json().get("stocks", []), mkt)

    if tasks:
        with ThreadPoolExecutor(max_workers=20) as pool:
            for fut in as_completed([pool.submit(_page_job, t) for t in tasks]):
                try:
                    all_items.extend(fut.result())
                except Exception:
                    pass

    seen = set()
    deduped = []
    for item in sorted(all_items, key=lambda x: x["marketValue"], reverse=True):
        if item["code"] in seen:
            continue
        seen.add(item["code"])
        item["rank"] = len(deduped) + 1
        deduped.append(item)
    return deduped


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_trend(code: str) -> dict:
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=12&page=1"
        r = requests.get(url, headers=HEADERS, timeout=6)
        r.raise_for_status()
        raw = r.json()
        rows = raw if isinstance(raw, list) else (raw.get("trends") or raw.get("items") or [])
        if rows:
            f_vals, i_vals, p_vals, hist = [], [], [], []
            for row in rows:
                f_v = parse_num(row.get("foreignerPureBuyQuant"))
                i_v = parse_num(row.get("organPureBuyQuant"))
                raw_p = row.get("individualPureBuyQuant")
                p_v = parse_num(raw_p) if raw_p is not None else -(f_v + i_v)
                f_vals.append(f_v)
                i_vals.append(i_v)
                p_vals.append(p_v)
                dt = re.sub(
                    r"(\d{4})(\d{2})(\d{2})",
                    r"\1.\2.\3",
                    str(row.get("bizdate") or row.get("localTradedAt") or ""),
                )
                hist.append(
                    {
                        "date": dt,
                        "close": int(parse_num(row.get("closePrice"))),
                        "foreign": int(f_v),
                        "inst": int(i_v),
                        "indiv": int(p_v),
                    }
                )
            f_st, f_5d = calc_streak(f_vals)
            i_st, i_5d = calc_streak(i_vals)
            p_st, p_5d = calc_streak(p_vals)
            return {
                "foreignStreak": f_st,
                "instStreak": i_st,
                "indivStreak": p_st,
                "foreign5d": int(f_5d),
                "inst5d": int(i_5d),
                "indiv5d": int(p_5d),
                "trendRows": hist,
            }
    except Exception:
        pass

    return {
        "foreignStreak": 0,
        "instStreak": 0,
        "indivStreak": 0,
        "foreign5d": 0,
        "inst5d": 0,
        "indiv5d": 0,
        "trendRows": [],
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_chart_1m(code: str) -> list[dict]:
    try:
        end = datetime.now()
        start = end - timedelta(days=48)
        url = (
            f"https://api.finance.naver.com/siseJson.naver?symbol={code}"
            f"&requestType=1&startTime={start.strftime('%Y%m%d')}&endTime={end.strftime('%Y%m%d')}&timeframe=day"
        )
        r = requests.get(url, headers=HEADERS, timeout=6)
        r.raise_for_status()
        cleaned = re.sub(r",\s*\]", "]", r.text.replace("'", '"'))
        arr = json.loads(cleaned)
        pts = []
        for row in arr[1:]:
            if isinstance(row, list) and len(row) >= 5 and float(row[4]) > 0:
                dt = re.sub(r"(\d{4})(\d{2})(\d{2})", r"\1.\2.\3", str(row[0]).strip())
                pts.append({"date": dt, "close": float(row[4])})
        return pts[-30:]
    except Exception:
        return []


def collect_dashboard_payload(scope: str) -> dict:
    indices = fetch_indices()
    stocks = fetch_stocks_list(scope)

    trend_map = {}
    with ThreadPoolExecutor(max_workers=40) as pool:
        futs = {pool.submit(fetch_trend, s["code"]): s["code"] for s in stocks}
        for fut in as_completed(futs):
            trend_map[futs[fut]] = fut.result()

    enriched = []
    candidate_codes = []
    for s in stocks:
        t = trend_map.get(s["code"], {})
        item = {**s, **t, "chartPrices": None, "change1m": None, "scanned": True}
        enriched.append(item)
        if (
            max(
                t.get("foreignStreak", 0),
                t.get("instStreak", 0),
                t.get("indivStreak", 0),
            )
            >= 3
            or s["rank"] <= 30
        ):
            candidate_codes.append(s["code"])

    chart_map = {}
    with ThreadPoolExecutor(max_workers=20) as pool:
        cfuts = {pool.submit(fetch_chart_1m, c): c for c in candidate_codes[:200]}
        for fut in as_completed(cfuts):
            chart_map[cfuts[fut]] = fut.result()

    for item in enriched:
        pts = chart_map.get(item["code"])
        if pts and len(pts) >= 2 and pts[0]["close"] > 0:
            item["chartPrices"] = pts
            item["change1m"] = ((pts[-1]["close"] - pts[0]["close"]) / pts[0]["close"]) * 100

    return {
        "updatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S KST"),
        "scope": scope,
        "indices": indices,
        "stocks": enriched,
    }


with st.sidebar:
    scope_choice = st.selectbox("스캔 범위", ["ALL", "500", "200"], index=0)
    if st.button("캐시 초기화 및 전체 재수집", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.spinner("코스피·코스닥 전체 종목 시세·수급·1개월 추이 데이터를 수집 중입니다..."):
    payload = collect_dashboard_payload(scope_choice)

payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>페이증권 | 투자자별 연속 순매수 상위</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
    body {
      font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
      background-color: #f4f6f8;
      color: #1e293b;
    }
    .tabular-nums { font-variant-numeric: tabular-nums; }
    .custom-scrollbar::-webkit-scrollbar { width: 6px; height: 6px; }
    .custom-scrollbar::-webkit-scrollbar-track { background: transparent; }
    .custom-scrollbar::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 9999px; }
    th.sortable { cursor: pointer; user-select: none; }
    th.sortable:hover { background-color: #f1f5f9; }
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <header class="bg-white border-b border-slate-200 sticky top-0 z-30">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
      <div class="flex items-center gap-2.5 shrink-0">
        <div class="w-7 h-7 rounded-md bg-[#03c75a] flex items-center justify-center text-white font-black text-base">N</div>
        <span class="font-bold text-lg tracking-tight text-slate-900">페이증권</span>
        <span class="text-xs font-semibold px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">전종목 수급</span>
      </div>

      <div class="hidden md:flex items-center gap-4 text-xs bg-slate-50 px-3.5 py-1.5 rounded-full border border-slate-200/80 tabular-nums">
        <div class="flex items-center gap-1.5">
          <span class="text-slate-500 font-medium">코스피</span>
          <span id="kospiPrice" class="font-bold text-slate-800">-</span>
          <span id="kospiChange" class="font-semibold"></span>
        </div>
        <span class="text-slate-300">|</span>
        <div class="flex items-center gap-1.5">
          <span class="text-slate-500 font-medium">코스닥</span>
          <span id="kosdaqPrice" class="font-bold text-slate-800">-</span>
          <span id="kosdaqChange" class="font-semibold"></span>
        </div>
      </div>

      <div class="flex items-center gap-2 flex-1 max-w-xs justify-end">
        <input id="searchInput" type="text" placeholder="종목명 또는 6자리 코드 입력"
          class="w-full px-3 py-1.5 text-xs bg-slate-100 border border-transparent focus:bg-white focus:border-[#03c75a] rounded-lg outline-none transition" />
      </div>
    </div>
  </header>

  <main class="max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex-1">
    <div class="bg-white rounded-2xl border border-slate-200/90 shadow-sm overflow-hidden">
      <div class="p-5 sm:p-6 border-b border-slate-100">
        <div class="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div class="flex items-center gap-2.5 flex-wrap">
              <h1 class="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">투자자별 연속 순매수 상위</h1>
              <span class="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">5일+ 연속 매집 포착</span>
            </div>
            <p id="metaTime" class="text-xs text-slate-500 mt-1"></p>
          </div>
          <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
            <span class="w-2 h-2 rounded-full bg-emerald-500"></span>
            <span id="statusSummary">수집 완료</span>
          </div>
        </div>

        <div class="flex items-center gap-2 mt-5 overflow-x-auto pb-1 custom-scrollbar" id="investorTabs">
          <button data-investor="ANY" class="inv-tab px-3.5 py-2 rounded-full text-xs font-bold bg-slate-900 text-white shrink-0">5일+ 연속 순매수 전체</button>
          <button data-investor="FOREIGN" class="inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0">외국인 5일+ 연속 순매수</button>
          <button data-investor="INST" class="inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0">기관 5일+ 연속 순매수</button>
          <button data-investor="BOTH" class="inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0">외국인·기관 쌍끌이 5일+</button>
          <button data-investor="INDIV" class="inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0">개인 5일+ 연속 순매수</button>
          <button data-investor="ALL_STOCKS" class="inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0">수집된 전체 종목 보기</button>
        </div>
      </div>

      <div class="px-5 py-3 bg-slate-50/70 border-b border-slate-200/80 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div class="flex flex-wrap items-center gap-2.5">
          <div class="inline-flex rounded-lg bg-slate-200/70 p-0.5" id="marketFilters">
            <button data-market="ALL" class="mkt-btn px-2.5 py-1 rounded-md font-bold bg-white text-slate-900">전체</button>
            <button data-market="KOSPI" class="mkt-btn px-2.5 py-1 rounded-md font-medium text-slate-600">코스피</button>
            <button data-market="KOSDAQ" class="mkt-btn px-2.5 py-1 rounded-md font-medium text-slate-600">코스닥</button>
          </div>
          <span class="text-slate-300 hidden sm:inline">|</span>
          <div class="flex items-center gap-1.5" id="streakFilters">
            <span class="text-slate-500 font-medium">연속일수:</span>
            <button data-streak="3" class="streak-btn px-2.5 py-1 rounded-md border border-slate-200 bg-white text-slate-600">3일 이상</button>
            <button data-streak="5" class="streak-btn px-2.5 py-1 rounded-md border border-emerald-300 bg-emerald-50 text-emerald-700 font-bold">5일 이상</button>
            <button data-streak="7" class="streak-btn px-2.5 py-1 rounded-md border border-slate-200 bg-white text-slate-600">7일 이상</button>
            <button data-streak="9" class="streak-btn px-2.5 py-1 rounded-md border border-slate-200 bg-white text-slate-600">9일 이상</button>
          </div>
        </div>
        <div class="tabular-nums text-slate-500">
          조건 부합 <strong id="resultCount" class="text-emerald-700">0</strong>종목
        </div>
      </div>

      <div class="overflow-x-auto custom-scrollbar">
        <table class="w-full text-left border-collapse min-w-[860px]">
          <thead>
            <tr class="border-b border-slate-200 bg-slate-50/50 text-[12px] font-semibold text-slate-500">
              <th data-sort="rank" class="sortable py-3 px-4 w-16 text-center">순위</th>
              <th data-sort="name" class="sortable py-3 px-4 min-w-[180px]">종목명</th>
              <th data-sort="change1m" class="sortable py-3 px-4 w-36 text-center">1개월 추이</th>
              <th data-sort="price" class="sortable py-3 px-4 w-28 text-right">현재가</th>
              <th data-sort="changePct" class="sortable py-3 px-4 w-28 text-right">전일대비</th>
              <th data-sort="foreign" class="sortable py-3 px-4 w-32 text-right">외국인</th>
              <th data-sort="inst" class="sortable py-3 px-4 w-32 text-right">기관</th>
              <th data-sort="indiv" class="sortable py-3 px-4 w-32 text-right">개인</th>
            </tr>
          </thead>
          <tbody id="stockTableBody" class="divide-y divide-slate-100 text-[13px] tabular-nums"></tbody>
        </table>
      </div>
    </div>
  </main>

  <div id="detailDrawer" class="fixed inset-0 z-50 hidden">
    <div id="drawerBackdrop" class="absolute inset-0 bg-slate-900/30"></div>
    <aside class="absolute right-0 top-0 bottom-0 w-full max-w-md bg-white shadow-2xl border-l border-slate-200 flex flex-col">
      <div class="px-5 py-4 border-b border-slate-100 flex items-center justify-between">
        <div>
          <span id="drawerCode" class="text-xs font-mono text-slate-400">005930</span>
          <h2 id="drawerName" class="text-lg font-bold text-slate-900">종목명</h2>
        </div>
        <button id="closeDrawerBtn" class="p-1.5 rounded-lg hover:bg-slate-100 text-slate-500 font-bold">✕</button>
      </div>
      <div class="p-5 overflow-y-auto flex-1 space-y-4 custom-scrollbar">
        <div id="drawerPrice" class="text-2xl font-extrabold text-slate-900 tabular-nums">-</div>
        <div id="drawerChartContainer" class="bg-slate-50 rounded-xl p-3 border border-slate-200/70 text-xs text-slate-400">-</div>
        <div class="border border-slate-200 rounded-xl overflow-hidden">
          <table class="w-full text-xs text-right tabular-nums">
            <thead class="bg-slate-50 text-slate-500 border-b border-slate-200">
              <tr>
                <th class="py-2 px-2 text-left">날짜</th>
                <th class="py-2 px-2">종가</th>
                <th class="py-2 px-2">외국인</th>
                <th class="py-2 px-2">기관</th>
                <th class="py-2 px-2">개인</th>
              </tr>
            </thead>
            <tbody id="drawerTrendBody" class="divide-y divide-slate-100"></tbody>
          </table>
        </div>
      </div>
    </aside>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const state = {
      investorFilter: "ANY",
      marketFilter: "ALL",
      minStreak: 5,
      searchQuery: "",
      sortKey: "rank",
      sortDir: "asc",
      stocks: PAYLOAD.stocks || [],
      stockMap: new Map()
    };

    function formatShares(num) {
      const n = Number(num || 0);
      const abs = Math.abs(n);
      const sign = n > 0 ? "+" : n < 0 ? "-" : "";
      if (abs >= 10000) return `${sign}${(abs / 10000).toFixed(1)}만`;
      return `${sign}${Math.round(abs).toLocaleString()}주`;
    }

    function renderSparklineSvg(pts) {
      if (!Array.isArray(pts) || pts.length < 2) {
        return `<div class="text-[11px] text-slate-300">-</div>`;
      }
      const prices = pts.map((p) => Number(p.close || 0));
      const w = 104, h = 30;
      const min = Math.min(...prices), max = Math.max(...prices);
      const range = max - min || 1;
      const pct = ((prices[prices.length - 1] - prices[0]) / (prices[0] || 1)) * 100;
      const isUp = pct >= 0;
      const color = isUp ? "#ef4444" : "#3b82f6";
      const fill = isUp ? "rgba(239,68,68,0.10)" : "rgba(59,130,246,0.10)";
      const coords = prices.map((p, i) => {
        const x = (i / (prices.length - 1)) * w;
        const y = h - 3 - ((p - min) / range) * (h - 6);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      });
      return `
        <div class="flex flex-col items-center">
          <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" class="overflow-visible">
            <polygon points="0,${h} ${coords.join(" ")} ${w},${h}" fill="${fill}"></polygon>
            <polyline fill="none" stroke="${color}" stroke-width="1.6" points="${coords.join(" ")}"></polyline>
          </svg>
          <span class="text-[10px] font-bold ${isUp ? "text-rose-500" : "text-blue-500"}">
            1M ${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%
          </span>
        </div>
      `;
    }

    function matchesStreak(s) {
      const m = state.minStreak;
      const f = s.foreignStreak >= m;
      const i = s.instStreak >= m;
      const p = s.indivStreak >= m;
      if (state.investorFilter === "ALL_STOCKS") return true;
      if (state.investorFilter === "ANY") return f || i || p;
      if (state.investorFilter === "FOREIGN") return f;
      if (state.investorFilter === "INST") return i;
      if (state.investorFilter === "BOTH") return f && i;
      if (state.investorFilter === "INDIV") return p;
      return true;
    }

    function renderTable() {
      const q = state.searchQuery.trim().toLowerCase();
      const rows = state.stocks.filter((s) => {
        if (state.marketFilter !== "ALL" && s.marketCode !== state.marketFilter) return false;
        if (q && !s.name.toLowerCase().includes(q) && !s.code.includes(q)) return false;
        return matchesStreak(s);
      });

      const dir = state.sortDir === "asc" ? 1 : -1;
      rows.sort((a, b) => {
        if (state.sortKey === "name") return a.name.localeCompare(b.name, "ko") * dir;
        if (state.sortKey === "change1m") return ((a.change1m ?? -9999) - (b.change1m ?? -9999)) * dir;
        if (state.sortKey === "price") return (a.price - b.price) * dir;
        if (state.sortKey === "changePct") return (a.changePct - b.changePct) * dir;
        if (state.sortKey === "foreign") return ((a.foreignStreak * 1e12 + a.foreign5d) - (b.foreignStreak * 1e12 + b.foreign5d)) * dir;
        if (state.sortKey === "inst") return ((a.instStreak * 1e12 + a.inst5d) - (b.instStreak * 1e12 + b.inst5d)) * dir;
        if (state.sortKey === "indiv") return ((a.indivStreak * 1e12 + a.indiv5d) - (b.indivStreak * 1e12 + b.indiv5d)) * dir;
        return (a.rank - b.rank) * dir;
      });

      document.getElementById("resultCount").textContent = rows.length.toLocaleString();
      const tbody = document.getElementById("stockTableBody");
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="py-12 text-center text-slate-400">조건에 해당하는 종목이 없습니다.</td></tr>`;
        return;
      }

      tbody.innerHTML = rows.slice(0, 200).map((s) => {
        const up = s.diff > 0, down = s.diff < 0;
        const pColor = up ? "text-rose-600" : down ? "text-blue-600" : "text-slate-800";
        return `
          <tr data-code="${s.code}" class="stock-row hover:bg-slate-50 cursor-pointer">
            <td class="py-3 px-4 text-center font-bold text-slate-600">${s.rank}</td>
            <td class="py-3 px-4 font-bold text-slate-900">${s.name} <span class="text-[11px] font-normal text-slate-400">${s.code}</span></td>
            <td class="py-3 px-4 text-center">${renderSparklineSvg(s.chartPrices)}</td>
            <td class="py-3 px-4 text-right font-bold ${pColor}">${Number(s.price).toLocaleString()}</td>
            <td class="py-3 px-4 text-right font-semibold ${pColor}">${Number(s.changePct) > 0 ? "+" : ""}${Number(s.changePct).toFixed(2)}%</td>
            <td class="py-3 px-4 text-right">${formatShares(s.foreign5d)}<div class="text-[11px] text-emerald-600">${s.foreignStreak ? s.foreignStreak + "일" : "-"}</div></td>
            <td class="py-3 px-4 text-right">${formatShares(s.inst5d)}<div class="text-[11px] text-emerald-600">${s.instStreak ? s.instStreak + "일" : "-"}</div></td>
            <td class="py-3 px-4 text-right">${formatShares(s.indiv5d)}<div class="text-[11px] text-emerald-600">${s.indivStreak ? s.indivStreak + "일" : "-"}</div></td>
          </tr>
        `;
      }).join("");
    }

    function openDrawer(code) {
      const s = state.stockMap.get(code);
      if (!s) return;
      document.getElementById("detailDrawer").classList.remove("hidden");
      document.getElementById("drawerCode").textContent = s.code;
      document.getElementById("drawerName").textContent = s.name;
      document.getElementById("drawerPrice").textContent = `${Number(s.price).toLocaleString()}원`;
      document.getElementById("drawerChartContainer").innerHTML = renderSparklineSvg(s.chartPrices);
      const rows = (s.trendRows || []).slice(0, 10);
      document.getElementById("drawerTrendBody").innerHTML = rows.length
        ? rows.map((r) => `<tr><td class="py-1.5 px-2 text-left">${r.date}</td><td class="py-1.5 px-2">${Number(r.close).toLocaleString()}</td><td class="py-1.5 px-2">${r.foreign}</td><td class="py-1.5 px-2">${r.inst}</td><td class="py-1.5 px-2">${r.indiv}</td></tr>`).join("")
        : `<tr><td colspan="5" class="py-4 text-center text-slate-400">일별 매매동향 없음</td></tr>`;
    }

    document.addEventListener("DOMContentLoaded", () => {
      state.stocks.forEach((s) => state.stockMap.set(s.code, s));
      document.getElementById("metaTime").textContent = `범위: ${PAYLOAD.scope} · 기준: ${PAYLOAD.updatedAt} · 총 ${state.stocks.length.toLocaleString()}종목`;
      document.getElementById("statusSummary").textContent = `${state.stocks.length.toLocaleString()}종목 수집됨`;

      const ksp = PAYLOAD.indices?.KOSPI || {};
      const ksq = PAYLOAD.indices?.KOSDAQ || {};
      document.getElementById("kospiPrice").textContent = ksp.price || "-";
      document.getElementById("kospiChange").textContent = `${Number(ksp.changePct || 0) >= 0 ? "+" : ""}${Number(ksp.changePct || 0).toFixed(2)}%`;
      document.getElementById("kosdaqPrice").textContent = ksq.price || "-";
      document.getElementById("kosdaqChange").textContent = `${Number(ksq.changePct || 0) >= 0 ? "+" : ""}${Number(ksq.changePct || 0).toFixed(2)}%`;

      document.querySelectorAll(".inv-tab").forEach((b) => b.addEventListener("click", () => {
        state.investorFilter = b.dataset.investor;
        document.querySelectorAll(".inv-tab").forEach((x) => x.className = "inv-tab px-3.5 py-2 rounded-full text-xs font-semibold bg-slate-100 text-slate-600 shrink-0");
        b.className = "inv-tab px-3.5 py-2 rounded-full text-xs font-bold bg-slate-900 text-white shrink-0";
        renderTable();
      }));

      document.querySelectorAll(".mkt-btn").forEach((b) => b.addEventListener("click", () => {
        state.marketFilter = b.dataset.market;
        document.querySelectorAll(".mkt-btn").forEach((x) => x.className = "mkt-btn px-2.5 py-1 rounded-md font-medium text-slate-600");
        b.className = "mkt-btn px-2.5 py-1 rounded-md font-bold bg-white text-slate-900";
        renderTable();
      }));

      document.querySelectorAll(".streak-btn").forEach((b) => b.addEventListener("click", () => {
        state.minStreak = Number(b.dataset.streak);
        document.querySelectorAll(".streak-btn").forEach((x) => x.className = "streak-btn px-2.5 py-1 rounded-md border border-slate-200 bg-white text-slate-600");
        b.className = "streak-btn px-2.5 py-1 rounded-md border border-emerald-300 bg-emerald-50 text-emerald-700 font-bold";
        renderTable();
      }));

      document.querySelectorAll("th.sortable").forEach((th) => th.addEventListener("click", () => {
        const k = th.dataset.sort;
        state.sortDir = state.sortKey === k ? (state.sortDir === "asc" ? "desc" : "asc") : "desc";
        state.sortKey = k;
        renderTable();
      }));

      document.getElementById("searchInput").addEventListener("input", (e) => {
        state.searchQuery = e.target.value;
        renderTable();
      });

      document.getElementById("stockTableBody").addEventListener("click", (e) => {
        const tr = e.target.closest("tr.stock-row");
        if (tr?.dataset.code) openDrawer(tr.dataset.code);
      });

      document.getElementById("closeDrawerBtn").addEventListener("click", () => document.getElementById("detailDrawer").classList.add("hidden"));
      document.getElementById("drawerBackdrop").addEventListener("click", () => document.getElementById("detailDrawer").classList.add("hidden"));

      renderTable();
    });
  </script>
</body>
</html>
""".replace("__PAYLOAD_JSON__", payload_json)

components.html(HTML_TEMPLATE, height=960, scrolling=True)
