import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="gjhVV/stockList | 투자자별 연속 순매수 스크리너",
    page_icon="📈",
    layout="wide",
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
        return float(val) if pd.notna(val) else 0.0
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


# ---------------------------------------------------------
# 1. 네이버 증권 전종목 시세 목록 수집 (ETF/ETN 제외 보통주)
# ---------------------------------------------------------
@st.cache_data(ttl=1200, show_spinner=False)
def fetch_market_stocks(scope: str = "ALL") -> list[dict]:
    max_per_market = 100 if scope == "200" else 250 if scope == "500" else 3000
    page_size = 100
    markets = ["KOSPI", "KOSDAQ"]
    all_items = []
    remaining_tasks = []

    for mkt in markets:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{mkt}?page=1&pageSize={page_size}"
        res = requests.get(url, headers=HEADERS, timeout=8)
        res.raise_for_status()
        data = res.json()
        total_count = min(int(data.get("totalCount", 0)), max_per_market)
        all_items.extend(_parse_market_items(data.get("stocks", []), mkt))

        total_pages = (total_count + page_size - 1) // page_size
        for p in range(2, total_pages + 1):
            remaining_tasks.append((mkt, p))

    def _fetch_page(task):
        mkt, page = task
        u = f"https://m.stock.naver.com/api/stocks/marketValue/{mkt}?page={page}&pageSize={page_size}"
        r = requests.get(u, headers=HEADERS, timeout=8)
        r.raise_for_status()
        return _parse_market_items(r.json().get("stocks", []), mkt)

    if remaining_tasks:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(_fetch_page, t) for t in remaining_tasks]
            for fut in as_completed(futures):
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
                "diff": int(diff),
                "changePct": ratio,
                "marketValue": parse_num(s.get("marketValue")),
            }
        )
    return items


# ---------------------------------------------------------
# 2. 종목별 일별 투자자 매매동향 조회
# ---------------------------------------------------------
@st.cache_data(ttl=1200, show_spinner=False)
def fetch_single_stock_trend(code: str) -> dict:
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=12&page=1"
        res = requests.get(url, headers=HEADERS, timeout=6)
        res.raise_for_status()
        raw = res.json()
        rows = raw if isinstance(raw, list) else (raw.get("trends") or raw.get("items") or [])
        if rows:
            f_vals, i_vals, p_vals, history = [], [], [], []
            for r in rows:
                f_v = parse_num(r.get("foreignerPureBuyQuant"))
                i_v = parse_num(r.get("organPureBuyQuant"))
                raw_p = r.get("individualPureBuyQuant")
                p_v = parse_num(raw_p) if raw_p is not None else -(f_v + i_v)
                f_vals.append(f_v)
                i_vals.append(i_v)
                p_vals.append(p_v)
                history.append(
                    {
                        "날짜": str(r.get("bizdate") or r.get("localTradedAt") or ""),
                        "종가": int(parse_num(r.get("closePrice"))),
                        "외국인": int(f_v),
                        "기관": int(i_v),
                        "개인": int(p_v),
                    }
                )
            f_st, f_5d = calc_streak(f_vals)
            i_st, i_5d = calc_streak(i_vals)
            p_st, p_5d = calc_streak(p_vals)
            return {
                "code": code,
                "foreignStreak": f_st,
                "instStreak": i_st,
                "indivStreak": p_st,
                "foreign5d": int(f_5d),
                "inst5d": int(i_5d),
                "indiv5d": int(p_5d),
                "history": history,
            }
    except Exception:
        pass

    return {
        "code": code,
        "foreignStreak": 0,
        "instStreak": 0,
        "indivStreak": 0,
        "foreign5d": 0,
        "inst5d": 0,
        "indiv5d": 0,
        "history": [],
    }


def scan_all_trends(stocks: list[dict], progress_bar, status_text) -> pd.DataFrame:
    total = len(stocks)
    trend_map = {}
    completed = 0

    with ThreadPoolExecutor(max_workers=32) as pool:
        future_map = {pool.submit(fetch_single_stock_trend, s["code"]): s["code"] for s in stocks}
        for fut in as_completed(future_map):
            code = future_map[fut]
            trend_map[code] = fut.result()
            completed += 1
            if completed % 25 == 0 or completed == total:
                progress_bar.progress(completed / max(total, 1))
                status_text.caption(f"수급 분석 진행: {completed:,} / {total:,}종목 ({completed * 100 // max(total, 1)}%)")

    merged = []
    for s in stocks:
        t = trend_map.get(s["code"], {})
        merged.append({**s, **t, "scanned": True})
    return pd.DataFrame(merged)


# ---------------------------------------------------------
# 3. 1개월 종가 추이 차트 & 온디맨드 현재가 조회
# ---------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_1m_chart_series(code: str) -> list[float]:
    try:
        end = datetime.now()
        start = end - timedelta(days=48)
        url = (
            f"https://api.finance.naver.com/siseJson.naver?symbol={code}"
            f"&requestType=1&startTime={start.strftime('%Y%m%d')}&endTime={end.strftime('%Y%m%d')}&timeframe=day"
        )
        res = requests.get(url, headers=HEADERS, timeout=6)
        res.raise_for_status()
        cleaned = re.sub(r",\s*\]", "]", res.text.replace("'", '"'))
        arr = json.loads(cleaned)
        closes = [
            float(row[4])
            for row in arr[1:]
            if isinstance(row, list) and len(row) >= 5 and float(row[4]) > 0
        ]
        return closes[-30:]
    except Exception:
        return []


def hydrate_charts_parallel(codes: list[str]) -> dict[str, list[float]]:
    out = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch_1m_chart_series, c): c for c in codes}
        for fut, c in futures.items():
            out[c] = fut.result()
    return out


def fetch_naver_current_price(code: str) -> dict:
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res = requests.get(url, headers=HEADERS, timeout=5)
        res.raise_for_status()
        data = res.json()
        raw_p = str(data.get("closePrice", "0")).replace(",", "")
        raw_r = str(data.get("fluctuationsRatio", "0")).replace(",", "")
        dir_code = (data.get("compareToPreviousPrice") or {}).get("code", "")
        price = int(float(raw_p)) if raw_p else None
        ratio = float(raw_r) if raw_r else 0.0
        if dir_code in ("4", "5") and ratio > 0:
            ratio = -ratio
        return {"live_price": price, "live_pct": ratio}
    except Exception:
        return {"live_price": None, "live_pct": None}


def export_to_github_pages_json(df: pd.DataFrame, out_path: str = "data/latest_flow.json") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    export_cols = [
        "rank", "code", "name", "market", "marketCode", "price", "diff",
        "changePct", "marketValue", "foreignStreak", "instStreak", "indivStreak",
        "foreign5d", "inst5d", "indiv5d", "scanned"
    ]
    records = df[export_cols].to_dict(orient="records")
    payload = {
        "updatedAt": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S KST"),
        "count": len(records),
        "stocks": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


# ---------------------------------------------------------
# 4. 메인 화면 UI
# ---------------------------------------------------------
st.title("📈 투자자별 연속 순매수 상위 스크리너")
st.caption("gjhVV/stockList 전용 Streamlit 대시보드 · 1개월 종가 추이 미니 차트 · 온디맨드 현재가 조회")

with st.sidebar:
    st.header("스캔 및 연동 설정")
    scope_label = st.selectbox(
        "스캔 범위",
        ["전종목 전체 (코스피·코스닥)", "시총 상위 500종목", "시총 상위 200종목"],
        index=0,
    )
    scope_code = "ALL" if scope_label.startswith("전종목") else ("500" if "500" in scope_label else "200")
    max_chart_rows = st.slider("표시 및 1개월 차트 로딩 최대 행", 20, 200, 60, 20)

    if st.button("🔄 캐시 비우고 새로 스캔", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("scanned_df", None)
        st.rerun()

if "scanned_df" not in st.session_state or st.session_state.get("scanned_scope") != scope_code:
    p_bar = st.progress(0)
    s_txt = st.empty()
    s_txt.caption("네이버 증권 시세 목록 수신 중...")
    base_stocks = fetch_market_stocks(scope_code)
    df_all = scan_all_trends(base_stocks, p_bar, s_txt)
    p_bar.empty()
    s_txt.empty()
    st.session_state["scanned_df"] = df_all
    st.session_state["scanned_scope"] = scope_code

df = st.session_state["scanned_df"]

with st.sidebar:
    st.divider()
    if st.button("💾 GitHub Pages용 JSON 저장 (data/latest_flow.json)", use_container_width=True):
        saved = export_to_github_pages_json(df)
        st.success(f"저장 완료: `{saved}` ({len(df):,}종목)")

# 필터 컨트롤
c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.2, 1.5])
with c1:
    investor_opt = st.selectbox(
        "순매수 조건",
        [
            "연속 순매수 전체 (외국인·기관·개인)",
            "외국인 연속 순매수",
            "기관 연속 순매수",
            "외국인·기관 쌍끌이 연속 순매수",
            "개인 연속 순매수",
            "스캔된 전체 종목 보기",
        ],
    )
with c2:
    market_opt = st.selectbox("시장", ["전체", "코스피", "코스닥"])
with c3:
    min_streak = st.selectbox("연속일수", [3, 5, 7, 9], index=1, format_func=lambda x: f"{x}일 이상")
with c4:
    keyword = st.text_input("종목명 / 코드 검색", placeholder="예: 삼성전자, 005930")

filtered = df.copy()
if market_opt != "전체":
    filtered = filtered[filtered["market"] == market_opt]

if keyword.strip():
    kw = keyword.strip().lower()
    filtered = filtered[
        filtered["name"].str.lower().str.contains(kw, na=False)
        | filtered["code"].str.contains(kw, na=False)
    ]

if investor_opt.startswith("연속 순매수 전체"):
    filtered = filtered[
        (filtered["foreignStreak"] >= min_streak)
        | (filtered["instStreak"] >= min_streak)
        | (filtered["indivStreak"] >= min_streak)
    ]
elif investor_opt == "외국인 연속 순매수":
    filtered = filtered[filtered["foreignStreak"] >= min_streak]
elif investor_opt == "기관 연속 순매수":
    filtered = filtered[filtered["instStreak"] >= min_streak]
elif investor_opt == "외국인·기관 쌍끌이 연속 순매수":
    filtered = filtered[(filtered["foreignStreak"] >= min_streak) & (filtered["instStreak"] >= min_streak)]
elif investor_opt == "개인 연속 순매수":
    filtered = filtered[filtered["indivStreak"] >= min_streak]

filtered = filtered.sort_values(
    by=["foreignStreak", "instStreak", "foreign5d", "inst5d"],
    ascending=[False, False, False, False],
).reset_index(drop=True)

m1, m2, m3, m4 = st.columns([1, 1, 1, 1.5])
m1.metric("스캔 완료 종목", f"{len(df):,}개")
m2.metric("조건 부합 종목", f"{len(filtered):,}개")
m3.metric("기준 연속일수", f"{min_streak}일 이상")

if "live_prices" not in st.session_state:
    st.session_state.live_prices = {}

with m4:
    st.write("")
    refresh_prices = st.button("🔄 표시 종목 현재가 수동 조회", use_container_width=True)

view_df = filtered.head(max_chart_rows).copy()

if view_df.empty:
    st.info("현재 필터 조건에 해당하는 종목이 없습니다. 연속일수(3일 이상)나 조건을 변경해 보세요.")
    st.stop()

codes = view_df["code"].tolist()

if refresh_prices:
    with st.spinner("네이버 증권 현재가 조회 중..."):
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(fetch_naver_current_price, c): c for c in codes}
            for f, c in futs.items():
                st.session_state.live_prices[c] = f.result()

with st.spinner("1개월 종가 추이 미니 차트 불러오는 중..."):
    charts = hydrate_charts_parallel(codes)

rows_out = []
for idx, r in view_df.iterrows():
    c = r["code"]
    pts = charts.get(c, [])
    pct_1m = ((pts[-1] - pts[0]) / pts[0] * 100) if len(pts) >= 2 and pts[0] > 0 else None
    lp = st.session_state.live_prices.get(c, {})

    rows_out.append(
        {
            "순위": int(r["rank"]),
            "시장": r["market"],
            "코드": c,
            "종목명": r["name"],
            "1개월 추이": pts,
            "1M 수익률(%)": round(pct_1m, 2) if pct_1m is not None else None,
            "기준 종가": int(r["price"]),
            "현재가": lp.get("live_price"),
            "전일대비(%)": round(float(r["changePct"]), 2),
            "외국인 연속(일)": int(r["foreignStreak"]),
            "기관 연속(일)": int(r["instStreak"]),
            "개인 연속(일)": int(r["indivStreak"]),
            "외국인 5일누적": int(r["foreign5d"]),
            "기관 5일누적": int(r["inst5d"]),
            "개인 5일누적": int(r["indiv5d"]),
        }
    )

table_df = pd.DataFrame(rows_out)

st.dataframe(
    table_df,
    use_container_width=True,
    hide_index=True,
    height=640,
    column_config={
        "순위": st.column_config.NumberColumn("순위", width="small"),
        "시장": st.column_config.TextColumn("시장", width="small"),
        "코드": st.column_config.TextColumn("코드", width="small"),
        "종목명": st.column_config.TextColumn("종목명", width="medium"),
        "1개월 추이": st.column_config.LineChartColumn(
            "1개월 추이 (30거래일)",
            width="medium",
            help="최근 약 30거래일 일별 종가 추이",
        ),
        "1M 수익률(%)": st.column_config.NumberColumn("1M 수익률", format="%.2f%%"),
        "기준 종가": st.column_config.NumberColumn("기준 종가", format="%d원"),
        "현재가": st.column_config.NumberColumn("현재가(조회)", format="%d원"),
        "전일대비(%)": st.column_config.NumberColumn("전일대비", format="%.2f%%"),
        "외국인 연속(일)": st.column_config.NumberColumn("외국인 연속", format="%d일"),
        "기관 연속(일)": st.column_config.NumberColumn("기관 연속", format="%d일"),
        "개인 연속(일)": st.column_config.NumberColumn("개인 연속", format="%d일"),
        "외
