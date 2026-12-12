import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="국내증시 투자자별 연속 순매수 스크리너",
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


# ---------------------------------------------------------
# 1. 수집 데이터 탐색 및 로드
# ---------------------------------------------------------
def find_latest_data_files() -> list[str]:
    patterns = [
        "data/**/*.parquet",
        "data/**/*.csv",
        "data/**/*.json",
        "*.parquet",
        "*.csv",
        "*.json",
    ]
    found = []
    for pat in patterns:
        for path in glob.glob(pat, recursive=True):
            low = path.lower()
            if any(
                skip in low
                for skip in [
                    "package",
                    "tsconfig",
                    "settings",
                    "manifest",
                    "schema",
                    "latest_flow",
                ]
            ):
                continue
            found.append(path)
    found.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return found


@st.cache_data(ttl=600)
def load_flow_dataset(file_path: str) -> pd.DataFrame:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".parquet":
        df = pd.read_parquet(file_path)
    elif ext == ".csv":
        try:
            df = pd.read_csv(
                file_path, dtype={"code": str, "itemCode": str, "종목코드": str}
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                file_path,
                encoding="cp949",
                dtype={"code": str, "itemCode": str, "종목코드": str},
            )
    elif ext == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            for k in ["data", "items", "stocks", "records"]:
                if k in raw and isinstance(raw[k], list):
                    raw = raw[k]
                    break
        df = pd.DataFrame(raw)
    else:
        return pd.DataFrame()

    if df.empty:
        return df

    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ["code", "itemcode", "symbol", "ticker", "종목코드"]:
            col_map[c] = "code"
        elif cl in ["name", "stockname", "종목명"]:
            col_map[c] = "name"
        elif cl in ["market", "시장", "시장구분"]:
            col_map[c] = "market"
        elif cl in ["date", "bizdate", "dt", "날짜", "일자"]:
            col_map[c] = "date"
        elif cl in ["close", "closeprice", "price", "종가", "현재가"]:
            col_map[c] = "close"
        elif cl in ["diff", "전일비", "전일대비"]:
            col_map[c] = "diff"
        elif cl in ["change_pct", "changepct", "fluctuationsratio", "등락률"]:
            col_map[c] = "change_pct"
        elif cl in ["market_value", "marketvalue", "시가총액"]:
            col_map[c] = "market_value"
        elif cl in ["foreign", "foreigner", "foreign_net", "외국인", "외국인순매수"]:
            col_map[c] = "foreign"
        elif cl in ["inst", "organ", "institution", "inst_net", "기관", "기관순매수"]:
            col_map[c] = "inst"
        elif cl in ["indiv", "individual", "retail", "indiv_net", "개인", "개인순매수"]:
            col_map[c] = "indiv"
        elif cl in ["foreign_streak", "외국인연속", "외국인연속일수"]:
            col_map[c] = "foreign_streak"
        elif cl in ["inst_streak", "기관연속", "기관연속일수"]:
            col_map[c] = "inst_streak"
        elif cl in ["indiv_streak", "개인연속", "개인연속일수"]:
            col_map[c] = "indiv_streak"

    df = df.rename(columns=col_map)
    if "code" in df.columns:
        df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
    return df


def calc_streak(series: pd.Series) -> int:
    streak = 0
    for val in series:
        if pd.notna(val) and float(val) > 0:
            streak += 1
        else:
            break
    return streak


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "code" not in df.columns:
        return pd.DataFrame()

    if "foreign_streak" in df.columns and "inst_streak" in df.columns:
        out = df.copy()
        for col in [
            "close",
            "diff",
            "change_pct",
            "market_value",
            "foreign",
            "inst",
            "indiv",
            "foreign_streak",
            "inst_streak",
            "indiv_streak",
        ]:
            if col not in out.columns:
                out[col] = 0
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)
        if "market" not in out.columns:
            out["market"] = "전체"
        if "name" not in out.columns:
            out["name"] = out["code"]
        if "foreign_5d" not in out.columns:
            out["foreign_5d"] = out["foreign"]
        if "inst_5d" not in out.columns:
            out["inst_5d"] = out["inst"]
        if "indiv_5d" not in out.columns:
            out["indiv_5d"] = out["indiv"]
        return out

    if "date" in df.columns:
        df = df.sort_values(["code", "date"], ascending=[True, False])

    for col in ["close", "diff", "change_pct", "market_value", "foreign", "inst", "indiv"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if (df["indiv"] == 0).all() and not (df["foreign"] == 0).all():
        df["indiv"] = -(df["foreign"] + df["inst"])

    records = []
    for code, grp in df.groupby("code", sort=False):
        first = grp.iloc[0]
        recent5 = grp.head(5)
        records.append(
            {
                "code": code,
                "name": str(first.get("name", code)),
                "market": str(first.get("market", "기타")),
                "close": int(first.get("close", 0)),
                "diff": float(first.get("diff", 0)),
                "change_pct": float(first.get("change_pct", 0)),
                "market_value": float(first.get("market_value", 0)),
                "foreign_streak": calc_streak(grp["foreign"]),
                "inst_streak": calc_streak(grp["inst"]),
                "indiv_streak": calc_streak(grp["indiv"]),
                "foreign_5d": float(recent5["foreign"].sum()),
                "inst_5d": float(recent5["inst"].sum()),
                "indiv_5d": float(recent5["indiv"].sum()),
            }
        )

    return pd.DataFrame(records)


def export_flow_for_stocklist(
    df: pd.DataFrame, output_path: str = "../stockList/data/latest_flow.json"
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    records = []
    for idx, row in df.reset_index(drop=True).iterrows():
        market_raw = str(row.get("market", "KOSPI")).upper()
        is_kosdaq = "KQ" in market_raw or "코스닥" in market_raw or "KOSDAQ" in market_raw
        records.append(
            {
                "rank": idx + 1,
                "code": str(row.get("code", "")).strip().zfill(6),
                "name": str(row.get("name", "")).strip(),
                "market": "코스닥" if is_kosdaq else "코스피",
                "marketCode": "KOSDAQ" if is_kosdaq else "KOSPI",
                "price": float(row.get("close", 0) or 0),
                "diff": float(row.get("diff", 0) or 0),
                "changePct": float(row.get("change_pct", 0) or 0),
                "marketValue": float(row.get("market_value", 0) or 0),
                "foreignStreak": int(row.get("foreign_streak", 0) or 0),
                "instStreak": int(row.get("inst_streak", 0) or 0),
                "indivStreak": int(row.get("indiv_streak", 0) or 0),
                "foreign5d": float(row.get("foreign_5d", 0) or 0),
                "inst5d": float(row.get("inst_5d", 0) or 0),
                "indiv5d": float(row.get("indiv_5d", 0) or 0),
                "scanned": True,
            }
        )

    payload = {
        "updatedAt": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S KST"),
        "count": len(records),
        "stocks": records,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_path


# ---------------------------------------------------------
# 2. 네이버 증권 1개월 종가 추이 & 온디맨드 현재가 조회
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


def fetch_naver_live_price(code: str) -> dict:
    try:
        url = f"https://m.stock.naver.com/api/stock/{code}/basic"
        res = requests.get(url, headers=HEADERS, timeout=5)
        res.raise_for_status()
        data = res.json()
        raw_price = str(data.get("closePrice", "0")).replace(",", "")
        raw_ratio = str(data.get("fluctuationsRatio", "0")).replace(",", "")
        dir_code = (data.get("compareToPreviousPrice") or {}).get("code", "")
        price = int(float(raw_price)) if raw_price else None
        ratio = float(raw_ratio) if raw_ratio else 0.0
        if dir_code in ("4", "5") and ratio > 0:
            ratio = -ratio
        return {"code": code, "live_price": price, "live_pct": ratio}
    except Exception:
        return {"code": code, "live_price": None, "live_pct": None}


def hydrate_charts_parallel(codes: list[str]) -> dict[str, list[float]]:
    results = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch_1m_chart_series, c): c for c in codes}
        for fut, c in futures.items():
            results[c] = fut.result()
    return results


def hydrate_prices_parallel(codes: list[str]) -> dict[str, dict]:
    results = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(fetch_naver_live_price, c): c for c in codes}
        for fut, c in futures.items():
            results[c] = fut.result()
    return results


# ---------------------------------------------------------
# 3. UI 레이아웃 및 필터링
# ---------------------------------------------------------
st.title("📈 투자자별 연속 순매수 상위 스크리너")
st.caption(
    "전종목 수급 정밀 필터링 · 1개월 종가 추이 미니 차트 · 온디맨드 현재가 조회 · gjhVV/stockList 연동"
)

data_files = find_latest_data_files()
if not data_files:
    st.warning(
        "수집된 데이터 파일(CSV / Parquet / JSON)을 찾지 못했습니다. `collector.py`를 먼저 실행하거나 `data/` 폴더 경로를 확인해 주세요."
    )
    st.stop()

with st.sidebar:
    st.header("데이터 및 연동 설정")
    selected_file = st.selectbox("데이터 파일 선택", data_files, index=0)
    max_display = st.slider(
        "표시 및 차트 로딩 최대 종목 수", min_value=20, max_value=200, value=60, step=20
    )
    export_target = st.text_input(
        "stockList JSON 출력 경로", value="../stockList/data/latest_flow.json"
    )
    if st.button("📤 stockList용 JSON 내보내기", use_container_width=True):
        raw_for_export = load_flow_dataset(selected_file)
        sum_for_export = build_summary_table(raw_for_export)
        saved_path = export_flow_for_stocklist(sum_for_export, export_target)
        st.success(f"저장 완료: {saved_path} ({len(sum_for_export):,}종목)")

raw_df = load_flow_dataset(selected_file)
summary_df = build_summary_table(raw_df)

if summary_df.empty:
    st.error("데이터에서 종목 코드(`code`) 컬럼을 인식하지 못했습니다.")
    st.stop()

col1, col2, col3, col4 = st.columns([2.2, 1.3, 1.3, 1.5])
with col1:
    investor_mode = st.selectbox(
        "투자자 순매수 조건",
        [
            "연속 순매수 전체 (외국인·기관·개인 중 하나 이상)",
            "외국인 연속 순매수",
            "기관 연속 순매수",
            "외국인·기관 쌍끌이 연속 순매수",
            "개인 연속 순매수",
            "전종목 전체 보기",
        ],
    )
with col2:
    market_filter = st.selectbox("시장 구분", ["전체", "KOSPI", "KOSDAQ"])
with col3:
    min_streak = st.selectbox(
        "최소 연속일수", [3, 5, 7, 9], index=1, format_func=lambda x: f"{x}일 이상"
    )
with col4:
    search_q = st.text_input("종목명 / 코드 검색", placeholder="예: 삼성전자, 005930")

filtered = summary_df.copy()

if market_filter != "전체":
    filtered = filtered[
        filtered["market"].str.upper().str.contains(market_filter, na=False)
    ]

if search_q.strip():
    q = search_q.strip().lower()
    filtered = filtered[
        filtered["name"].str.lower().str.contains(q, na=False)
        | filtered["code"].str.contains(q, na=False)
    ]

if investor_mode.startswith("연속 순매수 전체"):
    filtered = filtered[
        (filtered["foreign_streak"] >= min_streak)
        | (filtered["inst_streak"] >= min_streak)
        | (filtered["indiv_streak"] >= min_streak)
    ]
elif investor_mode == "외국인 연속 순매수":
    filtered = filtered[filtered["foreign_streak"] >= min_streak]
elif investor_mode == "기관 연속 순매수":
    filtered = filtered[filtered["inst_streak"] >= min_streak]
elif investor_mode == "외국인·기관 쌍끌이 연속 순매수":
    filtered = filtered[
        (filtered["foreign_streak"] >= min_streak)
        & (filtered["inst_streak"] >= min_streak)
    ]
elif investor_mode == "개인 연속 순매수":
    filtered = filtered[filtered["indiv_streak"] >= min_streak]

filtered = filtered.sort_values(
    by=["foreign_streak", "inst_streak", "foreign_5d", "inst_5d"],
    ascending=[False, False, False, False],
).reset_index(drop=True)

m1, m2, m3, m4 = st.columns([1, 1, 1, 1.4])
m1.metric("전체 종목 수", f"{len(summary_df):,}개")
m2.metric("조건 부합 종목", f"{len(filtered):,}개")
m3.metric("기준 연속일수", f"{min_streak}일 이상")

if "live_prices" not in st.session_state:
    st.session_state.live_prices = {}

with m4:
    st.write("")
    fetch_price_clicked = st.button(
        "🔄 필터 종목 현재가 조회 (네이버 증권)", use_container_width=True
    )

view_df = filtered.head(max_display).copy()

if view_df.empty:
    st.info(
        "현재 필터 조건에 해당하는 종목이 없습니다. 최소 연속일수를 3일 이상으로 낮추거나 조건을 변경해 보세요."
    )
    st.stop()

target_codes = view_df["code"].tolist()

if fetch_price_clicked:
    with st.spinner("네이버 증권 현재가 조회 중..."):
        st.session_state.live_prices.update(hydrate_prices_parallel(target_codes))

with st.spinner("1개월 종가 추이 미니 차트 불러오는 중..."):
    charts_map = hydrate_charts_parallel(target_codes)

display_rows = []
for idx, row in view_df.iterrows():
    code = row["code"]
    pts = charts_map.get(code, [])
    pct_1m = (
        ((pts[-1] - pts[0]) / pts[0] * 100)
        if len(pts) >= 2 and pts[0] > 0
        else None
    )
    live_info = st.session_state.live_prices.get(code, {})

    display_rows.append(
        {
            "순위": idx + 1,
            "시장": row["market"],
            "종목코드": code,
            "종목명": row["name"],
            "1개월 추이": pts,
            "1M 수익률(%)": round(pct_1m, 2) if pct_1m is not None else None,
            "기준 종가": int(row["close"]),
            "현재가(조회)": live_info.get("live_price"),
            "등락률(%)": live_info.get("live_pct"),
            "외국인 연속(일)": int(row["foreign_streak"]),
            "기관 연속(일)": int(row["inst_streak"]),
            "개인 연속(일)": int(row["indiv_streak"]),
            "외국인 5일누적": int(row.get("foreign_5d", 0)),
            "기관 5일누적": int(row.get("inst_5d", 0)),
        }
    )

display_df = pd.DataFrame(display_rows)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    height=640,
    column_config={
        "순위": st.column_config.NumberColumn("순위", width="small"),
        "시장": st.column_config.TextColumn("시장", width="small"),
        "종목코드": st.column_config.TextColumn("코드", width="small"),
        "종목명": st.column_config.TextColumn("종목명", width="medium"),
        "1개월 추이": st.column_config.LineChartColumn(
            "1개월 추이 (30거래일)",
            width="medium",
            help="최근 약 30거래일 일별 종가 추이",
        ),
        "1M 수익률(%)": st.column_config.NumberColumn("1M 수익률", format="%.2f%%"),
        "기준 종가": st.column_config.NumberColumn("기준 종가", format="%d원"),
        "현재가(조회)": st.column_config.NumberColumn("현재가", format="%d원"),
        "등락률(%)": st.column_config.NumberColumn("전일대비", format="%.2f%%"),
        "외국인 연속(일)": st.column_config.NumberColumn("외국인 연속", format="%d일"),
        "기관 연속(일)": st.column_config.NumberColumn("기관 연속", format="%d일"),
        "개인 연속(일)": st.column_config.NumberColumn("개인 연속", format="%d일"),
        "외국인 5일누적": st.column_config.NumberColumn("외국인 5일누적", format="%d"),
        "기관 5일누적": st.column_config.NumberColumn("기관 5일누적", format="%d"),
    },
)
